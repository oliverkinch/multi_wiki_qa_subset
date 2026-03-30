"""LLM-based quality filtering for multi-wiki-qa dataset."""

import asyncio
import json
import logging
import os
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

logger = logging.getLogger(__name__)

VERIFICATION_PROMPT = (
    "Du er en kvalitetskontrollør for et dansk"
    " spørgsmål-svar-datasæt baseret på Wikipedia-artikler.\n\n"
    "Din opgave er at vurdere, om det givne svar er"
    " KORREKT og UNDERSTØTTET af konteksten.\n\n"
    "Kontekst:\n{context}\n\n"
    "Spørgsmål:\n{question}\n\n"
    "Givet svar:\n{answer}\n\n"
    "Vurder følgende:\n"
    "1. Er svaret faktuelt korrekt i forhold til konteksten?\n"
    "2. Kan svaret findes i eller udledes direkte fra konteksten?\n"
    "3. Besvarer svaret faktisk det stillede spørgsmål?\n\n"
    "Svar KUN med et JSON-objekt i følgende format"
    " (ingen anden tekst):\n"
    '{{"verdict": "correct" eller "incorrect",'
    ' "reason": "kort begrundelse"}}'
)


def _extract_metadata(sample: dict) -> dict:
    """Extract human-readable metadata from a dataset sample.

    This metadata is stored alongside the verdict in the progress file
    so that results can be reviewed without reloading the original dataset.

    Args:
        sample: A dataset sample.

    Returns:
        A dict with the sample's id, title, question, answer text,
        answer_start, and context.
    """
    answers = sample.get("answers", {})
    texts = answers.get("text", [])
    starts = answers.get("answer_start", [])
    return {
        "id": sample.get("id", ""),
        "title": sample.get("title", ""),
        "question": sample.get("question", ""),
        "answer_text": texts[0] if texts else "",
        "answer_start": starts[0] if starts else None,
        "context": sample.get("context", ""),
    }


def _validate_answer_span(sample: dict) -> dict | None:
    """Validate that the answer_start index correctly maps to the answer text.

    Checks whether context[answer_start:answer_start + len(answer_text)]
    matches the claimed answer text.

    Args:
        sample: A dataset sample with context and answers fields.

    Returns:
        None if the span is valid, or a dict with verdict='incorrect' and
        a reason string if the span is invalid.
    """
    answers = sample["answers"]
    texts = answers.get("text", [])
    starts = answers.get("answer_start", [])

    if not texts or not starts:
        return {"verdict": "incorrect", "reason": "Missing answer text or answer_start"}

    answer_text = texts[0]
    answer_start = starts[0]
    context = sample["context"]

    # Check bounds
    if answer_start < 0 or answer_start + len(answer_text) > len(context):
        return {
            "verdict": "incorrect",
            "reason": (
                f"answer_start index {answer_start} is out of bounds "
                f"for context of length {len(context)}"
            ),
        }

    # Check that the span matches
    actual_span = context[answer_start : answer_start + len(answer_text)]
    if actual_span != answer_text:
        return {
            "verdict": "incorrect",
            "reason": (
                f"answer_start index mismatch: "
                f"expected '{answer_text}' at index {answer_start}, "
                f"but found '{actual_span}'"
            ),
        }

    return None


def _build_prompt(sample: dict) -> str:
    """Build the verification prompt for a single sample.

    Args:
        sample: A dataset sample with context, question, and answers fields.

    Returns:
        The formatted verification prompt.
    """
    answer_texts = sample["answers"]["text"]
    answer_str = answer_texts[0] if answer_texts else ""
    return VERIFICATION_PROMPT.format(
        context=sample["context"], question=sample["question"], answer=answer_str
    )


def _parse_verdict(response_text: str) -> dict:
    """Parse the LLM response to extract the verdict.

    Args:
        response_text: The raw LLM response text.

    Returns:
        A dict with 'verdict' ('correct'/'incorrect') and 'reason' keys.
    """
    text = response_text.strip()

    # Try to extract JSON from the response
    # Handle cases where the model wraps JSON in markdown code blocks
    if "```" in text:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            text = text[start:end]

    try:
        result = json.loads(text)
        verdict = result.get("verdict", "").lower().strip()
        reason = result.get("reason", "")
        if verdict in ("correct", "incorrect"):
            return {"verdict": verdict, "reason": reason}
    except json.JSONDecodeError:
        pass

    # Fallback: look for keywords in the response
    text_lower = text.lower()
    if "incorrect" in text_lower:
        return {"verdict": "incorrect", "reason": text}
    if "correct" in text_lower:
        return {"verdict": "correct", "reason": text}

    # If we can't parse the response, mark as unclear to be conservative
    logger.warning(f"Could not parse LLM response: {text[:200]}")
    return {"verdict": "unclear", "reason": text}


async def _verify_sample(
    client: AsyncOpenAI,
    sample: dict,
    index: int,
    model: str,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> dict:
    """Verify a single sample using the LLM.

    Args:
        client: The async OpenAI client.
        sample: A dataset sample to verify.
        index: The index of this sample in the dataset.
        model: The model name/ID to use.
        semaphore: Semaphore for controlling concurrency.
        max_retries: Maximum number of retry attempts.
        retry_delay: Base delay between retries in seconds.

    Returns:
        A dict with verdict, reason, index, and sample metadata.
    """
    prompt = _build_prompt(sample)
    metadata = _extract_metadata(sample)

    async with semaphore:
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=256,
                )
                response_text = response.choices[0].message.content or ""
                result = _parse_verdict(response_text)
                return {**result, "index": index, **metadata}
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = retry_delay * (2**attempt)
                    logger.warning(
                        f"Attempt {attempt + 1} failed for "
                        f"sample {index}: {e}. "
                        f"Retrying in {wait}s..."
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error(
                        f"All {max_retries} attempts failed for sample {index}: {e}"
                    )
                    return {
                        "verdict": "error",
                        "reason": str(e),
                        "index": index,
                        **metadata,
                    }

    # Should not reach here, but just in case
    return {"verdict": "error", "reason": "Unknown error", "index": index, **metadata}


def _load_progress(progress_path: Path) -> dict[int, dict]:
    """Load previously completed verification results.

    Args:
        progress_path: Path to the progress JSONL file.

    Returns:
        A dict mapping sample index to verification result.
    """
    results = {}
    if progress_path.exists():
        with open(progress_path) as f:
            for line in f:
                if line.strip():
                    result = json.loads(line)
                    results[result["index"]] = result
        logger.info(f"Loaded {len(results)} previously completed results")
    return results


def _save_result(progress_path: Path, result: dict) -> None:
    """Append a single result to the progress file.

    Args:
        progress_path: Path to the progress JSONL file.
        result: The verification result to save.
    """
    with open(progress_path, "a") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


async def filter_dataset(config: DictConfig) -> list[dict]:
    """Filter the dataset using LLM-based verification.

    Loads the dataset, verifies each sample using the LLM, and returns
    the list of verification results. Progress is saved to disk for
    resumability.

    Args:
        config: The Hydra config.

    Returns:
        A list of verification results (one per sample).

    Raises:
        ValueError: If the API_KEY is not found in the environment.
    """
    # Resolve paths relative to the project root, not Hydra's per-run
    # output directory, so that caching and .env loading work across runs.
    project_root = Path(get_original_cwd())

    load_dotenv(project_root / ".env")
    api_key = os.environ.get("API_KEY", "")
    if not api_key:
        raise ValueError("API_KEY not found in environment. Check your .env file.")

    # Load dataset
    logger.info(
        f"Loading dataset {config.dataset.name} "
        f"(subset={config.dataset.subset}, split={config.dataset.split})"
    )
    dataset = load_dataset(
        config.dataset.name, config.dataset.subset, split=config.dataset.split
    )
    logger.info(f"Loaded {len(dataset)} samples")

    # Set up progress tracking
    progress_dir = project_root / config.output.processed_dir
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_path = progress_dir / "verification_progress.jsonl"

    # Load any previously completed results
    completed = _load_progress(progress_path)

    # Determine which samples still need processing
    remaining_indices = [i for i in range(len(dataset)) if i not in completed]
    logger.info(
        f"{len(completed)} already completed, "
        f"{len(remaining_indices)} remaining to process"
    )

    if remaining_indices:
        # Pre-filter: validate answer_start spans deterministically
        span_failed = 0
        llm_indices = []
        for i in remaining_indices:
            span_result = _validate_answer_span(dataset[i])
            if span_result is not None:
                # Span validation failed — save as incorrect, skip LLM
                metadata = _extract_metadata(dataset[i])
                result = {**span_result, "index": i, **metadata}
                completed[i] = result
                _save_result(progress_path, result)
                span_failed += 1
            else:
                llm_indices.append(i)

        logger.info(
            f"Span validation: {span_failed} samples failed, "
            f"{len(llm_indices)} passed (sending to LLM)"
        )

        if llm_indices:
            # Set up async OpenAI client
            client = AsyncOpenAI(base_url=config.api.base_url, api_key=api_key)
            semaphore = asyncio.Semaphore(config.filter.max_concurrent)

            # Run verification with incremental saving — each result is
            # saved to disk as soon as it completes, so progress is not
            # lost if the process is interrupted mid-batch.
            logger.info(
                f"Verifying {len(llm_indices)} samples with model {config.api.model}..."
            )

            async def _verify_and_save(index: int) -> dict:
                result = await _verify_sample(
                    client=client,
                    sample=dataset[index],
                    index=index,
                    model=config.api.model,
                    semaphore=semaphore,
                    max_retries=config.filter.max_retries,
                    retry_delay=config.filter.retry_delay,
                )
                completed[result["index"]] = result
                _save_result(progress_path, result)
                return result

            tasks = [_verify_and_save(i) for i in llm_indices]
            await tqdm_asyncio.gather(*tasks, desc="Verifying samples")

    # Compile all results
    all_results = [completed[i] for i in range(len(dataset)) if i in completed]
    logger.info(f"Total verified: {len(all_results)}")

    # Log summary statistics
    verdicts: dict[str, int] = {}
    for r in all_results:
        v = r["verdict"]
        verdicts[v] = verdicts.get(v, 0) + 1
    logger.info(f"Verdict distribution: {verdicts}")

    return all_results
