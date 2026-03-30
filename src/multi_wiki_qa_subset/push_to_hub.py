"""Push filtered dataset to HuggingFace Hub."""

import json
import logging
from pathlib import Path

from datasets import Dataset, load_dataset
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def build_filtered_dataset(config: DictConfig) -> Dataset:
    """Build the filtered dataset from verification results.

    Loads the original dataset and the verification results, then filters
    to keep only samples that were verified as correct.

    Args:
        config: The Hydra config.

    Returns:
        The filtered HuggingFace Dataset.

    Raises:
        FileNotFoundError: If verification results have not been generated yet.
    """
    # Resolve paths relative to the project root, not Hydra's per-run
    # output directory.
    project_root = Path(get_original_cwd())

    # Load original dataset
    logger.info("Loading original dataset...")
    dataset = load_dataset(
        config.dataset.name, config.dataset.subset, split=config.dataset.split
    )
    logger.info(f"Original dataset size: {len(dataset)}")

    # Load verification results
    progress_path = (
        project_root / config.output.processed_dir / "verification_progress.jsonl"
    )
    if not progress_path.exists():
        raise FileNotFoundError(
            f"Verification results not found at {progress_path}. "
            "Run the filter step first."
        )

    results = {}
    with open(progress_path) as f:
        for line in f:
            if line.strip():
                result = json.loads(line)
                results[result["index"]] = result

    logger.info(f"Loaded {len(results)} verification results")

    # Filter to keep only correct samples
    correct_indices = [
        idx for idx, result in results.items() if result["verdict"] == "correct"
    ]
    correct_indices.sort()
    logger.info(
        f"Keeping {len(correct_indices)} correct samples "
        f"out of {len(results)} verified "
        f"({100 * len(correct_indices) / len(results):.1f}%)"
    )

    filtered_dataset = dataset.select(correct_indices)

    # Save locally as well
    final_dir = project_root / config.output.final_dir
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / "filtered_dataset.jsonl"
    filtered_dataset.to_json(str(final_path))
    logger.info(f"Saved filtered dataset to {final_path}")

    return filtered_dataset


def push_to_hub(config: DictConfig) -> None:
    """Build filtered dataset and push to HuggingFace Hub.

    Args:
        config: The Hydra config.
    """
    filtered_dataset = build_filtered_dataset(config)

    logger.info(f"Pushing to HuggingFace Hub: {config.output.hub_repo}")
    filtered_dataset.push_to_hub(
        config.output.hub_repo,
        config_name=config.dataset.subset,
        split=config.dataset.split,
    )
    logger.info(
        f"Successfully pushed {len(filtered_dataset)} samples "
        f"to {config.output.hub_repo}"
    )
