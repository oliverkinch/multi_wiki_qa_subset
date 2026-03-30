"""Main script for filtering the multi-wiki-qa dataset.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...

Examples:
    # Run full pipeline (filter + push)
    uv run src/scripts/main.py

    # Only filter, don't push
    uv run src/scripts/main.py mode=filter

    # Only push (requires previous filter run)
    uv run src/scripts/main.py mode=push
"""

import asyncio
import logging
import sys

import hydra
from multi_wiki_qa_subset.filter import filter_dataset
from multi_wiki_qa_subset.push_to_hub import push_to_hub
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Run the quality filtering pipeline.

    Args:
        config:
            The Hydra config for the project.
    """
    mode = config.get("mode", "all")

    if mode in ("all", "filter"):
        logger.info("Starting LLM-based quality filtering...")
        asyncio.run(filter_dataset(config))
        logger.info("Filtering complete.")

    if mode in ("all", "push"):
        logger.info("Pushing filtered dataset to HuggingFace Hub...")
        push_to_hub(config)
        logger.info("Push complete.")

    if mode not in ("all", "filter", "push"):
        logger.error(f"Unknown mode: {mode}. Use 'all', 'filter', or 'push'.")
        sys.exit(1)


if __name__ == "__main__":
    main()
