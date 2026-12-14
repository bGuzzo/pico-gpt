import logging
from dataclasses import dataclass

import datasets

from pico_gpt.exceptions import DataError

LOGGER: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HubDataset:
    repo_id: str
    revision: str
    split: str
    config_name: str | None = None

SIMPLE_WIKIPEDIA: HubDataset = HubDataset(
    repo_id="wikimedia/wikipedia", config_name="20231101.simple", split="train",
    revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
)
EVERYDAY_CONVERSATIONS: HubDataset = HubDataset(
    repo_id="HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft",
    revision="14f543216b9ba42b6b951dc5bd199460d193b162",
)
DOLLY: HubDataset = HubDataset(
    repo_id="databricks/databricks-dolly-15k", split="train",
    revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
)


def load_hub_dataset(source: HubDataset) -> datasets.Dataset:
    LOGGER.info("Loading Hugging Face dataset %s (config %s, split %s, revision %s)",
                source.repo_id, source.config_name, source.split, source.revision)
    loaded: object = datasets.load_dataset(
        source.repo_id, name=source.config_name, split=source.split, revision=source.revision,
    )
    if not isinstance(loaded, datasets.Dataset):
        raise DataError(f"Expected one Dataset split from {source.repo_id}, got {type(loaded).__name__}")

    if len(loaded) == 0:
        raise DataError(f"Dataset {source.repo_id} split {source.split} has no rows")

    LOGGER.info("Loaded %d rows from %s split %s", len(loaded), source.repo_id, source.split)
    return loaded
