import logging
from collections.abc import Mapping
from pathlib import Path

from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.configs.yaml_loader import read_yaml_sections
from pico_gpt.exceptions import ConfigurationError
from pico_gpt.utils.record_builder import KEY_SEPARATOR, RecordBuilder

LOGGER: logging.Logger = logging.getLogger(__name__)

SAMPLING_SECTION: str = "sampling"


def load_chat_config_file(path: Path) -> SamplingConfig:
    builder: RecordBuilder = RecordBuilder(str(path), ConfigurationError)
    section_dict: dict[str, Mapping[object, object]] = read_yaml_sections(path, frozenset({SAMPLING_SECTION}), builder)
    sampling: SamplingConfig = builder.build(SamplingConfig, section_dict[SAMPLING_SECTION],
                                             SAMPLING_SECTION + KEY_SEPARATOR)
    LOGGER.info("Loaded chat config file %s: %s", path, sampling)
    return sampling
