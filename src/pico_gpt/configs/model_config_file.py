import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.configs.pretrain_config import PretrainConfig
from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.configs.tokenizer_config import TokenizerConfig
from pico_gpt.configs.yaml_loader import read_yaml_sections
from pico_gpt.exceptions import ConfigurationError
from pico_gpt.utils.record_builder import KEY_SEPARATOR, RecordBuilder

LOGGER: logging.Logger = logging.getLogger(__name__)

TOKENIZER_SECTION: str = "tokenizer"
MODEL_SECTION: str = "model"
PRETRAIN_SECTION: str = "pretrain"
SFT_SECTION: str = "sft"


@dataclass(frozen=True)
class ModelConfigFile:
    tokenizer: TokenizerConfig
    model: ModelConfig
    pretrain: PretrainConfig
    sft: SftConfig


def load_model_config_file(path: Path) -> ModelConfigFile:
    builder: RecordBuilder = RecordBuilder(str(path), ConfigurationError)
    section_dict: dict[str, Mapping[object, object]] = read_yaml_sections(path, frozenset({TOKENIZER_SECTION, MODEL_SECTION, PRETRAIN_SECTION, SFT_SECTION}), builder)
    tokenizer: TokenizerConfig = builder.build(TokenizerConfig, section_dict[TOKENIZER_SECTION],
                                               TOKENIZER_SECTION + KEY_SEPARATOR)
    model: ModelConfig = builder.build(ModelConfig, section_dict[MODEL_SECTION], MODEL_SECTION + KEY_SEPARATOR,
                                       {"vocab_size": tokenizer.vocab_size})
    config_file: ModelConfigFile = ModelConfigFile(
        tokenizer=tokenizer, model=model,
        pretrain=builder.build(PretrainConfig, section_dict[PRETRAIN_SECTION], PRETRAIN_SECTION + KEY_SEPARATOR),
        sft=builder.build(SftConfig, section_dict[SFT_SECTION], SFT_SECTION + KEY_SEPARATOR),
    )
    LOGGER.info("Loaded model config file %s: tokenizer %s, model %s", path, tokenizer, model)
    return config_file
