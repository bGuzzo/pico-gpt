import json
import logging
from dataclasses import dataclass
from pathlib import Path

from safetensors.torch import load_model, save_model

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.exceptions import CheckpointError
from pico_gpt.models.tiny_llama import TinyLlama
from pico_gpt.models.tokenizer import PicoTokenizer
from pico_gpt.utils.paths import CheckpointPaths
from pico_gpt.utils.record_builder import RecordBuilder

LOGGER: logging.Logger = logging.getLogger(__name__)

TEXT_ENCODING: str = "utf-8"


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: TinyLlama
    tokenizer: PicoTokenizer


def save_checkpoint(model: TinyLlama, tokenizer: PicoTokenizer, directory: Path) -> None:
    paths: CheckpointPaths = CheckpointPaths(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_model(model, str(paths.weights))
    paths.model_config.write_text(json.dumps(model.config.to_dict(), indent=1), encoding=TEXT_ENCODING)
    tokenizer.save(paths.tokenizer)
    LOGGER.info("Saved checkpoint with %.2fM parameters to %s", model.parameter_count / 1e6, directory)


def load_model_config(path: Path) -> ModelConfig:
    try:
        loaded: object = json.loads(path.read_text(encoding=TEXT_ENCODING))
    except json.JSONDecodeError as error:
        raise CheckpointError(f"Model config {path} is not valid JSON") from error

    if not isinstance(loaded, dict):
        raise CheckpointError(f"Model config {path} must be a JSON object, got {type(loaded).__name__}")

    return RecordBuilder(str(path), CheckpointError).build(ModelConfig, loaded, "")


def validate_checkpoint_files(paths: CheckpointPaths) -> None:
    for required_path in (paths.weights, paths.model_config, paths.tokenizer):
        if not required_path.is_file():
            raise CheckpointError(f"Checkpoint file {required_path} does not exist")


def load_checkpoint(directory: Path) -> LoadedCheckpoint:
    paths: CheckpointPaths = CheckpointPaths(directory)
    validate_checkpoint_files(paths)
    config: ModelConfig = load_model_config(paths.model_config)
    tokenizer: PicoTokenizer = PicoTokenizer.load(paths.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise CheckpointError(f"Tokenizer has {tokenizer.vocab_size} tokens but the model expects {config.vocab_size}")

    model: TinyLlama = TinyLlama(config)
    missing_key_list: list[str]
    unexpected_key_list: list[str]
    missing_key_list, unexpected_key_list = load_model(model, str(paths.weights), strict=False)
    if missing_key_list or unexpected_key_list:
        raise CheckpointError(f"Weights in {paths.weights} do not match the model: "
                              f"missing {missing_key_list}, unexpected {unexpected_key_list}")

    model.eval()
    LOGGER.info("Loaded checkpoint %s with %.2fM parameters", directory, model.parameter_count / 1e6)
    return LoadedCheckpoint(model=model, tokenizer=tokenizer)
