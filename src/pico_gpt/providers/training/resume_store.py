import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from pico_gpt.exceptions import CheckpointError
from pico_gpt.utils.paths import TEMPORARY_SUFFIX

LOGGER: logging.Logger = logging.getLogger(__name__)

MODEL_STATE_KEY: str = "model"
OPTIMIZER_STATE_KEY: str = "optimizer"
STEP_KEY: str = "step"
GENERATOR_STATE_KEY: str = "generator"
MODEL_CONFIG_KEY: str = "model_config"
RUN_SIGNATURE_KEY: str = "run_signature"
METRICS_STATE_KEY: str = "metrics"


@dataclass(frozen=True)
class ResumeState:
    step: int
    model_state_dict: dict[str, torch.Tensor]
    optimizer_state_dict: dict[str, object]
    generator_state: torch.Tensor
    model_config_dict: dict[str, int]
    run_signature_dict: dict[str, int | float | str]
    metrics_state_dict: dict[str, list[dict[str, object]]]

    def save(self, path: Path) -> None:
        temporary_path: Path = path.with_suffix(path.suffix + TEMPORARY_SUFFIX)
        torch.save({STEP_KEY: self.step, MODEL_STATE_KEY: self.model_state_dict,
                    OPTIMIZER_STATE_KEY: self.optimizer_state_dict, GENERATOR_STATE_KEY: self.generator_state,
                    MODEL_CONFIG_KEY: self.model_config_dict, RUN_SIGNATURE_KEY: self.run_signature_dict,
                    METRICS_STATE_KEY: self.metrics_state_dict},
                   temporary_path)
        temporary_path.replace(path)
        LOGGER.info("Saved resume state at step %d to %s", self.step, path)

    @classmethod
    def load(cls, path: Path) -> "ResumeState":
        if not path.is_file():
            raise CheckpointError(f"Resume state {path} does not exist")

        record: object = torch.load(path, weights_only=True)
        if not isinstance(record, dict):
            raise CheckpointError(f"Resume state {path} is not a mapping")

        return cls(
            step=read_typed(record, STEP_KEY, int, path),
            model_state_dict=read_typed(record, MODEL_STATE_KEY, dict, path),
            optimizer_state_dict=read_typed(record, OPTIMIZER_STATE_KEY, dict, path),
            generator_state=read_typed(record, GENERATOR_STATE_KEY, torch.Tensor, path),
            model_config_dict=read_typed(record, MODEL_CONFIG_KEY, dict, path),
            run_signature_dict=read_typed(record, RUN_SIGNATURE_KEY, dict, path),
            metrics_state_dict=read_typed(record, METRICS_STATE_KEY, dict, path),
        )


def read_typed[ValueType](record_dict: Mapping[str, object], key: str, expected_type: type[ValueType],
                          path: Path) -> ValueType:
    try:
        value: object = record_dict[key]
    except KeyError as error:
        raise CheckpointError(f"Resume state {path} has no field '{key}'") from error

    if not isinstance(value, expected_type):
        raise CheckpointError(f"Field '{key}' in {path} must be {expected_type.__name__}, got {type(value).__name__}")

    return value
