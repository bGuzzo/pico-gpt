import logging
import time
from dataclasses import dataclass

import torch

from pico_gpt.models.tiny_llama import TinyLlama

LOGGER: logging.Logger = logging.getLogger(__name__)

PARAMS_GROUP_KEY: str = "params"
WEIGHT_DECAY_GROUP_KEY: str = "weight_decay"
SECONDS_PER_MINUTE: float = 60.0


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    learning_rate: float
    token_count: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.token_count / max(self.seconds, 1e-9)


def build_adamw(model: TinyLlama, learning_rate: float, weight_decay: float) -> torch.optim.AdamW:
    decay_parameter_list: list[torch.nn.Parameter] = [parameter for parameter in model.parameters()
                                                      if parameter.dim() >= 2]
    no_decay_parameter_list: list[torch.nn.Parameter] = [parameter for parameter in model.parameters()
                                                         if parameter.dim() < 2]
    return torch.optim.AdamW(
        [{PARAMS_GROUP_KEY: decay_parameter_list, WEIGHT_DECAY_GROUP_KEY: weight_decay},
         {PARAMS_GROUP_KEY: no_decay_parameter_list, WEIGHT_DECAY_GROUP_KEY: 0.0}],
        lr=learning_rate, betas=(0.9, 0.95),
    )


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate


def clip_and_step(model: TinyLlama, optimizer: torch.optim.Optimizer, grad_clip_norm: float) -> float:
    grad_norm: torch.Tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return grad_norm.item()


class StepLogger:
    def __init__(self, phase_name: str, first_step: int, total_steps: int) -> None:
        self.phase_name: str = phase_name
        self.first_step: int = first_step
        self.total_steps: int = total_steps
        self.started_at: float = time.perf_counter()
        self.step_seconds_total: float = 0.0

    @property
    def elapsed_minutes(self) -> float:
        return (time.perf_counter() - self.started_at) / SECONDS_PER_MINUTE

    def log(self, step: int, result: StepResult) -> None:
        self.step_seconds_total += result.seconds
        finished_steps: int = step - self.first_step + 1
        minutes_left: float = (self.step_seconds_total / finished_steps * (self.total_steps - step - 1)
                               / SECONDS_PER_MINUTE)
        LOGGER.info("%s step %d/%d | loss %.3f | grad norm %.2f | lr %.2e | %.0f tokens/s | %.2f s | "
                    "elapsed %.1f min | left %.1f min", self.phase_name, step + 1, self.total_steps, result.loss,
                    result.grad_norm, result.learning_rate, result.tokens_per_second, result.seconds,
                    self.elapsed_minutes, minutes_left)
