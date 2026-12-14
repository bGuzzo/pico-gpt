from dataclasses import dataclass

from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.configs.validation import validate_values
from pico_gpt.exceptions import ConfigurationError


@dataclass(frozen=True)
class PretrainConfig:
    epochs: float
    micro_batch_size: int
    grad_accum_steps: int
    warmup_steps: int
    lr_max: float
    lr_min: float
    weight_decay: float
    grad_clip_norm: float
    eval_every: int
    eval_batches: int
    sample_every: int
    checkpoint_every: int
    seed: int
    sampling: SamplingConfig

    def __post_init__(self) -> None:
        positive_value_dict: dict[str, int | float] = {
            "epochs": self.epochs, "micro_batch_size": self.micro_batch_size, "grad_accum_steps": self.grad_accum_steps,
            "eval_every": self.eval_every, "eval_batches": self.eval_batches, "sample_every": self.sample_every,
            "checkpoint_every": self.checkpoint_every, "lr_max": self.lr_max,
            "grad_clip_norm": self.grad_clip_norm,
        }
        non_negative_value_dict: dict[str, int | float] = {
            "warmup_steps": self.warmup_steps, "lr_min": self.lr_min,
            "weight_decay": self.weight_decay, "seed": self.seed,
        }
        validate_values(positive_value_dict, non_negative_value_dict)

        if self.lr_min > self.lr_max:
            raise ConfigurationError(f"lr_min {self.lr_min} must not exceed lr_max {self.lr_max}")

    def tokens_per_step(self, context_length: int) -> int:
        return self.micro_batch_size * self.grad_accum_steps * context_length

    def step_count(self, train_token_count: int, context_length: int) -> int:
        return max(1, round(self.epochs * train_token_count / self.tokens_per_step(context_length)))
