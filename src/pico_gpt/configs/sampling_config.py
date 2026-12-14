from dataclasses import dataclass

from pico_gpt.configs.validation import require_non_negative, require_positive
from pico_gpt.exceptions import ConfigurationError

MIN_SAMPLING_TEMPERATURE: float = 1e-3


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float
    top_k: int
    top_p: float
    max_new_tokens: int
    seed: int | None

    def __post_init__(self) -> None:
        require_non_negative("temperature", self.temperature)
        if 0.0 < self.temperature < MIN_SAMPLING_TEMPERATURE:
            raise ConfigurationError(f"temperature must be 0 (greedy) or at least {MIN_SAMPLING_TEMPERATURE}, "
                                     f"got {self.temperature}")

        require_non_negative("top_k", self.top_k)
        require_positive("max_new_tokens", self.max_new_tokens)
        if self.seed is not None:
            require_non_negative("seed", self.seed)

        if not 0.0 < self.top_p <= 1.0:
            raise ConfigurationError(f"top_p must be in (0, 1], got {self.top_p}")

    def with_overrides(self, temperature: float | None, top_k: int | None, top_p: float | None,
                       max_new_tokens: int | None, seed: int | None) -> "SamplingConfig":
        return SamplingConfig(
            temperature=self.temperature if temperature is None else temperature,
            top_k=self.top_k if top_k is None else top_k,
            top_p=self.top_p if top_p is None else top_p,
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            seed=self.seed if seed is None else seed,
        )
