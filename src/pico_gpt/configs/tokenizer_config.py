from dataclasses import dataclass

from pico_gpt.configs.vocab_limits import MAX_UINT16_VOCAB_SIZE, MIN_VOCAB_SIZE
from pico_gpt.exceptions import ConfigurationError


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int

    def __post_init__(self) -> None:
        if not MIN_VOCAB_SIZE <= self.vocab_size <= MAX_UINT16_VOCAB_SIZE:
            raise ConfigurationError(f"vocab_size must be in [{MIN_VOCAB_SIZE}, {MAX_UINT16_VOCAB_SIZE}], "
                                     f"got {self.vocab_size}")
