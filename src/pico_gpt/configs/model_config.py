from dataclasses import asdict, dataclass

from pico_gpt.configs.validation import require_positive
from pico_gpt.configs.vocab_limits import MAX_UINT16_VOCAB_SIZE
from pico_gpt.exceptions import ConfigurationError


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    hidden: int
    max_seq_len: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            require_positive(name, value)

        if self.vocab_size > MAX_UINT16_VOCAB_SIZE:
            raise ConfigurationError(f"vocab_size {self.vocab_size} does not fit in the uint16 token files")

        if self.dim % self.n_heads != 0:
            raise ConfigurationError(f"dim {self.dim} must be a multiple of n_heads {self.n_heads}")

        if self.head_dim % 2 != 0:
            raise ConfigurationError(f"head_dim {self.head_dim} must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
