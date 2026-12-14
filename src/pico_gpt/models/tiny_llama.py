import torch
import torch.nn.functional as functional
from torch import nn

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.exceptions import DataError

INIT_STD: float = 0.02
COS_BUFFER_NAME: str = "cos"
SIN_BUFFER_NAME: str = "sin"


def rope_tables(head_dim: int, max_seq_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inverse_frequency: torch.Tensor = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angle_table: torch.Tensor = torch.outer(torch.arange(max_seq_len).float(), inverse_frequency)
    return angle_table.cos(), angle_table.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first_half: torch.Tensor
    second_half: torch.Tensor
    first_half, second_half = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([first_half * cos - second_half * sin, first_half * sin + second_half * cos], dim=-1)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads: int = config.n_heads
        self.norm1: nn.RMSNorm = nn.RMSNorm(config.dim)
        self.qkv: nn.Linear = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.proj: nn.Linear = nn.Linear(config.dim, config.dim, bias=False)
        self.norm2: nn.RMSNorm = nn.RMSNorm(config.dim)
        self.up: nn.Linear = nn.Linear(config.dim, 2 * config.hidden, bias=False)
        self.down: nn.Linear = nn.Linear(config.hidden, config.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), cos, sin)
        gate: torch.Tensor
        value: torch.Tensor
        gate, value = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(functional.silu(gate) * value)

    def attention(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size: int
        seq_len: int
        dim: int
        batch_size, seq_len, dim = x.shape
        head_shape: tuple[int, int, int, int] = (batch_size, seq_len, self.n_heads, dim // self.n_heads)
        query: torch.Tensor
        key: torch.Tensor
        value: torch.Tensor
        query, key, value = (part.view(head_shape).transpose(1, 2) for part in self.qkv(x).split(dim, dim=-1))
        query, key = apply_rope(query, cos, sin), apply_rope(key, cos, sin)
        attended: torch.Tensor = functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.proj(attended.transpose(1, 2).reshape(batch_size, seq_len, dim))


class TinyLlama(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config: ModelConfig = config
        self.embed: nn.Embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks: nn.ModuleList = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.norm: nn.RMSNorm = nn.RMSNorm(config.dim)
        self.head: nn.Linear = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        cos: torch.Tensor
        sin: torch.Tensor
        cos, sin = rope_tables(config.head_dim, config.max_seq_len)
        self.register_buffer(COS_BUFFER_NAME, cos, persistent=False)
        self.register_buffer(SIN_BUFFER_NAME, sin, persistent=False)
        self.init_weights()

    def init_weights(self) -> None:
        residual_std: float = INIT_STD / (2 * self.config.n_layers) ** 0.5
        for name, parameter in self.named_parameters():
            if parameter.dim() == 2:
                std: float = residual_std if name.endswith(("proj.weight", "down.weight")) else INIT_STD
                nn.init.normal_(parameter, mean=0.0, std=std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len: int = token_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise DataError(f"Input has {seq_len} tokens, more than max_seq_len {self.config.max_seq_len}")

        cos: torch.Tensor = self.get_buffer(COS_BUFFER_NAME)[:seq_len]
        sin: torch.Tensor = self.get_buffer(SIN_BUFFER_NAME)[:seq_len]
        x: torch.Tensor = self.embed(token_ids)
        for block in self.blocks:
            x = block(x, cos, sin)

        return self.head(self.norm(x))

    def loss(self, token_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self(token_ids)
        return functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target_ids.reshape(-1),
                                        ignore_index=-1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
