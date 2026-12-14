from dataclasses import dataclass


@dataclass(frozen=True)
class PhasePlan:
    total_steps: int
    steps_per_epoch: float
    tokens_per_step: int | None


@dataclass(frozen=True)
class CorpusFacts:
    train_tokens: int
    val_tokens: int
    vocab_size: int
    article_count: int
    val_article_count: int
    val_bytes_per_token: float


@dataclass(frozen=True)
class ChatMixFacts:
    base_checkpoint: str
    chat_count: int
    token_count: int
    count_by_source_dict: dict[str, int]
