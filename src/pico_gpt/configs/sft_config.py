from dataclasses import dataclass

from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.configs.validation import validate_values


@dataclass(frozen=True)
class SftConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    wiki_qa_count: int
    dolly_max_reply_tokens: int
    dolly_max_reply_sentences: int
    eval_question_count: int
    seed: int
    eval_sampling: SamplingConfig

    def __post_init__(self) -> None:
        positive_value_dict: dict[str, int | float] = {
            "epochs": self.epochs, "batch_size": self.batch_size, "learning_rate": self.learning_rate,
            "grad_clip_norm": self.grad_clip_norm,
            "dolly_max_reply_tokens": self.dolly_max_reply_tokens,
            "dolly_max_reply_sentences": self.dolly_max_reply_sentences,
        }
        non_negative_value_dict: dict[str, int | float] = {
            "weight_decay": self.weight_decay, "wiki_qa_count": self.wiki_qa_count,
            "eval_question_count": self.eval_question_count, "seed": self.seed,
        }
        validate_values(positive_value_dict, non_negative_value_dict)
