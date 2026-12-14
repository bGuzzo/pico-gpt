from dataclasses import dataclass


@dataclass(frozen=True)
class SessionRecord:
    start_step: int
    started_at: str
    started_unix_time: float
    host: str
    machine: str
    python_version: str
    torch_version: str
    torch_threads: int
    cpu_count: int | None
    speed_environment_dict: dict[str, str | None]


@dataclass(frozen=True)
class StepRecord:
    step: int
    loss: float
    grad_norm: float
    learning_rate: float
    token_count: int
    seconds: float
    tokens_per_second: float
    unix_time: float


@dataclass(frozen=True)
class EvalRecord:
    step: int
    val_loss: float
    val_bits_per_byte: float
    unix_time: float


@dataclass(frozen=True)
class SampleRecord:
    step: int
    prompt: str
    completion: str


@dataclass(frozen=True)
class AnswerRecord:
    group: str
    question: str
    answer: str
    stopped: bool


@dataclass(frozen=True)
class AnswerStats:
    question_count: int
    stop_rate: float
    one_sentence_rate: float


@dataclass(frozen=True)
class RunSummary:
    session_count: int
    step_count: int
    token_count: int
    train_hours: float
    wall_hours: float | None
    mean_tokens_per_second: float | None
    first_loss: float | None
    recent_mean_loss: float | None
    recent_step_count: int
    first_val_loss: float | None
    final_val_loss: float | None
    best_val_loss: float | None
    best_val_step: int | None
    final_val_bits_per_byte: float | None
