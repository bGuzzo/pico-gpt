import math
from collections.abc import Sequence

from pico_gpt.models.training.records import EvalRecord, RunSummary, SessionRecord, StepRecord

SECONDS_PER_HOUR: float = 3600.0


def summarize(session_list: Sequence[SessionRecord], step_list: Sequence[StepRecord],
              eval_list: Sequence[EvalRecord]) -> RunSummary:
    train_seconds: float = sum(record.seconds for record in step_list)
    token_count: int = sum(record.token_count for record in step_list)
    recent_loss_list: list[float] = [record.loss for record in step_list[-100:]
                                     if math.isfinite(record.loss)]
    finite_eval_list: list[EvalRecord] = [record for record in eval_list if math.isfinite(record.val_loss)]
    best_eval: EvalRecord | None = min(finite_eval_list, key=lambda record: record.val_loss, default=None)
    wall_hours: float | None = None
    if session_list and step_list:
        wall_hours = (step_list[-1].unix_time - session_list[0].started_unix_time) / SECONDS_PER_HOUR

    return RunSummary(
        session_count=len(session_list), step_count=len(step_list), token_count=token_count,
        train_hours=train_seconds / SECONDS_PER_HOUR, wall_hours=wall_hours,
        mean_tokens_per_second=token_count / train_seconds if train_seconds > 0 else None,
        first_loss=step_list[0].loss if step_list else None,
        recent_mean_loss=sum(recent_loss_list) / len(recent_loss_list) if recent_loss_list else None,
        recent_step_count=len(recent_loss_list),
        first_val_loss=eval_list[0].val_loss if eval_list else None,
        final_val_loss=eval_list[-1].val_loss if eval_list else None,
        best_val_loss=best_eval.val_loss if best_eval is not None else None,
        best_val_step=best_eval.step if best_eval is not None else None,
        final_val_bits_per_byte=eval_list[-1].val_bits_per_byte if eval_list else None,
    )
