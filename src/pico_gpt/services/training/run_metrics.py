import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from pico_gpt.models.training.phase import RunStatus
from pico_gpt.models.training.records import (AnswerRecord, AnswerStats, EvalRecord, SampleRecord, SessionRecord,
                                             StepRecord)
from pico_gpt.models.training.run_setup import RunSetup
from pico_gpt.providers.training.metrics_writer import write_metrics_document
from pico_gpt.providers.training.session_facts import current_session, restore_records
from pico_gpt.services.training.optimizer import StepResult

LOGGER: logging.Logger = logging.getLogger(__name__)

SESSIONS_KEY: str = "sessions"
STEPS_KEY: str = "steps"
EVALS_KEY: str = "evals"
SAMPLES_KEY: str = "samples"


class RunMetrics:
    def __init__(self, setup: RunSetup) -> None:
        self.setup: RunSetup = setup
        self.status: RunStatus = RunStatus.RUNNING
        self.session_list: list[SessionRecord] = []
        self.step_list: list[StepRecord] = []
        self.eval_list: list[EvalRecord] = []
        self.sample_list: list[SampleRecord] = []
        self.answer_list: list[AnswerRecord] = []
        self.answer_stats: AnswerStats | None = None

    def start_session(self, start_step: int) -> None:
        self.session_list.append(current_session(start_step))

    def add_step(self, step: int, result: StepResult) -> None:
        self.step_list.append(StepRecord(
            step=step, loss=result.loss, grad_norm=result.grad_norm, learning_rate=result.learning_rate,
            token_count=result.token_count, seconds=result.seconds, tokens_per_second=result.tokens_per_second,
            unix_time=time.time(),
        ))

    def add_eval(self, step: int, val_loss: float, val_bits_per_byte: float) -> None:
        self.eval_list.append(EvalRecord(step=step, val_loss=val_loss, val_bits_per_byte=val_bits_per_byte,
                                         unix_time=time.time()))

    def add_sample(self, step: int, prompt: str, completion: str) -> None:
        self.sample_list.append(SampleRecord(step=step, prompt=prompt, completion=completion))

    def add_evaluation(self, answer_sequence: Sequence[AnswerRecord], answer_stats: AnswerStats | None) -> None:
        self.answer_list.extend(answer_sequence)
        self.answer_stats = answer_stats

    def finish(self) -> None:
        self.status = RunStatus.FINISHED

    def state_dict(self) -> dict[str, list[dict[str, object]]]:
        return {
            SESSIONS_KEY: [asdict(record) for record in self.session_list],
            STEPS_KEY: [asdict(record) for record in self.step_list],
            EVALS_KEY: [asdict(record) for record in self.eval_list],
            SAMPLES_KEY: [asdict(record) for record in self.sample_list],
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        self.session_list = restore_records(state_dict, SESSIONS_KEY, SessionRecord)
        self.step_list = restore_records(state_dict, STEPS_KEY, StepRecord)
        self.eval_list = restore_records(state_dict, EVALS_KEY, EvalRecord)
        self.sample_list = restore_records(state_dict, SAMPLES_KEY, SampleRecord)

    def write_json(self, path: Path) -> None:
        write_metrics_document(self, path)
