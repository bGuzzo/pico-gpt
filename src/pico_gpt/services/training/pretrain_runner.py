import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.configs.pretrain_config import PretrainConfig
from pico_gpt.models.special_tokens import SpecialToken
from pico_gpt.models.tiny_llama import TinyLlama
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.providers.training.checkpoint_store import save_checkpoint
from pico_gpt.providers.training.resume_store import ResumeState
from pico_gpt.services.training.optimizer import StepLogger
from pico_gpt.services.training.pretrain_inputs import PretrainInputs, load_pretrain_inputs
from pico_gpt.services.training.pretrainer import Pretrainer
from pico_gpt.services.training.reporting_service import publish_run_files
from pico_gpt.services.training.run_metrics import RunMetrics
from pico_gpt.utils.paths import DataPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


class PretrainRunner:
    def __init__(self, pretrainer: Pretrainer, metrics: RunMetrics) -> None:
        self.pretrainer: Pretrainer = pretrainer
        self.metrics: RunMetrics = metrics

    def run(self, resume: bool) -> None:
        start_step: int = 0
        if resume:
            state: ResumeState = self.pretrainer.checkpoint_state()
            self.pretrainer.restore(state)
            self.metrics.load_state_dict(state.metrics_state_dict)
            start_step = state.step

        self.metrics.start_session(start_step)
        self.log_plan(start_step)
        step_logger: StepLogger = StepLogger(TrainingPhase.PRETRAIN, start_step, self.pretrainer.max_steps)
        for step in range(start_step, self.pretrainer.max_steps):
            self.report(step, step_logger.elapsed_minutes)
            result = self.pretrainer.train_step(step)
            step_logger.log(step, result)
            self.metrics.add_step(step + 1, result)
            if (step + 1) % self.pretrainer.config.checkpoint_every == 0:
                self.pretrainer.save_resume_state(step + 1, self.metrics.state_dict())
                publish_run_files(self.metrics, self.pretrainer.paths)

        self.report(self.pretrainer.max_steps, step_logger.elapsed_minutes)
        save_checkpoint(self.pretrainer.model, self.pretrainer.inputs.tokenizer, self.pretrainer.paths.root)
        self.metrics.finish()
        publish_run_files(self.metrics, self.pretrainer.paths)
        self.pretrainer.paths.resume_state.unlink(missing_ok=True)
        LOGGER.info("Pretraining finished after %.1f min", step_logger.elapsed_minutes)

    def log_plan(self, start_step: int) -> None:
        pretrainer: Pretrainer = self.pretrainer
        total_tokens: int = pretrainer.tokens_per_step * pretrainer.max_steps
        LOGGER.info("Model has %.2fM parameters; loss at init should be about ln(V) = %.2f",
                    pretrainer.model.parameter_count / 1e6, math.log(pretrainer.model.config.vocab_size))
        LOGGER.info("Plan: %d steps from step %d, %d tokens per step, %.1fM tokens, %.2f epochs of %.1fM train tokens",
                    pretrainer.max_steps, start_step, pretrainer.tokens_per_step, total_tokens / 1e6,
                    total_tokens / pretrainer.inputs.meta.train_tokens, pretrainer.inputs.meta.train_tokens / 1e6)

    def report(self, step: int, elapsed_minutes: float) -> None:
        config: PretrainConfig = self.pretrainer.config
        if step % config.eval_every == 0 or step == self.pretrainer.max_steps:
            val_loss: float = self.pretrainer.evaluate()
            bits_per_byte: float = val_loss / math.log(2) / self.pretrainer.inputs.meta.val_bytes_per_token
            LOGGER.info("step %6d | val loss %.3f | val bits per byte %.3f | %.1f min", step, val_loss,
                        bits_per_byte, elapsed_minutes)
            self.metrics.add_eval(step, val_loss, bits_per_byte)

        if step % config.sample_every == 0 or step == self.pretrainer.max_steps:
            self.log_samples(step, ("Paris is", "The sun is", "Albert Einstein was"))

    def log_samples(self, step: int, prompt_sequence: Sequence[str]) -> None:
        tokenizer = self.pretrainer.inputs.tokenizer
        bos_id: int = tokenizer.special_id(SpecialToken.BOS)
        sampler = self.pretrainer.sampler
        for prompt in prompt_sequence:
            result = sampler.generate([bos_id, *tokenizer.encode(prompt)])
            completion: str = tokenizer.decode(result.token_ids)
            LOGGER.info("sample: %r -> %r", prompt, completion)
            self.metrics.add_sample(step, prompt, completion)


def run_pretraining(data_paths: DataPaths, output_dir: Path, model_config: ModelConfig,
                    train_config: PretrainConfig, resume: bool) -> None:
    inputs: PretrainInputs = load_pretrain_inputs(data_paths, model_config.max_seq_len, train_config.micro_batch_size)
    sized_model_config: ModelConfig = replace(model_config, vocab_size=inputs.meta.vocab_size)
    torch.manual_seed(train_config.seed)
    model: TinyLlama = TinyLlama(sized_model_config)
    pretrainer: Pretrainer = Pretrainer(model, inputs, train_config, output_dir)
    metrics: RunMetrics = RunMetrics(pretrainer.run_setup())
    PretrainRunner(pretrainer, metrics).run(resume)
