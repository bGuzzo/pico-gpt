import logging
import random
import time

import torch

from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.exceptions import DataError
from pico_gpt.models.sft_dataset import SftDataset
from pico_gpt.models.tiny_llama import TinyLlama
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.services.training.optimizer import (StepLogger, StepResult, build_adamw, clip_and_step,
                                                  set_learning_rate)
from pico_gpt.services.training.reporting_service import publish_run_files
from pico_gpt.services.training.run_metrics import RunMetrics
from pico_gpt.services.training.sft_batching import batch_count, iter_batches
from pico_gpt.utils.paths import CheckpointPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


class SftTrainer:
    def __init__(self, model: TinyLlama, config: SftConfig, pad_id: int, metrics: RunMetrics,
                 paths: CheckpointPaths) -> None:
        self.model: TinyLlama = model
        self.config: SftConfig = config
        self.pad_id: int = pad_id
        self.metrics: RunMetrics = metrics
        self.paths: CheckpointPaths = paths
        self.optimizer: torch.optim.AdamW = build_adamw(model, config.learning_rate, config.weight_decay)

    def run(self, dataset: SftDataset) -> None:
        if len(dataset.examples) < self.config.batch_size:
            raise DataError(f"The mix has {len(dataset.examples)} chats, fewer than one batch of "
                             f"{self.config.batch_size}")

        total_steps: int = self.config.epochs * batch_count(len(dataset.examples), self.config.batch_size)
        LOGGER.info("Fine-tuning for %d epochs, %d steps of %d chats", self.config.epochs, total_steps,
                    self.config.batch_size)
        rng: random.Random = random.Random(self.config.seed)
        step_logger: StepLogger = StepLogger(TrainingPhase.SFT, 0, total_steps)
        step: int = 0
        self.model.train()
        for epoch in range(self.config.epochs):
            LOGGER.info("Fine-tuning epoch %d of %d", epoch + 1, self.config.epochs)
            for input_ids, target_ids in iter_batches(dataset.examples, self.config.batch_size, self.pad_id, rng):
                learning_rate: float = self.config.learning_rate * (1.0 - step / total_steps)
                result: StepResult = self.train_step(input_ids, target_ids, learning_rate)
                step_logger.log(step, result)
                step += 1
                self.metrics.add_step(step, result)

            publish_run_files(self.metrics, self.paths)

        LOGGER.info("Fine-tuning finished after %.1f min", step_logger.elapsed_minutes)

    def train_step(self, input_ids: torch.Tensor, target_ids: torch.Tensor, learning_rate: float) -> StepResult:
        started_at: float = time.perf_counter()
        set_learning_rate(self.optimizer, learning_rate)
        loss: torch.Tensor = self.model.loss(input_ids, target_ids)
        loss.backward()
        grad_norm: float = clip_and_step(self.model, self.optimizer, self.config.grad_clip_norm)
        return StepResult(loss=loss.item(), grad_norm=grad_norm, learning_rate=learning_rate,
                          token_count=input_ids.numel(), seconds=time.perf_counter() - started_at)
