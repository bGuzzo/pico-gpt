import logging
import time
from pathlib import Path

import torch

from pico_gpt.configs.pretrain_config import PretrainConfig
from pico_gpt.exceptions import CheckpointError
from pico_gpt.models.corpus_meta import CorpusMeta
from pico_gpt.models.generation import TokenSampler
from pico_gpt.models.special_tokens import SpecialToken
from pico_gpt.models.tiny_llama import TinyLlama
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.models.training.plan import CorpusFacts, PhasePlan
from pico_gpt.models.training.run_setup import RunSetup
from pico_gpt.providers.training.resume_store import ResumeState
from pico_gpt.services.training.learning_rate_schedule import cosine_learning_rate
from pico_gpt.services.training.optimizer import StepResult, build_adamw, clip_and_step, set_learning_rate
from pico_gpt.services.training.pretrain_inputs import PretrainInputs
from pico_gpt.utils.paths import CheckpointPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


class Pretrainer:
    def __init__(self, model: TinyLlama, inputs: PretrainInputs, config: PretrainConfig, output_dir: Path) -> None:
        self.model: TinyLlama = model
        self.inputs: PretrainInputs = inputs
        self.config: PretrainConfig = config
        self.paths: CheckpointPaths = CheckpointPaths(output_dir)
        self.optimizer: torch.optim.AdamW = build_adamw(model, config.lr_max, config.weight_decay)
        self.generator: torch.Generator = torch.Generator().manual_seed(config.seed)
        self.max_steps: int = config.step_count(inputs.meta.train_tokens, model.config.max_seq_len)
        self.tokens_per_step: int = config.tokens_per_step(model.config.max_seq_len)
        self.sampler: TokenSampler = TokenSampler(
            model, config.sampling, frozenset({inputs.tokenizer.special_id(SpecialToken.BOS)}))

    def run_setup(self) -> RunSetup:
        meta: CorpusMeta = self.inputs.meta
        return RunSetup(
            phase=TrainingPhase.PRETRAIN,
            plan=PhasePlan(total_steps=self.max_steps, steps_per_epoch=meta.train_tokens / self.tokens_per_step,
                           tokens_per_step=self.tokens_per_step),
            model_config=self.model.config, parameter_count=self.model.parameter_count, phase_config=self.config,
            data_facts=CorpusFacts(train_tokens=meta.train_tokens, val_tokens=meta.val_tokens,
                                   vocab_size=meta.vocab_size, article_count=meta.article_count,
                                   val_article_count=len(meta.val_titles),
                                   val_bytes_per_token=meta.val_bytes_per_token),
        )

    def train_step(self, step: int) -> StepResult:
        started_at: float = time.perf_counter()
        learning_rate: float = cosine_learning_rate(step, self.max_steps, self.config)
        set_learning_rate(self.optimizer, learning_rate)
        step_loss: float = 0.0
        input_ids: torch.Tensor
        target_ids: torch.Tensor
        for _ in range(self.config.grad_accum_steps):
            input_ids, target_ids = self.inputs.train_sampler.sample(self.generator)
            micro_loss: torch.Tensor = self.model.loss(input_ids, target_ids) / self.config.grad_accum_steps
            micro_loss.backward()
            step_loss += micro_loss.item()

        grad_norm: float = clip_and_step(self.model, self.optimizer, self.config.grad_clip_norm)
        return StepResult(loss=step_loss, grad_norm=grad_norm, learning_rate=learning_rate,
                          token_count=self.tokens_per_step, seconds=time.perf_counter() - started_at)

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        eval_generator: torch.Generator = torch.Generator().manual_seed(123)
        loss_list: list[float] = []
        input_ids: torch.Tensor
        target_ids: torch.Tensor
        for _ in range(self.config.eval_batches):
            input_ids, target_ids = self.inputs.val_sampler.sample(eval_generator)
            loss_list.append(self.model.loss(input_ids, target_ids).item())

        self.model.train()
        return sum(loss_list) / len(loss_list)

    @property
    def run_signature_dict(self) -> dict[str, int | float | str]:
        return {"max_steps": self.max_steps, "micro_batch_size": self.config.micro_batch_size,
                "grad_accum_steps": self.config.grad_accum_steps, "warmup_steps": self.config.warmup_steps,
                "lr_max": self.config.lr_max, "lr_min": self.config.lr_min,
                "weight_decay": self.config.weight_decay, "seed": self.config.seed}

    def save_resume_state(self, step: int, metrics_state_dict: dict[str, list[dict[str, object]]]) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        ResumeState(step=step, model_state_dict=self.model.state_dict(),
                    optimizer_state_dict=self.optimizer.state_dict(), generator_state=self.generator.get_state(),
                    model_config_dict=self.model.config.to_dict(), run_signature_dict=self.run_signature_dict,
                    metrics_state_dict=metrics_state_dict).save(self.paths.resume_state)

    def checkpoint_state(self) -> ResumeState:
        return ResumeState.load(self.paths.resume_state)

    def restore(self, state: ResumeState) -> None:
        if state.model_config_dict != self.model.config.to_dict():
            raise CheckpointError(f"Resume state was saved for model {state.model_config_dict}, "
                                  f"not {self.model.config.to_dict()}")

        if state.run_signature_dict != self.run_signature_dict:
            raise CheckpointError(f"Resume state was saved with settings {state.run_signature_dict}, "
                                  f"not {self.run_signature_dict}; use the same pretrain config")

        if state.step > self.max_steps:
            raise CheckpointError(f"Resume state is at step {state.step}, past max_steps {self.max_steps}")

        self.model.load_state_dict(state.model_state_dict)
        self.optimizer.load_state_dict(state.optimizer_state_dict)
        self.generator.set_state(state.generator_state)
        LOGGER.info("Resumed pretraining at step %d from %s", state.step, self.paths.resume_state)
