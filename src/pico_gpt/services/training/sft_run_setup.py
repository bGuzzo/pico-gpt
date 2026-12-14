import logging
from pathlib import Path

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.models.sft_dataset import SftDataset
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.models.training.plan import ChatMixFacts, PhasePlan
from pico_gpt.models.training.run_setup import RunSetup
from pico_gpt.services.training.sft_batching import batch_count

LOGGER: logging.Logger = logging.getLogger(__name__)


def sft_run_setup(model_config: ModelConfig, parameter_count: int, config: SftConfig, dataset: SftDataset,
                  base_dir: Path) -> RunSetup:
    steps_per_epoch: int = batch_count(len(dataset.examples), config.batch_size)
    return RunSetup(
        phase=TrainingPhase.SFT,
        plan=PhasePlan(total_steps=config.epochs * steps_per_epoch, steps_per_epoch=steps_per_epoch,
                       tokens_per_step=None),
        model_config=model_config, parameter_count=parameter_count, phase_config=config,
        data_facts=ChatMixFacts(base_checkpoint=str(base_dir), chat_count=len(dataset.examples),
                                token_count=dataset.token_count,
                                count_by_source_dict={source.value: count
                                                      for source, count in dataset.count_by_source_dict.items()}),
    )
