from dataclasses import dataclass

from pico_gpt.configs.model_config import ModelConfig
from pico_gpt.configs.pretrain_config import PretrainConfig
from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.models.training.plan import ChatMixFacts, CorpusFacts, PhasePlan


@dataclass(frozen=True)
class RunSetup:
    phase: TrainingPhase
    plan: PhasePlan
    model_config: ModelConfig
    parameter_count: int
    phase_config: PretrainConfig | SftConfig
    data_facts: CorpusFacts | ChatMixFacts
