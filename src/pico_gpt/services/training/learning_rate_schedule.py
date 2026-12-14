import math

from pico_gpt.configs.pretrain_config import PretrainConfig


def cosine_learning_rate(step: int, max_steps: int, config: PretrainConfig) -> float:
    if step < config.warmup_steps:
        return config.lr_max * (step + 1) / config.warmup_steps

    progress: float = (step - config.warmup_steps) / max(1, max_steps - config.warmup_steps)
    return config.lr_min + 0.5 * (config.lr_max - config.lr_min) * (1.0 + math.cos(math.pi * progress))
