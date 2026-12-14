import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.exceptions import ChatError
from pico_gpt.models.tiny_llama import TinyLlama

LOGGER: logging.Logger = logging.getLogger(__name__)

TokenCallback = Callable[[int], None]
NEGATIVE_INFINITY: float = float("-inf")


@dataclass(frozen=True)
class GenerationResult:
    token_ids: tuple[int, ...]
    stopped: bool


def filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k == 0 or top_k >= logits.numel():
        return logits

    kth_largest: torch.Tensor = torch.topk(logits, top_k).values[-1]
    return logits.masked_fill(logits < kth_largest, NEGATIVE_INFINITY)


def filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits

    sorted_logits: torch.Tensor
    sorted_indices: torch.Tensor
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probabilities: torch.Tensor = torch.softmax(sorted_logits, dim=-1)
    mass_before_token: torch.Tensor = torch.cumsum(sorted_probabilities, dim=-1) - sorted_probabilities
    sorted_remove_mask: torch.Tensor = mass_before_token >= top_p
    remove_mask: torch.Tensor = torch.zeros_like(sorted_remove_mask).scatter(0, sorted_indices, sorted_remove_mask)
    return logits.masked_fill(remove_mask, NEGATIVE_INFINITY)


class TokenSampler:
    def __init__(self, model: TinyLlama, config: SamplingConfig, stop_token_ids: frozenset[int],
                 context_length: int) -> None:
        self.model: TinyLlama = model
        self.config: SamplingConfig = config
        self.stop_token_ids: frozenset[int] = stop_token_ids
        self.context_length: int = min(context_length, model.config.max_seq_len)
        self.generator: torch.Generator = torch.Generator()
        if config.seed is not None:
            self.generator.manual_seed(config.seed)

    def validate_prompt(self, prompt_ids: Sequence[int]) -> None:
        if not prompt_ids:
            raise ChatError("The prompt has no tokens")

    def generate(self, prompt_ids: Sequence[int], on_token: TokenCallback | None = None) -> GenerationResult:
        self.validate_prompt(prompt_ids)
        was_training: bool = self.model.training
        self.model.eval()
        try:
            return self.generate_tokens(prompt_ids, on_token)
        finally:
            self.model.train(was_training)

    @torch.inference_mode()
    def generate_tokens(self, prompt_ids: Sequence[int], on_token: TokenCallback | None) -> GenerationResult:
        context: torch.Tensor = torch.tensor([list(prompt_ids)[-self.context_length:]], dtype=torch.long)
        new_id_list: list[int] = []
        for _ in range(self.config.max_new_tokens):
            logits: torch.Tensor = self.model(context[:, -self.context_length:])[0, -1].float()
            next_id: int = self.pick_next_token(logits)
            if next_id in self.stop_token_ids:
                return GenerationResult(token_ids=tuple(new_id_list), stopped=True)

            new_id_list.append(next_id)
            if on_token is not None:
                on_token(next_id)

            context = torch.cat([context, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
            context = context[:, -self.context_length:]

        return GenerationResult(token_ids=tuple(new_id_list), stopped=False)

    def pick_next_token(self, logits: torch.Tensor) -> int:
        if self.config.temperature == 0.0:
            return int(torch.argmax(logits).item())

        filtered_logits: torch.Tensor = filter_top_k(logits / self.config.temperature, self.config.top_k)
        filtered_logits = filter_top_p(filtered_logits, self.config.top_p)
        probabilities: torch.Tensor = torch.softmax(filtered_logits, dim=-1)
        return int(torch.multinomial(probabilities, 1, generator=self.generator).item())
