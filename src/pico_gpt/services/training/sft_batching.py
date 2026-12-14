import random
from collections.abc import Iterator, Sequence

import torch

from pico_gpt.models.chat_template import RenderedChat


def batch_count(example_count: int, batch_size: int) -> int:
    return example_count // batch_size


def collate(example_sequence: Sequence[RenderedChat], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width: int = max(len(example.token_ids) for example in example_sequence) - 1
    input_ids: torch.Tensor = torch.full((len(example_sequence), width), pad_id, dtype=torch.long)
    target_ids: torch.Tensor = torch.full((len(example_sequence), width), -1, dtype=torch.long)
    for row, example in enumerate(example_sequence):
        token_tensor: torch.Tensor = torch.tensor(example.token_ids, dtype=torch.long)
        reply_mask: torch.Tensor = torch.tensor(example.loss_mask[1:], dtype=torch.bool)
        length: int = len(example.token_ids) - 1
        input_ids[row, :length] = token_tensor[:-1]
        target_ids[row, :length] = token_tensor[1:].masked_fill(~reply_mask, -1)

    return input_ids, target_ids


def iter_batches(example_sequence: Sequence[RenderedChat], batch_size: int, pad_id: int,
                 rng: random.Random) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    order_list: list[int] = list(range(len(example_sequence)))
    rng.shuffle(order_list)
    for batch_index in range(batch_count(len(order_list), batch_size)):
        start: int = batch_index * batch_size
        batch_list: list[RenderedChat] = [example_sequence[index] for index in order_list[start:start + batch_size]]
        yield collate(batch_list, pad_id)
