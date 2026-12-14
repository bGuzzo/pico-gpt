import numpy as np
import torch

from pico_gpt.exceptions import DataError
from pico_gpt.models.corpus_meta import CorpusMeta
from pico_gpt.models.tokenizer import PicoTokenizer
from pico_gpt.providers.data.token_stream import open_token_stream
from pico_gpt.utils.paths import DataPaths


class TokenWindowSampler:
    def __init__(self, token_array: np.ndarray, context_length: int, batch_size: int) -> None:
        if token_array.size < context_length + 1:
            raise DataError(f"Token stream has {token_array.size} tokens; need at least {context_length + 1}")

        self.token_array: np.ndarray = token_array
        self.context_length: int = context_length
        self.batch_size: int = batch_size

    def sample(self, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        start_count: int = self.token_array.size - self.context_length
        start_list: list[int] = torch.randint(start_count, (self.batch_size,), generator=generator).tolist()
        window_array: np.ndarray = np.stack([self.token_array[start:start + self.context_length + 1]
                                             for start in start_list])
        window_tensor: torch.Tensor = torch.from_numpy(window_array.astype(np.int64))
        return window_tensor[:, :-1], window_tensor[:, 1:]


class PretrainInputs:
    def __init__(self, tokenizer: PicoTokenizer, meta: CorpusMeta, train_sampler: TokenWindowSampler,
                 val_sampler: TokenWindowSampler) -> None:
        self.tokenizer: PicoTokenizer = tokenizer
        self.meta: CorpusMeta = meta
        self.train_sampler: TokenWindowSampler = train_sampler
        self.val_sampler: TokenWindowSampler = val_sampler


def load_pretrain_inputs(data_paths: DataPaths, context_length: int, batch_size: int) -> PretrainInputs:
    meta: CorpusMeta = CorpusMeta.load(data_paths.meta)
    tokenizer: PicoTokenizer = PicoTokenizer.load(data_paths.tokenizer)
    if tokenizer.vocab_size != meta.vocab_size:
        raise DataError(f"Tokenizer has {tokenizer.vocab_size} tokens; meta says {meta.vocab_size}")

    train_array: np.ndarray = open_token_stream(data_paths.train_tokens, meta.train_tokens)
    val_array: np.ndarray = open_token_stream(data_paths.val_tokens, meta.val_tokens)
    return PretrainInputs(
        tokenizer=tokenizer, meta=meta,
        train_sampler=TokenWindowSampler(train_array, context_length, batch_size),
        val_sampler=TokenWindowSampler(val_array, context_length, batch_size),
    )
