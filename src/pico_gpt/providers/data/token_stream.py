import itertools
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from pico_gpt.exceptions import DataError
from pico_gpt.models.article import Article
from pico_gpt.models.corpus_meta import TokenFileStats
from pico_gpt.models.special_tokens import SpecialToken
from pico_gpt.models.tokenizer import PicoTokenizer
from pico_gpt.utils.paths import TEMPORARY_SUFFIX

LOGGER: logging.Logger = logging.getLogger(__name__)

TOKEN_DTYPE: type[np.uint16] = np.uint16


def iter_sentences(article_sequence: Sequence[Article]) -> Iterator[str]:
    for article in article_sequence:
        yield from article.sentences


class TokenStreamWriter:
    def __init__(self, tokenizer: PicoTokenizer) -> None:
        self.tokenizer: PicoTokenizer = tokenizer
        self.bos_id: int = tokenizer.special_id(SpecialToken.BOS)

    def write(self, article_sequence: Sequence[Article], path: Path) -> TokenFileStats:
        token_count: int = 0
        sentence_count: int = 0
        byte_count: int = 0
        temporary_path: Path = path.with_suffix(path.suffix + TEMPORARY_SUFFIX)
        with temporary_path.open("wb") as output_file:
            for sentence_batch in itertools.batched(iter_sentences(article_sequence), 20000):
                token_array: np.ndarray = self.encode_with_bos(sentence_batch)
                token_array.tofile(output_file)
                token_count += int(token_array.size)
                sentence_count += len(sentence_batch)
                byte_count += sum(len((" " + sentence).encode("utf-8")) for sentence in sentence_batch)

        temporary_path.replace(path)
        return TokenFileStats(tokens=token_count, sentences=sentence_count, utf8_bytes=byte_count)

    def encode_with_bos(self, sentence_batch: Sequence[str]) -> np.ndarray:
        id_list_list: list[list[int]] = self.tokenizer.encode_batch(sentence_batch)
        return np.concatenate([np.array([self.bos_id, *id_list], dtype=TOKEN_DTYPE) for id_list in id_list_list])


def open_token_stream(path: Path, expected_tokens: int) -> np.ndarray:
    if not path.is_file():
        raise DataError(f"Token file {path} does not exist; run 'pico-gpt tokenize' first")

    token_array: np.ndarray = np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
    if token_array.size != expected_tokens:
        raise DataError(f"Token file {path} has {token_array.size} tokens; meta says {expected_tokens}")

    return token_array
