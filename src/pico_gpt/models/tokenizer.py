import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from pico_gpt.exceptions import DataError
from pico_gpt.models.special_tokens import SpecialToken

LOGGER: logging.Logger = logging.getLogger(__name__)

LEADING_SPACE: str = " "


def resolve_special_ids(tokenizer: Tokenizer) -> dict[SpecialToken, int]:
    special_id_dict: dict[SpecialToken, int] = {}
    for special_token in SpecialToken:
        token_id: int | None = tokenizer.token_to_id(special_token.value)
        if token_id is None:
            raise DataError(f"Tokenizer has no special token {special_token.value}")

        special_id_dict[special_token] = token_id

    return special_id_dict


class PicoTokenizer:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer: Tokenizer = tokenizer
        self.special_id_dict: dict[SpecialToken, int] = resolve_special_ids(tokenizer)

    @classmethod
    def train(cls, sentence_iterable: Iterable[str], vocab_size: int) -> "PicoTokenizer":
        tokenizer: Tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}|"""
                      r""" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tokenizer.decoder = decoders.ByteLevel()
        trainer: trainers.BpeTrainer = trainers.BpeTrainer(
            vocab_size=vocab_size, special_tokens=[token.value for token in SpecialToken],
            min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator((LEADING_SPACE + sentence for sentence in sentence_iterable), trainer)
        LOGGER.info("Trained a byte-level BPE tokenizer with %d tokens", tokenizer.get_vocab_size())
        return cls(tokenizer)

    @classmethod
    def load(cls, path: Path) -> "PicoTokenizer":
        if not path.is_file():
            raise DataError(f"Tokenizer file {path} does not exist")

        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def special_id(self, special_token: SpecialToken) -> int:
        return self.special_id_dict[special_token]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(LEADING_SPACE + text.strip(), add_special_tokens=False).ids

    def encode_batch(self, text_sequence: Sequence[str]) -> list[list[int]]:
        prefixed_text_list: list[str] = [LEADING_SPACE + text.strip() for text in text_sequence]
        return [encoding.ids for encoding in self.tokenizer.encode_batch(prefixed_text_list, add_special_tokens=False)]

    def decode(self, token_id_sequence: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_id_sequence), skip_special_tokens=True)
