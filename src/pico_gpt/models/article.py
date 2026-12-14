from dataclasses import dataclass

from pico_gpt.exceptions import DataError


@dataclass(frozen=True)
class Article:
    title: str
    sentences: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.title:
            raise DataError("An article must have a non-empty title")

        if not self.sentences:
            raise DataError(f"Article '{self.title}' has no sentences")

    @property
    def lead_sentence(self) -> str:
        return self.sentences[0]


@dataclass(frozen=True)
class CorpusStats:
    articles_read: int
    articles_kept: int
    sentences: int
    characters: int
