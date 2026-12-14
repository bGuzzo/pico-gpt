import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import datasets

from pico_gpt.exceptions import DataError
from pico_gpt.models.article import Article, CorpusStats
from pico_gpt.providers.data.article_store import write_articles
from pico_gpt.providers.data.sentence_splitter import extract_sentences

LOGGER: logging.Logger = logging.getLogger(__name__)

TEXT_COLUMN: str = "text"
TITLE_COLUMN: str = "title"


class CorpusBuilder:
    def __init__(self, wikipedia_rows: datasets.Dataset) -> None:
        self.wikipedia_rows: datasets.Dataset = wikipedia_rows
        self.articles_read: int = 0
        self.articles_kept: int = 0
        self.sentence_count: int = 0
        self.character_count: int = 0

    def reset_counters(self) -> None:
        self.articles_read = 0
        self.articles_kept = 0
        self.sentence_count = 0
        self.character_count = 0

    def build(self, output_path: Path, max_articles: int | None) -> CorpusStats:
        self.reset_counters()
        write_articles(output_path, self.iter_articles(max_articles))
        if self.articles_kept == 0:
            raise DataError("No article produced a clean sentence; check the input dataset")

        stats: CorpusStats = CorpusStats(articles_read=self.articles_read, articles_kept=self.articles_kept,
                                         sentences=self.sentence_count, characters=self.character_count)
        LOGGER.info("Wrote %d articles (%d read), %d sentences, %.1fM characters to %s",
                    stats.articles_kept, stats.articles_read, stats.sentences, stats.characters / 1e6, output_path)
        return stats

    def iter_articles(self, max_articles: int | None) -> Iterator[Article]:
        rows: datasets.Dataset = self.wikipedia_rows.select_columns([TITLE_COLUMN, TEXT_COLUMN])
        if max_articles is not None:
            rows = rows.select(range(min(max_articles, len(rows))))

        for batch_dict in rows.iter(batch_size=1000):
            yield from self.articles_from_batch(batch_dict[TITLE_COLUMN], batch_dict[TEXT_COLUMN])

    def articles_from_batch(self, title_sequence: Sequence[str], text_sequence: Sequence[str]) -> Iterator[Article]:
        for title, text in zip(title_sequence, text_sequence, strict=True):
            self.articles_read += 1
            if self.articles_read % 50000 == 0:
                LOGGER.info("Read %d Wikipedia articles, kept %d", self.articles_read, self.articles_kept)

            sentence_list: list[str] = extract_sentences(text)
            if not title or not sentence_list:
                continue

            self.articles_kept += 1
            self.sentence_count += len(sentence_list)
            self.character_count += sum(len(sentence) for sentence in sentence_list)
            yield Article(title=title, sentences=tuple(sentence_list))
