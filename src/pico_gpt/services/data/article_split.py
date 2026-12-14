import random
from collections.abc import Sequence
from dataclasses import dataclass

from pico_gpt.exceptions import DataError
from pico_gpt.models.article import Article


@dataclass(frozen=True)
class ArticleSplit:
    train_articles: list[Article]
    val_articles: list[Article]

    @property
    def val_titles(self) -> frozenset[str]:
        return frozenset(article.title for article in self.val_articles)


def split_articles(article_sequence: Sequence[Article], denominator: int, seed: int) -> ArticleSplit:
    if len(article_sequence) < denominator:
        raise DataError(f"Need at least {denominator} articles, got {len(article_sequence)}")

    shuffled_list: list[Article] = list(article_sequence)
    random.Random(seed).shuffle(shuffled_list)
    val_count: int = len(shuffled_list) // denominator
    return ArticleSplit(train_articles=shuffled_list[val_count:], val_articles=shuffled_list[:val_count])
