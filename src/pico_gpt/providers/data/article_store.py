import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from pico_gpt.exceptions import DataError
from pico_gpt.models.article import Article
from pico_gpt.utils.paths import TEMPORARY_SUFFIX

TITLE_KEY: str = "title"
SENTENCES_KEY: str = "sentences"
TEXT_ENCODING: str = "utf-8"


def write_articles(path: Path, article_iterable: Iterable[Article]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path = path.with_suffix(path.suffix + TEMPORARY_SUFFIX)
    with temporary_path.open("w", encoding=TEXT_ENCODING) as output_file:
        for article in article_iterable:
            record_dict: dict[str, str | list[str]] = {TITLE_KEY: article.title, SENTENCES_KEY: list(article.sentences)}
            output_file.write(json.dumps(record_dict, ensure_ascii=False) + "\n")

    temporary_path.replace(path)


def file_sha256(path: Path) -> str:
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def parse_article(line: str, line_number: int, path: Path) -> Article:
    try:
        record_dict: dict[str, object] = json.loads(line)
        title: object = record_dict[TITLE_KEY]
        sentence_list: object = record_dict[SENTENCES_KEY]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise DataError(f"Malformed article record at {path}:{line_number}") from error

    if not isinstance(title, str) or not isinstance(sentence_list, list):
        raise DataError(f"Article record at {path}:{line_number} has wrong field types")

    return Article(title=title, sentences=tuple(str(sentence) for sentence in sentence_list))


def read_articles(path: Path) -> Iterator[Article]:
    if not path.is_file():
        raise DataError(f"Article file {path} does not exist; run 'pico-gpt prepare' first")

    with path.open(encoding=TEXT_ENCODING) as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if line.strip():
                yield parse_article(line, line_number, path)
