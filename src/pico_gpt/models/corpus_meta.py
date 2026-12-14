import json
from dataclasses import asdict, dataclass
from pathlib import Path

from pico_gpt.exceptions import DataError
from pico_gpt.providers.data.article_store import file_sha256
from pico_gpt.utils.record_builder import RecordBuilder

TEXT_ENCODING: str = "utf-8"


@dataclass(frozen=True)
class CorpusMeta:
    vocab_size: int
    bos_id: int
    train_tokens: int
    val_tokens: int
    val_bytes_per_token: float
    val_titles: tuple[str, ...]
    article_count: int
    articles_sha256: str

    def __post_init__(self) -> None:
        if not self.articles_sha256:
            raise DataError("Corpus meta field 'articles_sha256' must be a non-empty string")

    def verify_articles(self, path: Path, article_count: int) -> None:
        if article_count != self.article_count or file_sha256(path) != self.articles_sha256:
            raise DataError(f"{path} changed after 'pico-gpt tokenize' ({article_count} articles now, "
                            f"{self.article_count} then); run 'pico-gpt tokenize' again")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False), encoding=TEXT_ENCODING)

    @classmethod
    def load(cls, path: Path) -> "CorpusMeta":
        if not path.is_file():
            raise DataError(f"Corpus meta file {path} does not exist; run 'pico-gpt tokenize' first")

        try:
            loaded: object = json.loads(path.read_text(encoding=TEXT_ENCODING))
        except json.JSONDecodeError as error:
            raise DataError(f"Corpus meta file {path} is not valid JSON") from error

        if not isinstance(loaded, dict):
            raise DataError(f"Corpus meta file {path} must be a JSON object, got {type(loaded).__name__}")

        return RecordBuilder(str(path), DataError).build(cls, loaded, "")


@dataclass(frozen=True)
class TokenFileStats:
    tokens: int
    sentences: int
    utf8_bytes: int
