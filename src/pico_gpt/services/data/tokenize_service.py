import logging
from collections.abc import Sequence

from pico_gpt.models.article import Article
from pico_gpt.models.corpus_meta import CorpusMeta, TokenFileStats
from pico_gpt.models.tokenizer import PicoTokenizer
from pico_gpt.providers.data.article_store import file_sha256
from pico_gpt.providers.data.token_stream import TokenStreamWriter, iter_sentences
from pico_gpt.services.data.article_split import ArticleSplit, split_articles
from pico_gpt.utils.paths import DataPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


def build_token_streams(article_sequence: Sequence[Article], data_paths: DataPaths, vocab_size: int) -> CorpusMeta:
    split: ArticleSplit = split_articles(article_sequence, 100, 0)
    LOGGER.info("Split %d articles into %d train and %d validation articles",
                len(article_sequence), len(split.train_articles), len(split.val_articles))

    tokenizer: PicoTokenizer = PicoTokenizer.train(iter_sentences(split.train_articles), vocab_size)
    tokenizer.save(data_paths.tokenizer)

    writer: TokenStreamWriter = TokenStreamWriter(tokenizer)
    train_stats: TokenFileStats = writer.write(split.train_articles, data_paths.train_tokens)
    val_stats: TokenFileStats = writer.write(split.val_articles, data_paths.val_tokens)
    for split_name, stats in (("train", train_stats), ("val", val_stats)):
        LOGGER.info("Wrote %s token file: %d sentences, %.2fM tokens, %.2f bytes per token",
                    split_name, stats.sentences, stats.tokens / 1e6, stats.utf8_bytes / max(stats.tokens, 1))

    meta: CorpusMeta = CorpusMeta(
        vocab_size=tokenizer.vocab_size, bos_id=writer.bos_id, train_tokens=train_stats.tokens,
        val_tokens=val_stats.tokens, val_bytes_per_token=val_stats.utf8_bytes / max(val_stats.tokens, 1),
        val_titles=tuple(sorted(split.val_titles)), article_count=len(article_sequence),
        articles_sha256=file_sha256(data_paths.articles),
    )
    meta.save(data_paths.meta)
    return meta
