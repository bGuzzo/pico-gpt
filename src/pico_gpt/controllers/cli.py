import logging
import sys
from collections.abc import Callable
from pathlib import Path

import click
import torch

from pico_gpt.configs.chat_config_file import load_chat_config_file
from pico_gpt.configs.logging_setup import configure_logging
from pico_gpt.configs.model_config_file import ModelConfigFile, load_model_config_file
from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.controllers.options import (DIRECTORY, EXISTING_DIRECTORY, EXISTING_FILE, MODEL_CONFIG_OPTION)
from pico_gpt.exceptions import PicoGptError
from pico_gpt.models.chat_template import ChatTemplate
from pico_gpt.models.generation import TokenSampler
from pico_gpt.models.article import Article
from pico_gpt.providers.data.article_store import read_articles
from pico_gpt.providers.data.corpus_provider import CorpusBuilder
from pico_gpt.providers.data.hub_source import SIMPLE_WIKIPEDIA, load_hub_dataset
from pico_gpt.providers.data.sentence_splitter import ensure_punkt_model
from pico_gpt.providers.training.checkpoint_store import LoadedCheckpoint, load_checkpoint
from pico_gpt.providers.training.loss_plot import save_loss_plot
from pico_gpt.services.chat.chat_repl import ChatRepl
from pico_gpt.services.chat.chat_session import ChatSession
from pico_gpt.services.data.tokenize_service import build_token_streams
from pico_gpt.services.training.pretrain_runner import run_pretraining
from pico_gpt.services.training.sft_runner import run_sft
from pico_gpt.utils.paths import CheckpointPaths, DataPaths

LOGGER: logging.Logger = logging.getLogger(__name__)

LOG_LEVEL_CHOICES: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR")
DEFAULT_LOG_LEVEL: str = "INFO"
DEFAULT_DATA_DIR: Path = Path("data")
DEFAULT_BASE_CHECKPOINT_DIR: Path = Path("checkpoints/base")
DEFAULT_SFT_CHECKPOINT_DIR: Path = Path("checkpoints/sft")
DEFAULT_CHAT_CONFIG_PATH: Path = Path("config/chat_config.yaml")


@click.group()
@click.option("--log-level", type=click.Choice(LOG_LEVEL_CHOICES), default=DEFAULT_LOG_LEVEL, show_default=True)
@click.option("--threads", type=click.IntRange(min=1), default=None, help="Torch CPU threads. Default: torch's choice.")
def cli(log_level: str, threads: int | None) -> None:
    configure_logging(log_level)
    if threads is not None:
        torch.set_num_threads(threads)


@cli.command()
@click.option("--data-dir", type=DIRECTORY, default=DEFAULT_DATA_DIR, show_default=True)
@click.option("--max-articles", type=click.IntRange(min=1), default=None)
def prepare(data_dir: Path, max_articles: int | None) -> None:
    ensure_punkt_model()
    CorpusBuilder(load_hub_dataset(SIMPLE_WIKIPEDIA)).build(DataPaths(data_dir).articles, max_articles)


@cli.command()
@click.option("--data-dir", type=EXISTING_DIRECTORY, default=DEFAULT_DATA_DIR, show_default=True)
@MODEL_CONFIG_OPTION
def tokenize(data_dir: Path, config_path: Path) -> None:
    config_file: ModelConfigFile = load_model_config_file(config_path)
    article_list: list[Article] = list(read_articles(DataPaths(data_dir).articles))
    build_token_streams(article_list, DataPaths(data_dir), config_file.tokenizer.vocab_size)


@cli.command()
@click.option("--data-dir", type=EXISTING_DIRECTORY, default=DEFAULT_DATA_DIR, show_default=True)
@click.option("--output-dir", type=DIRECTORY, default=DEFAULT_BASE_CHECKPOINT_DIR, show_default=True)
@MODEL_CONFIG_OPTION
@click.option("--resume", is_flag=True)
def pretrain(data_dir: Path, output_dir: Path, config_path: Path, resume: bool) -> None:
    config_file: ModelConfigFile = load_model_config_file(config_path)
    run_pretraining(DataPaths(data_dir), output_dir, config_file.model, config_file.pretrain, resume)


@cli.command()
@click.option("--data-dir", type=EXISTING_DIRECTORY, default=DEFAULT_DATA_DIR, show_default=True)
@click.option("--base-checkpoint", type=EXISTING_DIRECTORY, default=DEFAULT_BASE_CHECKPOINT_DIR, show_default=True)
@click.option("--output-dir", type=DIRECTORY, default=DEFAULT_SFT_CHECKPOINT_DIR, show_default=True)
@MODEL_CONFIG_OPTION
def sft(data_dir: Path, base_checkpoint: Path, output_dir: Path, config_path: Path) -> None:
    config_file: ModelConfigFile = load_model_config_file(config_path)
    run_sft(DataPaths(data_dir), base_checkpoint, output_dir, config_file.sft)


@cli.command()
@click.option("--checkpoint", type=EXISTING_DIRECTORY, default=DEFAULT_SFT_CHECKPOINT_DIR, show_default=True)
@click.option("--config", "config_path", type=EXISTING_FILE, default=DEFAULT_CHAT_CONFIG_PATH, show_default=True)
@click.option("--max-context-length", type=click.IntRange(min=2), default=256, show_default=True,
              help="Tokens kept in the chat context.")
@click.option("--temperature", type=click.FloatRange(min=0), default=None)
@click.option("--top-k", type=click.IntRange(min=0), default=None)
@click.option("--top-p", type=click.FloatRange(0, 1, min_open=True), default=None)
@click.option("--max-new-tokens", type=click.IntRange(min=1), default=None)
@click.option("--seed", type=click.IntRange(min=0), default=None)
@click.option("--prompt", type=str, default=None)
def chat(checkpoint: Path, config_path: Path, max_context_length: int, temperature: float | None,
         top_k: int | None, top_p: float | None, max_new_tokens: int | None, seed: int | None,
         prompt: str | None) -> None:
    sampling: SamplingConfig = load_chat_config_file(config_path).with_overrides(
        temperature=temperature, top_k=top_k, top_p=top_p, max_new_tokens=max_new_tokens, seed=seed)
    LOGGER.info("Chat sampling after command-line overrides: %s", sampling)
    loaded: LoadedCheckpoint = load_checkpoint(checkpoint)
    template: ChatTemplate = ChatTemplate(loaded.tokenizer)
    sampler: TokenSampler = TokenSampler(loaded.model, sampling, template.reply_stop_ids, max_context_length)
    session: ChatSession = ChatSession(template, sampler)
    repl: ChatRepl = ChatRepl(session, input, sys.stdout)
    if prompt is not None:
        repl.ask(prompt)
        return

    repl.run()


@cli.command()
@click.argument("metrics_paths", nargs=-1, required=True, type=EXISTING_FILE)
def plot(metrics_paths: tuple[Path, ...]) -> None:
    for metrics_path in metrics_paths:
        save_loss_plot(metrics_path, CheckpointPaths(metrics_path.parent).loss_plot)


def main() -> None:
    try:
        cli()
    except PicoGptError as error:
        LOGGER.error("pico-gpt stopped: %s", error, exc_info=True)
        sys.exit(1)
