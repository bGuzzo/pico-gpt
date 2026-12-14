import logging
from pathlib import Path

import torch

from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.models.article import Article
from pico_gpt.models.chat_template import ChatTemplate
from pico_gpt.models.corpus_meta import CorpusMeta
from pico_gpt.models.sft_dataset import SftDataset
from pico_gpt.providers.data.article_store import read_articles
from pico_gpt.providers.data.hub_source import DOLLY, EVERYDAY_CONVERSATIONS, load_hub_dataset
from pico_gpt.providers.data.sentence_splitter import ensure_punkt_model
from pico_gpt.providers.training.checkpoint_store import LoadedCheckpoint, load_checkpoint, save_checkpoint
from pico_gpt.services.data.sft_dataset_provider import SftDatasetProvider
from pico_gpt.services.training.reporting_service import publish_run_files
from pico_gpt.services.training.run_metrics import RunMetrics
from pico_gpt.services.training.sft_evaluator import SftEvaluation, evaluate_sft
from pico_gpt.services.training.sft_run_setup import sft_run_setup
from pico_gpt.services.training.sft_trainer import SftTrainer
from pico_gpt.utils.paths import CheckpointPaths, DataPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


def run_sft(data_paths: DataPaths, base_dir: Path, output_dir: Path, config: SftConfig) -> None:
    ensure_punkt_model()
    checkpoint: LoadedCheckpoint = load_checkpoint(base_dir)
    meta: CorpusMeta = CorpusMeta.load(data_paths.meta)
    article_list: list[Article] = list(read_articles(data_paths.articles))
    meta.verify_articles(data_paths.articles, len(article_list))
    template: ChatTemplate = ChatTemplate(checkpoint.tokenizer)
    provider: SftDatasetProvider = SftDatasetProvider(template, checkpoint.model.config.max_seq_len, config)
    dataset: SftDataset = provider.build(article_list, frozenset(meta.val_titles),
                                         load_hub_dataset(EVERYDAY_CONVERSATIONS), load_hub_dataset(DOLLY))
    paths: CheckpointPaths = CheckpointPaths(output_dir)
    metrics: RunMetrics = RunMetrics(
        sft_run_setup(checkpoint.model.config, checkpoint.model.parameter_count, config, dataset, base_dir))
    metrics.start_session(0)
    torch.manual_seed(config.seed)
    SftTrainer(checkpoint.model, config, template.bos_id, metrics, paths).run(dataset)
    save_checkpoint(checkpoint.model, checkpoint.tokenizer, output_dir)
    evaluation: SftEvaluation = evaluate_sft(checkpoint.model, template, dataset, article_list, config)
    metrics.add_evaluation(evaluation.answers, evaluation.stats)
    metrics.finish()
    publish_run_files(metrics, paths)
