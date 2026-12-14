import logging
import random
from collections.abc import Sequence

import datasets

from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.exceptions import DataError
from pico_gpt.models.article import Article
from pico_gpt.models.chat_template import ChatTemplate, ChatTurn, RenderedChat
from pico_gpt.models.sft_dataset import SftDataset, SftSource
from pico_gpt.providers.data.conversation_provider import ShortDollyProvider, build_everyday
from pico_gpt.services.data.wiki_qa_builder import build_wiki_qa

LOGGER: logging.Logger = logging.getLogger(__name__)


class SftDatasetProvider:
    def __init__(self, template: ChatTemplate, max_tokens: int, config: SftConfig) -> None:
        self.template: ChatTemplate = template
        self.max_tokens: int = max_tokens
        self.config: SftConfig = config

    def build(self, article_sequence: Sequence[Article], val_titles: frozenset[str],
              everyday_rows: datasets.Dataset, dolly_rows: datasets.Dataset) -> SftDataset:
        rng: random.Random = random.Random(self.config.seed)
        wiki_qa_list, probes = build_wiki_qa(article_sequence, val_titles, self.config.wiki_qa_count, rng)
        dolly_provider: ShortDollyProvider = ShortDollyProvider(
            self.config.dolly_max_reply_tokens, self.config.dolly_max_reply_sentences, self.template.tokenizer)
        conversation_dict = {
            SftSource.WIKI_QA: wiki_qa_list,
            SftSource.EVERYDAY: build_everyday(everyday_rows),
            SftSource.DOLLY_SHORT: list(dolly_provider.iter_conversations(dolly_rows)),
        }
        example_list: list[RenderedChat] = []
        count_by_source_dict: dict[SftSource, int] = {}
        for source, conversation_list in conversation_dict.items():
            fitted_list: list[RenderedChat] = self.fit_all(conversation_list)
            count_by_source_dict[source] = len(fitted_list)
            example_list.extend(fitted_list)

        if not example_list:
            raise DataError("The fine-tuning mix is empty")

        rng.shuffle(example_list)
        dataset: SftDataset = SftDataset(examples=tuple(example_list), count_by_source_dict=count_by_source_dict,
                                         probes=probes)
        LOGGER.info("Fine-tuning mix: %s, %d chats, %d tokens",
                    {source.value: count for source, count in count_by_source_dict.items()},
                    len(dataset.examples), dataset.token_count)
        return dataset

    def fit_all(self, conversation_list: Sequence[list[ChatTurn]]) -> list[RenderedChat]:
        fitted_list: list[RenderedChat] = []
        for conversation in conversation_list:
            rendered: RenderedChat | None = self.template.fit_for_training(conversation, self.max_tokens)
            if rendered is not None:
                fitted_list.append(rendered)

        return fitted_list
