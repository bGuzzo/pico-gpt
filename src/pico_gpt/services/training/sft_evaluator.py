import logging
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from nltk.tokenize import sent_tokenize

from pico_gpt.configs.sampling_config import SamplingConfig
from pico_gpt.configs.sft_config import SftConfig
from pico_gpt.models.article import Article
from pico_gpt.models.chat_template import ChatRole, ChatTemplate, ChatTurn
from pico_gpt.models.generation import GenerationResult, TokenSampler
from pico_gpt.models.sft_dataset import ProbeTitles, SftDataset
from pico_gpt.models.tiny_llama import TinyLlama
from pico_gpt.models.training.records import AnswerRecord, AnswerStats

LOGGER: logging.Logger = logging.getLogger(__name__)

PROBE_QUESTION_TEMPLATE: str = "What is {}?"


@dataclass(frozen=True)
class SftEvaluation:
    answers: tuple[AnswerRecord, ...]
    stats: AnswerStats | None


class SftEvaluator:
    def __init__(self, model: TinyLlama, template: ChatTemplate, sampling: SamplingConfig) -> None:
        self.template: ChatTemplate = template
        self.sampler: TokenSampler = TokenSampler(model, sampling, template.reply_stop_ids)

    def answer(self, question: str) -> GenerationResult:
        return self.sampler.generate(self.template.render_prompt([ChatTurn(ChatRole.USER, question)]))

    def iter_answers(self, group: str, question_sequence: Sequence[str]) -> Iterator[AnswerRecord]:
        for question in question_sequence:
            result: GenerationResult = self.answer(question)
            answer_text: str = self.template.tokenizer.decode(result.token_ids).strip()
            stop_note: str = "" if result.stopped else " [no stop]"
            LOGGER.info("Q: %s | A: %s%s", question, answer_text, stop_note)
            yield AnswerRecord(group=group, question=question, answer=answer_text, stopped=result.stopped)

    def iter_probe_answers(self, probes: ProbeTitles) -> Iterator[AnswerRecord]:
        for group_name, title_tuple in probes.title_by_group_dict.items():
            LOGGER.info("Probe group %s", group_name)
            yield from self.iter_answers(group_name, [PROBE_QUESTION_TEMPLATE.format(title) for title in title_tuple])

    def measure(self, question_sequence: Sequence[str]) -> AnswerStats:
        stopped_list: list[bool] = []
        one_sentence_list: list[bool] = []
        for question in question_sequence:
            result: GenerationResult = self.answer(question)
            answer_text: str = self.template.tokenizer.decode(result.token_ids).strip()
            stopped_list.append(result.stopped)
            one_sentence_list.append(bool(answer_text) and len(sent_tokenize(answer_text)) == 1)

        return AnswerStats(question_count=len(question_sequence), stop_rate=float(np.mean(stopped_list)),
                           one_sentence_rate=float(np.mean(one_sentence_list)))


def evaluate_sft(model: TinyLlama, template: ChatTemplate, dataset: SftDataset,
                 article_sequence: Sequence[Article], config: SftConfig) -> SftEvaluation:
    evaluator: SftEvaluator = SftEvaluator(model, template, config.eval_sampling)
    answer_tuple: tuple[AnswerRecord, ...] = (*evaluator.iter_answers("fixed", (
    "Hi!", "How are you today?", "What is the capital of France?", "What is the Moon?",
    "Tell me about cats.", "Who was Albert Einstein?",
)),
                                              *evaluator.iter_probe_answers(dataset.probes))
    if config.eval_question_count == 0:
        return SftEvaluation(answers=answer_tuple, stats=None)

    sample_count: int = min(config.eval_question_count, len(article_sequence))
    sampled_list: list[Article] = random.Random(3).sample(list(article_sequence), sample_count)
    stats: AnswerStats = evaluator.measure([PROBE_QUESTION_TEMPLATE.format(article.title) for article in sampled_list])
    LOGGER.info("%d random 'What is X?' questions: stopped %.0f%%, one sentence %.0f%%", len(sampled_list),
                100 * stats.stop_rate, 100 * stats.one_sentence_rate)
    return SftEvaluation(answers=answer_tuple, stats=stats)
