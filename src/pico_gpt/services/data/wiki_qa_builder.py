import random
from collections.abc import Sequence

from pico_gpt.models.article import Article
from pico_gpt.models.chat_template import ChatRole, ChatTurn
from pico_gpt.models.sft_dataset import PROBE_TITLE_COUNT, ProbeTitles

WikiConversation = list[ChatTurn]


def is_definition_lead(article: Article) -> bool:
    if "(" in article.title or article.title.startswith("List of"):
        return False

    return article.title.lower() in article.lead_sentence[:80].lower()


def wiki_qa_conversation(article: Article, rng: random.Random) -> WikiConversation:
    question: str = rng.choice((
    "What is {}?", "Tell me about {}.", "What do you know about {}?", "Explain {} in one sentence.",
)).format(article.title)
    return [ChatTurn(ChatRole.USER, question), ChatTurn(ChatRole.ASSISTANT, article.lead_sentence)]


def build_wiki_qa(article_sequence: Sequence[Article], val_titles: frozenset[str], count: int,
                  rng: random.Random) -> tuple[list[WikiConversation], ProbeTitles]:
    lead_list: list[Article] = [article for article in article_sequence if is_definition_lead(article)]
    seen_list: list[Article] = [article for article in lead_list if article.title not in val_titles]
    rng.shuffle(seen_list)
    conversation_list: list[WikiConversation] = [wiki_qa_conversation(article, rng) for article in seen_list[:count]]
    probes: ProbeTitles = ProbeTitles(
        sft_seen=tuple(article.title for article in seen_list[:min(count, PROBE_TITLE_COUNT)]),
        pretrain_only=tuple(article.title for article in seen_list[count:count + PROBE_TITLE_COUNT]),
        never_seen=tuple(article.title for article in lead_list if article.title in val_titles)[:PROBE_TITLE_COUNT],
    )
    return conversation_list, probes
