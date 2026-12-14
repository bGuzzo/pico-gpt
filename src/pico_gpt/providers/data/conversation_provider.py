import logging
from collections.abc import Iterator, Mapping, Sequence

import datasets
from nltk.tokenize import sent_tokenize

from pico_gpt.exceptions import ChatError
from pico_gpt.models.chat_template import ChatRole, ChatTurn, validate_turn_order
from pico_gpt.models.sft_dataset import Conversation
from pico_gpt.models.tokenizer import PicoTokenizer

LOGGER: logging.Logger = logging.getLogger(__name__)

ROLE_BY_NAME_DICT: dict[str, ChatRole] = {"user": ChatRole.USER, "assistant": ChatRole.ASSISTANT}


def parse_everyday_messages(message_list: Sequence[Mapping[str, str]]) -> Conversation | None:
    turn_list: Conversation = []
    for message in message_list:
        try:
            role_name: str = message["role"]
            content: str = message["content"]
        except KeyError:
            return None

        if role_name == "system":
            continue

        if role_name not in ROLE_BY_NAME_DICT:
            return None

        turn_list.append(ChatTurn(ROLE_BY_NAME_DICT[role_name], content))

    try:
        validate_turn_order(turn_list, must_end_with_user=False)
    except ChatError:
        return None

    return turn_list


def build_everyday(rows: datasets.Dataset) -> list[Conversation]:
    conversation_list: list[Conversation] = []
    skipped_count: int = 0
    for message_list in rows["messages"]:
        conversation: Conversation | None = parse_everyday_messages(message_list)
        if conversation is None:
            skipped_count += 1
            continue

        conversation_list.append(conversation)

    LOGGER.info("Parsed %d everyday conversations, skipped %d with an unknown role or turn order",
                len(conversation_list), skipped_count)
    return conversation_list


class ShortDollyProvider:
    def __init__(self, max_reply_tokens: int, max_reply_sentences: int, tokenizer: PicoTokenizer) -> None:
        self.max_reply_tokens: int = max_reply_tokens
        self.max_reply_sentences: int = max_reply_sentences
        self.tokenizer: PicoTokenizer = tokenizer

    def iter_conversations(self, rows: datasets.Dataset) -> Iterator[Conversation]:
        for row in rows:
            instruction: str = row["instruction"].strip()
            response: str = row["response"].strip()
            if row["context"] or row["category"] not in frozenset({"open_qa", "general_qa", "classification", "brainstorming"}):
                continue

            if not instruction or not self.is_short_reply(response):
                continue

            yield [ChatTurn(ChatRole.USER, instruction), ChatTurn(ChatRole.ASSISTANT, response)]

    def is_short_reply(self, response: str) -> bool:
        if not response or len(sent_tokenize(response)) > self.max_reply_sentences:
            return False

        return len(self.tokenizer.encode(response)) <= self.max_reply_tokens
