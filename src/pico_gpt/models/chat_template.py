from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pico_gpt.exceptions import ChatError
from pico_gpt.models.special_tokens import SpecialToken
from pico_gpt.models.tokenizer import PicoTokenizer

TURNS_PER_EXCHANGE: int = 2


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class ChatTurn:
    role: ChatRole
    text: str


@dataclass(frozen=True)
class RenderedChat:
    token_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]


def validate_turn_order(turn_sequence: Sequence[ChatTurn], must_end_with_user: bool) -> None:
    for index, turn in enumerate(turn_sequence):
        expected_role: ChatRole = ChatRole.USER if index % TURNS_PER_EXCHANGE == 0 else ChatRole.ASSISTANT
        if turn.role != expected_role:
            raise ChatError(f"Turn {index} must have role {expected_role.value}, got {turn.role.value}")

    if must_end_with_user and (not turn_sequence or turn_sequence[-1].role != ChatRole.USER):
        raise ChatError("A prompt must end with a user turn")


class ChatTemplate:
    def __init__(self, tokenizer: PicoTokenizer) -> None:
        self.tokenizer: PicoTokenizer = tokenizer
        self.bos_id: int = tokenizer.special_id(SpecialToken.BOS)
        self.user_start_id: int = tokenizer.special_id(SpecialToken.USER_START)
        self.user_end_id: int = tokenizer.special_id(SpecialToken.USER_END)
        self.assistant_start_id: int = tokenizer.special_id(SpecialToken.ASSISTANT_START)
        self.assistant_end_id: int = tokenizer.special_id(SpecialToken.ASSISTANT_END)

    @property
    def reply_stop_ids(self) -> frozenset[int]:
        return frozenset({self.assistant_end_id, self.bos_id})

    def render(self, turn_sequence: Sequence[ChatTurn]) -> RenderedChat:
        validate_turn_order(turn_sequence, must_end_with_user=False)
        token_id_list: list[int] = [self.bos_id]
        loss_mask_list: list[bool] = [False]
        for turn in turn_sequence:
            text_id_list: list[int] = self.tokenizer.encode(turn.text)
            if turn.role == ChatRole.USER:
                user_id_list: list[int] = [self.user_start_id, *text_id_list, self.user_end_id]
                token_id_list.extend(user_id_list)
                loss_mask_list.extend([False] * len(user_id_list))
                continue

            reply_id_list: list[int] = [*text_id_list, self.assistant_end_id]
            token_id_list.extend([self.assistant_start_id, *reply_id_list])
            loss_mask_list.extend([False, *([True] * len(reply_id_list))])

        return RenderedChat(token_ids=tuple(token_id_list), loss_mask=tuple(loss_mask_list))

    def fit_for_training(self, turn_sequence: Sequence[ChatTurn], max_tokens: int) -> RenderedChat | None:
        exchange_count: int = len(turn_sequence) // TURNS_PER_EXCHANGE
        for kept_exchanges in range(exchange_count, 0, -1):
            rendered: RenderedChat = self.render(turn_sequence[:kept_exchanges * TURNS_PER_EXCHANGE])
            if len(rendered.token_ids) <= max_tokens:
                return rendered

        return None

    def render_prompt(self, turn_sequence: Sequence[ChatTurn]) -> list[int]:
        validate_turn_order(turn_sequence, must_end_with_user=True)
        return [*self.render(turn_sequence).token_ids, self.assistant_start_id]

    def fit_prompt(self, turn_sequence: Sequence[ChatTurn], max_tokens: int) -> list[int]:
        for first_turn in range(0, len(turn_sequence), TURNS_PER_EXCHANGE):
            prompt_id_list: list[int] = self.render_prompt(turn_sequence[first_turn:])
            if len(prompt_id_list) <= max_tokens:
                return prompt_id_list

        raise ChatError(f"The message is too long: the prompt must fit in {max_tokens} tokens")
