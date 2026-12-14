from collections.abc import Callable

from pico_gpt.exceptions import ChatError
from pico_gpt.models.chat_template import ChatRole, ChatTemplate, ChatTurn
from pico_gpt.models.generation import GenerationResult, TokenCallback, TokenSampler
from pico_gpt.models.tokenizer import PicoTokenizer

TextCallback = Callable[[str], None]
InputReader = Callable[[str], str]


class StreamingDecoder:
    def __init__(self, tokenizer: PicoTokenizer, on_text: TextCallback) -> None:
        self.tokenizer: PicoTokenizer = tokenizer
        self.on_text: TextCallback = on_text
        self.token_id_list: list[int] = []
        self.emitted_text: str = ""

    def push(self, token_id: int) -> None:
        self.token_id_list.append(token_id)
        decoded_text: str = self.tokenizer.decode(self.token_id_list).lstrip()
        if decoded_text.endswith("\ufffd") or not decoded_text.startswith(self.emitted_text):
            return

        self.on_text(decoded_text[len(self.emitted_text):])
        self.emitted_text = decoded_text

    def flush(self) -> None:
        decoded_text: str = self.tokenizer.decode(self.token_id_list).lstrip()
        if decoded_text.startswith(self.emitted_text) and len(decoded_text) > len(self.emitted_text):
            self.on_text(decoded_text[len(self.emitted_text):])

        self.emitted_text = decoded_text


class ChatSession:
    def __init__(self, template: ChatTemplate, sampler: TokenSampler) -> None:
        self.template: ChatTemplate = template
        self.sampler: TokenSampler = sampler
        self.max_prompt_tokens: int = sampler.context_length

        self.history_list: list[ChatTurn] = []

    def reset(self) -> None:
        self.history_list = []

    def reply(self, user_text: str, on_text: TextCallback | None = None) -> GenerationResult:
        if not user_text.strip():
            raise ChatError("The message is empty")

        turn_list: list[ChatTurn] = [*self.history_list, ChatTurn(ChatRole.USER, user_text.strip())]
        prompt_id_list: list[int] = self.template.fit_prompt(turn_list, self.max_prompt_tokens)
        decoder: StreamingDecoder | None = None
        on_token: TokenCallback | None = None
        if on_text is not None:
            decoder = StreamingDecoder(self.template.tokenizer, on_text)
            on_token = decoder.push

        result: GenerationResult = self.sampler.generate(prompt_id_list, on_token)
        if decoder is not None:
            decoder.flush()

        reply_text: str = self.template.tokenizer.decode(result.token_ids).strip()
        self.history_list = [*turn_list, ChatTurn(ChatRole.ASSISTANT, reply_text)]
        return result
