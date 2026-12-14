from typing import TextIO

from pico_gpt.exceptions import ChatError
from pico_gpt.models.generation import GenerationResult
from pico_gpt.services.chat.chat_session import ChatSession, InputReader


class ChatRepl:
    def __init__(self, session: ChatSession, read_line: InputReader, output: TextIO) -> None:
        self.session: ChatSession = session
        self.read_line: InputReader = read_line
        self.output: TextIO = output

    def run(self) -> None:
        self.write_line("Chat with Pico GPT. Commands: /reset clears the history, /quit exits.")
        while True:
            try:
                user_text: str = self.read_line("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.write_line("")
                return

            if user_text in frozenset({"/quit", "/exit"}):
                return

            self.handle(user_text)

    def handle(self, user_text: str) -> None:
        if user_text == "/reset":
            self.session.reset()
            self.write_line("History cleared.")
            return

        if not user_text:
            return

        self.ask(user_text)

    def ask(self, user_text: str) -> None:
        self.output.write("pico> ")
        try:
            result: GenerationResult = self.session.reply(user_text, self.write_text)
        except ChatError as error:
            self.write_line(f"[{error}]")
            return

        self.write_line("" if result.stopped else " [stopped at the token limit]")

    def write_text(self, text: str) -> None:
        self.output.write(text)
        self.output.flush()

    def write_line(self, text: str) -> None:
        self.output.write(text + "\n")
        self.output.flush()
