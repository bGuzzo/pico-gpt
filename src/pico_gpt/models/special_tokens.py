from enum import StrEnum


class SpecialToken(StrEnum):
    BOS = "<|bos|>"
    USER_START = "<|user_start|>"
    USER_END = "<|user_end|>"
    ASSISTANT_START = "<|assistant_start|>"
    ASSISTANT_END = "<|assistant_end|>"
