from pico_gpt.models.special_tokens import SpecialToken

MIN_VOCAB_SIZE: int = 256 + len(SpecialToken) + 1
MAX_UINT16_VOCAB_SIZE: int = 65536
