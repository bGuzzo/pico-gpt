from dataclasses import dataclass
from enum import StrEnum

from pico_gpt.models.chat_template import ChatTurn, RenderedChat

PROBE_TITLE_COUNT: int = 3
Conversation = list[ChatTurn]


class SftSource(StrEnum):
    WIKI_QA = "wiki_qa"
    EVERYDAY = "everyday"
    DOLLY_SHORT = "dolly_short"


@dataclass(frozen=True)
class ProbeTitles:
    sft_seen: tuple[str, ...]
    pretrain_only: tuple[str, ...]
    never_seen: tuple[str, ...]

    @property
    def title_by_group_dict(self) -> dict[str, tuple[str, ...]]:
        return {"sft_seen": self.sft_seen, "pretrain_only": self.pretrain_only,
                "never_seen": self.never_seen}


@dataclass(frozen=True)
class SftDataset:
    examples: tuple[RenderedChat, ...]
    count_by_source_dict: dict[SftSource, int]
    probes: ProbeTitles

    @property
    def token_count(self) -> int:
        return sum(len(example.token_ids) for example in self.examples)
