from enum import StrEnum


class TrainingPhase(StrEnum):
    PRETRAIN = "pretrain"
    SFT = "sft"


class RunStatus(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
