from dataclasses import dataclass
from pathlib import Path

TOKENIZER_FILE_NAME: str = "tokenizer.json"
TEMPORARY_SUFFIX: str = ".tmp"


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def articles(self) -> Path:
        return self.root / "articles.jsonl"

    @property
    def tokenizer(self) -> Path:
        return self.root / TOKENIZER_FILE_NAME

    @property
    def train_tokens(self) -> Path:
        return self.root / "train.bin"

    @property
    def val_tokens(self) -> Path:
        return self.root / "val.bin"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"


@dataclass(frozen=True)
class CheckpointPaths:
    root: Path

    @property
    def weights(self) -> Path:
        return self.root / "model.safetensors"

    @property
    def model_config(self) -> Path:
        return self.root / "config.json"

    @property
    def tokenizer(self) -> Path:
        return self.root / TOKENIZER_FILE_NAME

    @property
    def resume_state(self) -> Path:
        return self.root / "resume.pt"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.json"

    @property
    def loss_plot(self) -> Path:
        return self.root / "loss.png"
