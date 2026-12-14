import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from pico_gpt.exceptions import DataError
from pico_gpt.models.training.phase import TrainingPhase
from pico_gpt.utils.paths import TEMPORARY_SUFFIX

LOGGER: logging.Logger = logging.getLogger(__name__)

STEP_COLUMN: str = "step"
LOSS_COLUMN: str = "loss"
VAL_LOSS_COLUMN: str = "val_loss"
SMOOTH_LOSS_LINE_WIDTH: float = 2.0
PHASE_KEY: str = "phase"
SETUP_KEY: str = "setup"
PLAN_KEY: str = "plan"
STEPS_PER_EPOCH_KEY: str = "steps_per_epoch"


def read_metrics_document(metrics_path: Path) -> Mapping[str, object]:
    try:
        loaded: object = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DataError(f"Metrics file {metrics_path} is not valid JSON") from error

    if not isinstance(loaded, dict):
        raise DataError(f"Metrics file {metrics_path} must be a JSON object, got {type(loaded).__name__}")

    return loaded


def read_phase(document: Mapping[str, object], metrics_path: Path) -> TrainingPhase:
    try:
        return TrainingPhase(document[PHASE_KEY])
    except (KeyError, ValueError) as error:
        raise DataError(f"Metrics file {metrics_path} has no known '{PHASE_KEY}'") from error


def read_record_frame(document: Mapping[str, object], key: str, column_tuple: tuple[str, ...],
                      metrics_path: Path) -> pd.DataFrame:
    try:
        record_list: object = document[key]
    except KeyError as error:
        raise DataError(f"Metrics file {metrics_path} has no '{key}' list") from error

    if not isinstance(record_list, list):
        raise DataError(f"Metrics file {metrics_path}: '{key}' must be a list, got {type(record_list).__name__}")

    try:
        frame: pd.DataFrame = pd.DataFrame.from_records(record_list, columns=list(column_tuple))
    except (TypeError, ValueError) as error:
        raise DataError(f"Metrics file {metrics_path}: '{key}' must hold records with {column_tuple}") from error

    if frame.empty:
        return frame

    numeric_frame: pd.DataFrame = frame.apply(pd.to_numeric, errors="coerce")
    return numeric_frame[np.isfinite(numeric_frame).all(axis=1)]


def read_steps_per_epoch(document: Mapping[str, object], metrics_path: Path) -> float:
    missing_message: str = f"Metrics file {metrics_path} has no '{SETUP_KEY}.{PLAN_KEY}.{STEPS_PER_EPOCH_KEY}'"
    value: object = document
    for key in (SETUP_KEY, PLAN_KEY, STEPS_PER_EPOCH_KEY):
        if not isinstance(value, Mapping):
            raise DataError(missing_message)

        try:
            value = value[key]
        except KeyError as error:
            raise DataError(missing_message) from error

    if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value) or value <= 0:
        raise DataError(f"Metrics file {metrics_path}: '{STEPS_PER_EPOCH_KEY}' must be a positive number, "
                        f"got {value!r}")

    return float(value)


def draw_train_loss(axes: Axes, step_frame: pd.DataFrame, smoothing_steps: int,
                    color_list: Sequence[tuple[float, float, float]]) -> None:
    smoothed_frame: pd.DataFrame = step_frame.assign(
        **{LOSS_COLUMN: step_frame[LOSS_COLUMN].rolling(smoothing_steps, min_periods=1, center=True).mean()})
    sns.lineplot(data=step_frame, x=STEP_COLUMN, y=LOSS_COLUMN, ax=axes, estimator=None, color=color_list[0],
                 alpha=0.3, linewidth=0.6, label="train, each step")
    sns.lineplot(data=smoothed_frame, x=STEP_COLUMN, y=LOSS_COLUMN, ax=axes, estimator=None, color=color_list[0],
                 linewidth=SMOOTH_LOSS_LINE_WIDTH, label="train, moving average of {} steps".format(smoothing_steps))


def draw_validation_loss(axes: Axes, eval_frame: pd.DataFrame, color: tuple[float, float, float]) -> None:
    if eval_frame.empty:
        return

    sns.lineplot(data=eval_frame, x=STEP_COLUMN, y=VAL_LOSS_COLUMN, ax=axes, estimator=None, color=color,
                 marker="o", linewidth=SMOOTH_LOSS_LINE_WIDTH, label="validation, 1% held-out articles")


def add_epoch_axis(axes: Axes, steps_per_epoch: float) -> None:
    def step_to_epoch(step: np.ndarray) -> np.ndarray:
        return step / steps_per_epoch

    def epoch_to_step(epoch: np.ndarray) -> np.ndarray:
        return epoch * steps_per_epoch

    axes.secondary_xaxis("top", functions=(step_to_epoch, epoch_to_step)).set_xlabel("epoch")


def draw_epoch_ends(axes: Axes, steps_per_epoch: float, last_step: float) -> None:
    epoch_end_count: int = int(np.ceil(last_step / steps_per_epoch)) - 1
    for epoch_index in range(1, epoch_end_count + 1):
        axes.axvline(epoch_index * steps_per_epoch, linestyle="--", linewidth=1.0,
                     color="grey", label="end of an epoch" if epoch_index == 1 else None)


def save_figure(figure: Figure, plot_path: Path) -> None:
    temporary_path: Path = plot_path.with_suffix(plot_path.suffix + TEMPORARY_SUFFIX)
    figure.savefig(temporary_path, format="png", dpi=150)
    temporary_path.replace(plot_path)


def save_loss_plot(metrics_path: Path, plot_path: Path) -> None:
    document: Mapping[str, object] = read_metrics_document(metrics_path)
    phase: TrainingPhase = read_phase(document, metrics_path)
    step_frame: pd.DataFrame = read_record_frame(document, "steps", (STEP_COLUMN, LOSS_COLUMN), metrics_path)
    if step_frame.empty:
        LOGGER.warning("Metrics file %s has no finite %s step loss yet, so no plot is drawn", metrics_path, phase)
        return

    steps_per_epoch: float = read_steps_per_epoch(document, metrics_path)
    color_list: list[tuple[float, float, float]] = sns.color_palette("deep")
    with sns.axes_style("whitegrid"):
        figure: Figure = Figure(figsize=(10.0, 5.5), layout="constrained")
        axes: Axes = figure.subplots()

    draw_train_loss(axes, step_frame, {TrainingPhase.PRETRAIN: 100, TrainingPhase.SFT: 25}[phase], color_list)
    if phase is TrainingPhase.PRETRAIN:
        eval_frame: pd.DataFrame = read_record_frame(document, "evals", (STEP_COLUMN, VAL_LOSS_COLUMN),
                                                     metrics_path)
        draw_validation_loss(axes, eval_frame, color_list[2])
        add_epoch_axis(axes, steps_per_epoch)
    else:
        draw_epoch_ends(axes, steps_per_epoch, float(step_frame[STEP_COLUMN].max()))

    axes.set(title={
    TrainingPhase.PRETRAIN: "Pretraining loss: Simple English Wikipedia sentences",
    TrainingPhase.SFT: "Fine-tuning (SFT) loss: assistant reply tokens only",
}[phase], xlabel="optimizer step", ylabel="cross-entropy loss (nats per token)")
    axes.legend()
    save_figure(figure, plot_path)
    LOGGER.info("Saved the %s loss plot of %d steps to %s", phase, len(step_frame), plot_path)
