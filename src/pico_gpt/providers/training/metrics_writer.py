import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from pico_gpt.models.training.records import RunSummary
from pico_gpt.providers.training.session_facts import json_safe, utc_timestamp
from pico_gpt.services.training.summary_service import summarize
from pico_gpt.utils.paths import TEMPORARY_SUFFIX

if TYPE_CHECKING:
    from pico_gpt.services.training.run_metrics import RunMetrics


def build_document(metrics: "RunMetrics") -> dict[str, object]:
    summary: RunSummary = summarize(metrics.session_list, metrics.step_list, metrics.eval_list)
    document_dict: dict[str, object] = {
        "schema_version": 1,
        "phase": metrics.setup.phase.value,
        "status": metrics.status.value,
        "updated_at": utc_timestamp(),
        "setup": asdict(metrics.setup),
        "summary": asdict(summary),
        "answer_stats": asdict(metrics.answer_stats) if metrics.answer_stats is not None else None,
        "sessions": [asdict(record) for record in metrics.session_list],
        "steps": [asdict(record) for record in metrics.step_list],
        "evals": [asdict(record) for record in metrics.eval_list],
        "samples": [asdict(record) for record in metrics.sample_list],
        "answers": [asdict(record) for record in metrics.answer_list],
    }
    return {key: json_safe(value) for key, value in document_dict.items()}


def write_metrics_document(metrics: "RunMetrics", path: Path) -> None:
    temporary_path: Path = path.with_suffix(path.suffix + TEMPORARY_SUFFIX)
    temporary_path.write_text(json.dumps(build_document(metrics), indent=1, ensure_ascii=False, allow_nan=False),
                              encoding="utf-8")
    temporary_path.replace(path)
