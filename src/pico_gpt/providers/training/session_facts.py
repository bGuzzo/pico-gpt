import math
import os
import platform
import time
from collections.abc import Mapping
from datetime import datetime, timezone

import torch

from pico_gpt.exceptions import CheckpointError
from pico_gpt.models.training.records import SessionRecord


def utc_timestamp() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def current_session(start_step: int) -> SessionRecord:
    return SessionRecord(
        start_step=start_step, started_at=utc_timestamp(), started_unix_time=time.time(), host=platform.node(),
        machine=platform.machine(), python_version=platform.python_version(), torch_version=str(torch.__version__),
        torch_threads=torch.get_num_threads(), cpu_count=os.cpu_count(),
        speed_environment_dict={name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "THP_MEM_ALLOC_ENABLE")},
    )


def json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, Mapping):
        return {key: json_safe(item) for key, item in value.items()}

    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]

    return value


def restore_records[RecordType](state_dict: Mapping[str, object], key: str,
                                record_class: type[RecordType]) -> list[RecordType]:
    try:
        value_list: object = state_dict[key]
    except KeyError as error:
        raise CheckpointError(f"Resume state metrics have no '{key}' history") from error

    if not isinstance(value_list, list):
        raise CheckpointError(f"Resume state metrics '{key}' must be a list, got {type(value_list).__name__}")

    try:
        return [record_class(**value_dict) for value_dict in value_list]
    except TypeError as error:
        raise CheckpointError(f"Resume state metrics '{key}' do not match {record_class.__name__}") from error
