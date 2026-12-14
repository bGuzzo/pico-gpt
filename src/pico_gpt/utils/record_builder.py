import dataclasses
import math
import types
import typing
from collections.abc import Mapping

from pico_gpt.exceptions import ConfigurationError, PicoGptError

NONE_TYPE: type[None] = type(None)
KEY_SEPARATOR: str = "."


def section_name(key_prefix: str) -> str:
    return key_prefix.rstrip(KEY_SEPARATOR) or "top level"


class RecordBuilder:
    def __init__(self, source_label: str, error_type: type[PicoGptError]) -> None:
        self.source_label: str = source_label
        self.error_type: type[PicoGptError] = error_type

    def build[RecordType](self, record_class: type[RecordType], value_dict: Mapping[object, object], key_prefix: str,
                          fixed_value_dict: Mapping[str, object] = types.MappingProxyType({})) -> RecordType:
        hint_dict: dict[str, object] = typing.get_type_hints(record_class)
        field_type_dict: dict[str, object] = {field.name: hint_dict[field.name]
                                              for field in dataclasses.fields(record_class)}
        self.validate_keys(value_dict, frozenset(field_type_dict) - frozenset(fixed_value_dict), key_prefix)
        argument_dict: dict[str, object] = dict(fixed_value_dict)
        for name, field_type in field_type_dict.items():
            if name not in fixed_value_dict:
                argument_dict[name] = self.convert(field_type, value_dict[name], key_prefix + name)

        try:
            return record_class(**argument_dict)
        except ConfigurationError as error:
            raise self.error_type(f"{self.source_label}: {section_name(key_prefix)}: {error}") from error

    def validate_keys(self, value_dict: Mapping[object, object], expected_key_set: frozenset[str],
                      key_prefix: str) -> None:
        unknown_key_list: list[str] = sorted(str(key) for key in value_dict if key not in expected_key_set)
        missing_key_list: list[str] = sorted(expected_key_set - frozenset(value_dict))
        if unknown_key_list or missing_key_list:
            raise self.error_type(f"{self.source_label}: section '{section_name(key_prefix)}' has unknown keys "
                                  f"{unknown_key_list} and missing keys {missing_key_list}")

    def convert(self, field_type: object, value: object, key: str) -> object:
        if field_type is int:
            return self.convert_int(value, key)

        if field_type is float:
            return self.convert_float(value, key)

        if field_type is str:
            return self.convert_str(value, key)

        if isinstance(field_type, type) and dataclasses.is_dataclass(field_type):
            return self.build(field_type, self.require_mapping(value, key), key + KEY_SEPARATOR)

        return self.convert_generic(field_type, value, key)

    def convert_generic(self, field_type: object, value: object, key: str) -> object:
        argument_tuple: tuple[object, ...] = typing.get_args(field_type)
        if isinstance(field_type, types.UnionType) and NONE_TYPE in argument_tuple and len(argument_tuple) == 2:
            inner_type: object = argument_tuple[0] if argument_tuple[1] is NONE_TYPE else argument_tuple[1]
            return None if value is None else self.convert(inner_type, value, key)

        if typing.get_origin(field_type) is tuple and len(argument_tuple) == 2 and argument_tuple[1] is Ellipsis:
            if not isinstance(value, list):
                raise self.error_type(f"{self.source_label}: '{key}' must be a list, got {value!r}")

            return tuple(self.convert(argument_tuple[0], item, key) for item in value)

        raise TypeError(f"Field '{key}' has type {field_type}, which RecordBuilder does not support")

    def convert_int(self, value: object, key: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise self.error_type(f"{self.source_label}: '{key}' must be an integer, got {value!r}")

        return value

    def convert_float(self, value: object, key: str) -> float:
        if isinstance(value, str):
            raise self.error_type(f"{self.source_label}: '{key}' must be a number, got the text {value!r}; "
                                  f"YAML reads 1e-3 as text, so write 0.001 or 1.0e-3")

        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self.error_type(f"{self.source_label}: '{key}' must be a number, got {value!r}")

        if not math.isfinite(value):
            raise self.error_type(f"{self.source_label}: '{key}' must be a finite number, got {value!r}")

        return float(value)

    def convert_str(self, value: object, key: str) -> str:
        if not isinstance(value, str):
            raise self.error_type(f"{self.source_label}: '{key}' must be a string, got {value!r}")

        return value

    def require_mapping(self, value: object, key: str) -> Mapping[object, object]:
        if not isinstance(value, Mapping):
            raise self.error_type(f"{self.source_label}: '{key}' must be a mapping, got {value!r}")

        return value
