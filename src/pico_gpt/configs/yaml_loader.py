from collections.abc import Mapping
from pathlib import Path

import yaml

from pico_gpt.exceptions import ConfigurationError
from pico_gpt.utils.record_builder import RecordBuilder


class UniqueKeySafeLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[object, object]:
        seen_key_set: set[object] = set()
        for key_node, _ in node.value:
            key: object = self.construct_object(key_node, deep=deep)
            if key in seen_key_set:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)

            seen_key_set.add(key)

        return super().construct_mapping(node, deep=deep)


def read_yaml_sections(path: Path, expected_section_set: frozenset[str],
                       builder: RecordBuilder) -> dict[str, Mapping[object, object]]:
    try:
        loaded: object = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeySafeLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"Cannot read config file {path}: {error}") from error

    if not isinstance(loaded, dict):
        raise ConfigurationError(f"Config file {path} must be a mapping of sections, got {type(loaded).__name__}")

    builder.validate_keys(loaded, expected_section_set, "")
    section_dict: dict[str, Mapping[object, object]] = {}
    for name in expected_section_set:
        section: object = loaded[name]
        if not isinstance(section, dict):
            raise ConfigurationError(f"{path}: section '{name}' must be a mapping, got {section!r}")

        section_dict[name] = section

    return section_dict
