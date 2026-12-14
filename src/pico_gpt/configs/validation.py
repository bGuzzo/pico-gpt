from collections.abc import Mapping

from pico_gpt.exceptions import ConfigurationError


def require_positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than 0, got {value}")


def require_non_negative(name: str, value: int | float) -> None:
    if value < 0:
        raise ConfigurationError(f"{name} must be 0 or greater, got {value}")


def validate_values(positive_value_dict: Mapping[str, int | float],
                    non_negative_value_dict: Mapping[str, int | float]) -> None:
    for name, value in positive_value_dict.items():
        require_positive(name, value)

    for name, value in non_negative_value_dict.items():
        require_non_negative(name, value)
