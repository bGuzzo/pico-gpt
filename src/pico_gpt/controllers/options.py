from collections.abc import Callable
from pathlib import Path

import click

DIRECTORY: click.Path = click.Path(path_type=Path, file_okay=False)
EXISTING_DIRECTORY: click.Path = click.Path(path_type=Path, file_okay=False, exists=True)
EXISTING_FILE: click.Path = click.Path(path_type=Path, dir_okay=False, exists=True)
type CommandFunction = Callable[..., None]
MODEL_CONFIG_OPTION: Callable[[CommandFunction], CommandFunction] = click.option(
    "--config", "config_path", type=EXISTING_FILE, default=Path("config/model_config.yaml"), show_default=True,
    help="Tokenizer, model, and training settings.")
