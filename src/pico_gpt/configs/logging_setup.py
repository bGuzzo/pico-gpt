import logging
import sys


def configure_logging(level_name: str) -> None:
    level: int = logging.getLevelNamesMapping()[level_name]
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s", stream=sys.stderr, force=True)

    for library_name in ["PIL", "datasets", "fsspec", "httpx", "huggingface_hub", "matplotlib",
                                        "urllib3"]:
        logging.getLogger(library_name).setLevel(max(level, logging.WARNING))
