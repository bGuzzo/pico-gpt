import logging

import nltk
from nltk.tokenize import sent_tokenize

from pico_gpt.exceptions import DataError

LOGGER: logging.Logger = logging.getLogger(__name__)

PUNKT_PACKAGE_NAME: str = "punkt_tab"
SPACE: str = " "
SENTENCE_END_CHARACTERS: str = ".!?"


def ensure_punkt_model() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
        return
    except LookupError:
        LOGGER.info("NLTK resource %s is missing; downloading it", PUNKT_PACKAGE_NAME)

    if not nltk.download(PUNKT_PACKAGE_NAME, quiet=True):
        raise DataError(f"Could not download the NLTK resource {PUNKT_PACKAGE_NAME}")


def normalize_line(line: str) -> str:
    return SPACE.join(line.replace("\xa0", SPACE).split())


def is_back_matter_heading(paragraph: str) -> bool:
    return paragraph.lower().rstrip(":") in frozenset({
    "references", "related pages", "other websites", "see also", "external links", "notes",
    "further reading", "sources", "bibliography", "gallery", "footnotes",
})


def is_prose_paragraph(paragraph: str) -> bool:
    return len(paragraph) >= 40 and paragraph[-1] in SENTENCE_END_CHARACTERS


def prose_paragraphs(article_text: str) -> list[str]:
    paragraph_list: list[str] = []
    for raw_line in article_text.split("\n"):
        paragraph: str = normalize_line(raw_line)
        if not paragraph:
            continue

        if is_back_matter_heading(paragraph):
            break

        if is_prose_paragraph(paragraph):
            paragraph_list.append(paragraph)

    return paragraph_list


def is_clean_sentence(sentence: str) -> bool:
    if not 20 <= len(sentence) <= 300:
        return False

    return sentence[0].isupper() and sentence[-1] in SENTENCE_END_CHARACTERS


def split_sentences(paragraph: str) -> list[str]:
    return [sentence for sentence in sent_tokenize(paragraph) if is_clean_sentence(sentence)]


def extract_sentences(article_text: str) -> list[str]:
    sentence_list: list[str] = []
    for paragraph in prose_paragraphs(article_text):
        sentence_list.extend(split_sentences(paragraph))

    return sentence_list
