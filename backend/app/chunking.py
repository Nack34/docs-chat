"""Split page text into overlapping chunks that end on sentence boundaries when possible."""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    page: int
    index: int
    text: str


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    sentences = [s for s in _SENTENCE_END.split(text) if s]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        # A single sentence longer than the chunk size is cut by characters.
        while len(sentence) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:size])
            sentence = sentence[size - overlap :]
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            # Start the next chunk with the tail of the previous one, so ideas cut at the border survive.
            tail = current[-overlap:]
            cut = tail.find(" ")
            current = (tail[cut + 1 :] if cut >= 0 else tail) + " " + sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[tuple[int, str]], size: int = 900, overlap: int = 150) -> list[Chunk]:
    result: list[Chunk] = []
    for page, text in pages:
        for piece in split_text(text, size, overlap):
            result.append(Chunk(page=page, index=len(result), text=piece))
    return result
