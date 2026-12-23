import re
from collections.abc import Callable

from app.models import ChunkingStrategy

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_fixed(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into fixed-size character windows that overlap."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be non-negative and smaller than size.")

    step = size - overlap
    chunks = (
        text[start : start + size].strip()
        for start in range(0, max(len(text) - overlap, 1), step)
    )
    return [chunk for chunk in chunks if chunk]


def chunk_sentences(text: str, max_size: int = CHUNK_SIZE) -> list[str]:
    """Group whole sentences into chunks of at most max_size characters.

    A single sentence longer than max_size is split into fixed windows.
    """
    chunks: list[str] = []
    current = ""

    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > max_size:
            chunks.append(current)
            current = ""
        if len(sentence) > max_size:
            chunks.extend(chunk_fixed(sentence, max_size, overlap=0))
        else:
            current = f"{current} {sentence}".strip()

    if current:
        chunks.append(current)
    return chunks


_STRATEGIES: dict[ChunkingStrategy, Callable[[str], list[str]]] = {
    ChunkingStrategy.FIXED: chunk_fixed,
    ChunkingStrategy.SENTENCE: chunk_sentences,
}


def chunk_text(text: str, strategy: ChunkingStrategy) -> list[str]:
    """Chunk text using the selected strategy."""
    return _STRATEGIES[strategy](text)