from __future__ import annotations

import re
from typing import List

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_content(text: str, max_chars: int = 280, max_chunks: int = 40) -> List[str]:
    stripped = (text or "").strip()
    if not stripped:
        return []
    sentences = SENTENCE_SPLIT_RE.split(stripped)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current_len + len(sentence) + (1 if current else 0) <= max_chars:
            current.append(sentence)
            current_len += len(sentence) + (1 if current else 0)
        else:
            chunk = " ".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current = [sentence]
            current_len = len(sentence)
            if len(chunks) >= max_chunks:
                break

    if current and len(chunks) < max_chunks:
        chunk = " ".join(current).strip()
        if chunk:
            chunks.append(chunk)

    return chunks[:max_chunks]
