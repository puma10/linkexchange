from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

import requests
from bs4 import BeautifulSoup
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
STOPWORDS = {
    "with",
    "from",
    "this",
    "that",
    "have",
    "will",
    "your",
    "about",
    "their",
    "there",
    "which",
    "into",
    "after",
    "before",
    "while",
    "where",
    "when",
    "what",
    "like",
    "just",
    "over",
    "under",
    "been",
    "were",
    "also",
    "them",
    "they",
    "such",
    "only",
    "more",
    "than",
    "some",
    "much",
    "many",
}


class ScrapeError(RuntimeError):
    pass


def scrape_site(url: str) -> Dict[str, str | List[str]]:
    normalized = url if url.startswith("http") else f"https://{url}"
    try:
        response = requests.get(normalized, timeout=15, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ScrapeError(f"Unable to fetch {normalized}: {exc}") from exc

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = " ".join(chunk.strip() for chunk in soup.stripped_strings)
    text = re.sub(r"\s+", " ", text)
    text_sample = text[:4000]

    title = soup.title.string.strip() if soup.title and soup.title.string else normalized
    meta_desc = ""
    description_tag = soup.find("meta", attrs={"name": "description"})
    if description_tag and description_tag.get("content"):
        meta_desc = description_tag["content"].strip()

    keywords = extract_keywords(text_sample)

    try:
        language = detect(text_sample) if text_sample else "unknown"
    except LangDetectException:
        language = "unknown"

    return {
        "url": normalized,
        "title": title,
        "description": meta_desc or text_sample[:240],
        "language": language,
        "keywords": keywords,
        "raw_text": text_sample,
    }


def extract_keywords(text: str, limit: int = 12) -> List[str]:
    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    filtered = [token for token in tokens if token not in STOPWORDS]
    common = Counter(filtered).most_common(limit)
    return [word for word, _ in common]
