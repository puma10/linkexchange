from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

from .scraper import ScrapeError, extract_keywords, USER_AGENT


BLOG_HINTS = [
    "blog",
    "article",
    "post",
    "insight",
    "guide",
    "resource",
    "case",
    "story",
    "learn",
    "news",
]
ARTICLE_HINTS = [
    "entry-title",
    "post-title",
    "post-link",
    "card-title",
    "read-more",
    "bookmark",
]


@dataclass
class PageSnippet:
    url: str
    title: str
    excerpt: str
    content: str
    word_count: int
    published_at: Optional[str] = None


@dataclass
class CrawlResult:
    pages: List[PageSnippet]
    aggregated_text: str
    keywords: List[str]


def crawl_recent_posts(base_url: str, max_pages: int = 5) -> CrawlResult:
    normalized = base_url if base_url.startswith("http") else f"https://{base_url}"
    try:
        response = requests.get(normalized, timeout=15, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ScrapeError(f"Unable to fetch {normalized}: {exc}") from exc

    soup = BeautifulSoup(response.text, "html.parser")
    candidates = _discover_article_links(soup, normalized)
    if len(candidates) < max_pages:
        fallback = _extract_candidates(soup, normalized)
        for candidate in fallback:
            if candidate not in candidates:
                candidates.append(candidate)

    pages: List[PageSnippet] = []
    chunks: List[str] = []

    for url in candidates[:max_pages]:
        snippet = _scrape_page(url)
        if not snippet:
            continue
        pages.append(snippet)
        chunks.extend([snippet.title, snippet.content[:4000]])

    aggregated = "\n".join(chunks)
    keywords = extract_keywords(aggregated, limit=24) if aggregated else []
    return CrawlResult(pages=pages, aggregated_text=aggregated, keywords=keywords)


def _discover_article_links(soup: BeautifulSoup, base_url: str) -> List[str]:
    parsed_base = urlparse(base_url)
    seen: set[str] = set()
    candidates: List[str] = []

    for article in soup.find_all("article"):
        anchor = (
            article.find("a", attrs={"rel": lambda value: value and "bookmark" in value}, href=True)
            or _find_anchor_with_class(article, ARTICLE_HINTS)
            or article.find("a", href=True)
        )
        if not anchor:
            continue
        absolute = urljoin(base_url, anchor["href"].strip())
        if not _is_likely_blog_url(absolute):
            continue
        parsed = urlparse(absolute)
        if parsed.netloc != parsed_base.netloc:
            continue
        normalized = absolute.rstrip("/")
        if normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(normalized)
    return candidates


def _find_anchor_with_class(node: Tag, keywords: List[str]) -> Tag | None:
    for anchor in node.find_all("a", href=True):
        classes = anchor.get("class")
        if not classes:
            continue
        class_values = classes if isinstance(classes, list) else [classes]
        joined = " ".join(class_values).lower()
        if any(keyword in joined for keyword in keywords):
            return anchor
    return None


def _extract_candidates(soup: BeautifulSoup, base_url: str) -> List[str]:
    parsed_base = urlparse(base_url)
    seen: set[str] = set()
    candidates: List[str] = []

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith("#"):
            continue
        text = (anchor.get_text() or "").lower()
        if not _looks_like_blog_link(href.lower(), text):
            continue
        absolute = urljoin(base_url, href)
        if not _is_likely_blog_url(absolute):
            continue
        parsed = urlparse(absolute)
        if parsed.netloc != parsed_base.netloc:
            continue
        normalized = absolute.rstrip("/")
        if normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(normalized)
    return candidates


def _looks_like_blog_link(href: str, anchor_text: str) -> bool:
    combined = f"{href} {anchor_text}"
    if any(hint in combined for hint in BLOG_HINTS):
        return True
    segments = href.strip("/").split("/")
    if len(segments) >= 3 and any(char.isdigit() for char in segments[-1]):
        return True
    if len(segments) >= 2 and len(segments[-1]) > 8 and "-" in segments[-1]:
        return True
    return False


def _scrape_page(url: str) -> PageSnippet | None:
    try:
        response = requests.get(url, timeout=15, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
    except requests.RequestException:
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = " ".join(chunk.strip() for chunk in soup.stripped_strings)
    if not text:
        return None
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    content = text[:12000]
    excerpt = content[:800]
    word_count = len(content.split())
    published_at = _extract_published_at(soup)
    return PageSnippet(
        url=url,
        title=title,
        excerpt=excerpt,
        content=content,
        word_count=word_count,
        published_at=published_at,
    )


def _extract_published_at(soup: BeautifulSoup) -> Optional[str]:
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        return time_tag["datetime"]
    meta_tag = soup.find("meta", attrs={"property": "article:published_time"})
    if meta_tag and meta_tag.get("content"):
        return meta_tag["content"]
    meta_tag = soup.find("meta", attrs={"name": "date"})
    if meta_tag and meta_tag.get("content"):
        return meta_tag["content"]
    return None


def _is_likely_blog_url(url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path.lower()
    keywords = ("blog", "article", "stories", "insights", "news")
    return any(keyword in path for keyword in keywords)
