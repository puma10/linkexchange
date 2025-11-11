from __future__ import annotations

import re
from math import log
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .embedder import EmbeddingService
from .models import MatchResult, SiteProfile
from .post_store import load_post_by_path
from .text_utils import chunk_content


class MatchEngine:
    def __init__(self, embedder: EmbeddingService | None = None) -> None:
        self.embedder = embedder or EmbeddingService()
        self._post_cache: Dict[str, List[Dict[str, Any]]] = {}

    def find_matches(
        self,
        subject: SiteProfile,
        candidates: Iterable[SiteProfile],
        limit: int = 5,
    ) -> List[MatchResult]:
        pool = [site for site in candidates if site.id != subject.id]
        if not pool:
            return []

        corpus = [subject.content_profile] + [site.content_profile for site in pool]
        embeddings = self.embedder.encode(corpus, corpus=corpus)
        subject_vec = embeddings[0]
        candidate_vectors = embeddings[1:]

        scored: List[MatchResult] = []
        for site, vector in zip(pool, candidate_vectors):
            semantic = max(self.embedder.cosine_similarity(subject_vec, vector), 0.0)
            article_score, article_pair, snippet_pair = self._article_similarity(subject, site)
            authority_score = self._authority_score(subject, site)
            traffic_score = self._traffic_score(subject, site)
            format_score = self._format_score(subject, site)
            language_score = 1.0 if subject.language == site.language else 0.6

            composite = (
                0.35 * semantic
                + 0.2 * article_score
                + 0.15 * authority_score
                + 0.15 * traffic_score
                + 0.1 * format_score
                + 0.05 * language_score
            )

            reasons = self._build_reasons(
                semantic,
                article_score,
                article_pair,
                snippet_pair,
                authority_score,
                traffic_score,
                format_score,
                language_score,
                subject,
                site,
            )
            scored.append(MatchResult(candidate=site, score=round(composite, 3), reasons=reasons))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]

    @staticmethod
    def _authority_score(a: SiteProfile, b: SiteProfile) -> float:
        max_authority = max(a.authority, b.authority, 1)
        delta = abs(a.authority - b.authority)
        return max(0.0, 1.0 - delta / max_authority)

    @staticmethod
    def _traffic_score(a: SiteProfile, b: SiteProfile) -> float:
        a_traffic = max(a.monthly_visits, 1)
        b_traffic = max(b.monthly_visits, 1)
        ratio = a_traffic / b_traffic if a_traffic >= b_traffic else b_traffic / a_traffic
        normalized = 1.0 / (1.0 + log(ratio))
        return max(0.0, min(1.0, normalized))

    @staticmethod
    def _format_score(a: SiteProfile, b: SiteProfile) -> float:
        a_formats = set(a.link_formats)
        b_formats = set(b.link_formats)
        if not a_formats or not b_formats:
            return 0.5
        intersection = len(a_formats & b_formats)
        union = len(a_formats | b_formats)
        return intersection / union if union else 0.5

    def _build_reasons(
        self,
        semantic: float,
        article_score: float,
        article_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]],
        snippet_pair: Optional[Tuple[str, str]],
        authority_score: float,
        traffic_score: float,
        format_score: float,
        language_score: float,
        subject: SiteProfile,
        candidate: SiteProfile,
    ) -> List[Tuple[str, str]]:
        reasons: List[Tuple[str, str]] = [("Semantic overlap", f"{semantic:.2f}")]
        if article_score > 0.4 and article_pair:
            subj_post, cand_post = article_pair
            subj_url = subj_post.get("url", "")
            cand_url = cand_post.get("url", "")
            article_value = f"{subj_url}\n{cand_url}"
            reasons.append(("Article match", article_value))
            anchor_forward, anchor_reverse = self._suggest_anchor_texts(subj_post, cand_post)
            subj_snip, cand_snip = snippet_pair if snippet_pair else ("", "")
            from_value = f"URL: {subj_url}\nText: {subj_snip}"
            to_value = f"URL: {cand_url}\nText: {cand_snip}"
            reasons.append((f"Link from ({subject.domain})", from_value.strip()))
            reasons.append((f"Link to ({candidate.domain})", to_value.strip()))
            if anchor_forward:
                reasons.append(
                    (f"Anchor ({subject.domain}→{candidate.domain})", anchor_forward)
                )
        if authority_score > 0.7:
            reasons.append(
                ("Authority", f"Similar authority ({subject.authority:.0f} vs {candidate.authority:.0f})")
            )
        if traffic_score > 0.6:
            reasons.append(
                (
                    "Traffic",
                    f"Comparable traffic ({subject.monthly_visits:,} vs {candidate.monthly_visits:,} visits)",
                )
            )
        if format_score >= 0.5 and subject.link_formats and candidate.link_formats:
            shared_formats = ", ".join(
                sorted(set(subject.link_formats) & set(candidate.link_formats))
            )
            reasons.append(("Link formats", shared_formats))
        if language_score >= 0.9:
            reasons.append(("Language", f"Match ({subject.language})"))
        elif language_score < 0.9:
            reasons.append(("Language", "Cross-language opportunity"))
        return reasons

    def _article_similarity(
        self, subject: SiteProfile, candidate: SiteProfile
    ) -> Tuple[
        float,
        Optional[Tuple[Dict[str, Any], Dict[str, Any]]],
        Optional[Tuple[str, str]],
    ]:
        subject_posts = self._load_post_vectors(subject)
        candidate_posts = self._load_post_vectors(candidate)
        if not subject_posts or not candidate_posts:
            return 0.0, None, None
        best_score = 0.0
        best_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        best_snippet: Optional[Tuple[str, str]] = None
        for subj in subject_posts:
            for cand in candidate_posts:
                sim = max(
                    self.embedder.cosine_similarity(subj["embedding"], cand["embedding"]),
                    0.0,
                )
                if sim > best_score:
                    best_score = sim
                    best_pair = (subj, cand)
                    best_snippet = self._best_chunk_pair(subj, cand)
        return best_score, best_pair, best_snippet

    def _load_post_vectors(self, site: SiteProfile) -> List[Dict[str, Any]]:
        if site.id in self._post_cache:
            return self._post_cache[site.id]
        vectors: List[Dict[str, Any]] = []
        for entry in site.recent_posts or []:
            payload = None
            embedding = entry.get("embedding")
            chunks = entry.get("chunks")
            excerpt = entry.get("excerpt", "")
            content_path = entry.get("content_path")
            if (embedding is None or not chunks) and content_path:
                payload = load_post_by_path(content_path)
            if payload:
                if embedding is None:
                    embedding = payload.get("embedding")
                if not chunks:
                    chunks = payload.get("chunks")
                if not excerpt:
                    excerpt = payload.get("excerpt", "")
            if not embedding:
                continue
            if (not chunks or not isinstance(chunks, list)) and payload and payload.get("content"):
                chunk_texts = chunk_content(payload["content"], max_chars=320)
                chunk_embeddings = self.embedder.encode(chunk_texts) if chunk_texts else []
                chunks = [
                    {
                        "index": idx,
                        "text": chunk_text,
                        "embedding": chunk_embeddings[idx] if idx < len(chunk_embeddings) else [],
                    }
                    for idx, chunk_text in enumerate(chunk_texts)
                ]
            vectors.append(
                {
                    "title": entry.get("title", ""),
                    "url": entry.get("url", ""),
                    "embedding": embedding,
                    "excerpt": excerpt,
                    "chunks": chunks or [],
                }
            )
        self._post_cache[site.id] = vectors
        return vectors

    def _best_chunk_pair(
        self, subj_post: Dict[str, Any], cand_post: Dict[str, Any]
    ) -> Optional[Tuple[str, str]]:
        subj_chunks = subj_post.get("chunks") or []
        cand_chunks = cand_post.get("chunks") or []
        if not subj_chunks or not cand_chunks:
            return None
        best = 0.0
        best_pair: Optional[Tuple[str, str]] = None
        for subj in subj_chunks:
            vec_a = subj.get("embedding")
            if not vec_a:
                continue
            for cand in cand_chunks:
                vec_b = cand.get("embedding")
                if not vec_b:
                    continue
                sim = max(self.embedder.cosine_similarity(vec_a, vec_b), 0.0)
                if sim > best:
                    best = sim
                    best_pair = (
                        self._trim_snippet(subj.get("text", "")),
                        self._trim_snippet(cand.get("text", "")),
                    )
        return best_pair

    @staticmethod
    def _trim_snippet(text: str, limit: int = 90) -> str:
        snippet = (text or "").strip()
        if len(snippet) <= limit:
            return snippet
        return snippet[: limit - 3].rstrip() + "..."

    def _suggest_anchor_texts(
        self, subj_post: Dict[str, Any], cand_post: Dict[str, Any]
    ) -> Tuple[str, str]:
        forward = self._build_anchor_phrase(cand_post)
        reverse = self._build_anchor_phrase(subj_post)
        return forward, reverse

    def _build_anchor_phrase(self, post: Dict[str, Any]) -> str:
        title = (post.get("title") or "").strip()
        normalized_title = self._normalize_title(title)
        keywords = self._top_keywords(post.get("excerpt", ""))
        if normalized_title and keywords:
            return f"{normalized_title} ({keywords[0]})"
        return normalized_title or (keywords[0] if keywords else "")

    @staticmethod
    def _normalize_title(title: str) -> str:
        if not title:
            return ""
        primary = re.split(r"[–\-\|]", title)[0].strip()
        return primary[:60]

    @staticmethod
    def _top_keywords(text: str, limit: int = 3) -> List[str]:
        tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
        stopwords = {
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
            "these",
            "those",
            "most",
            "other",
        }
        filtered = [token for token in tokens if token not in stopwords]
        if not filtered:
            return []
        counts: Dict[str, int] = {}
        for token in filtered:
            counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        return [word for word, _ in ranked[:limit]]
