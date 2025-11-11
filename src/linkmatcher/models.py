from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse
import uuid


@dataclass
class SiteProfile:
    id: str
    url: str
    domain: str
    title: str
    description: str
    language: str
    topics: List[str]
    keywords: List[str]
    link_formats: List[str]
    authority: float
    monthly_visits: int
    content_profile: str
    notes: str = ""
    recent_posts: List[Dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

    @classmethod
    def create(
        cls,
        url: str,
        title: str,
        description: str,
        language: str,
        topics: List[str],
        keywords: List[str],
        link_formats: List[str],
        authority: float,
        monthly_visits: int,
        notes: str = "",
        extra_text: str = "",
    ) -> "SiteProfile":
        normalized_url = url if url.startswith("http") else f"https://{url}"
        parsed = urlparse(normalized_url)
        domain = parsed.netloc or parsed.path
        profile_text = " \n".join(
            filter(
                None,
                [
                    title.strip(),
                    description.strip(),
                    "Topics: " + ", ".join(topics or []),
                    "Keywords: " + ", ".join(keywords or []),
                    extra_text.strip(),
                ],
            )
        )
        return cls(
            id=str(uuid.uuid4()),
            url=normalized_url,
            domain=domain.lower(),
            title=title.strip() or domain,
            description=description.strip() or "",
            language=(language or "unknown").lower(),
            topics=[t.strip() for t in topics if t.strip()],
            keywords=[k.strip() for k in keywords if k.strip()],
            link_formats=[fmt.strip().lower() for fmt in link_formats if fmt.strip()],
            authority=float(authority),
            monthly_visits=int(monthly_visits),
            content_profile=profile_text,
            notes=notes.strip(),
            recent_posts=[],
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SiteProfile":
        return cls(
            id=data["id"],
            url=data["url"],
            domain=data["domain"],
            title=data.get("title", ""),
            description=data.get("description", ""),
            language=data.get("language", "unknown"),
            topics=data.get("topics", []),
            keywords=data.get("keywords", []),
            link_formats=data.get("link_formats", []),
            authority=float(data.get("authority", 0.0)),
            monthly_visits=int(data.get("monthly_visits", 0)),
            content_profile=data.get("content_profile", ""),
            notes=data.get("notes", ""),
            created_at=data.get("created_at", datetime.utcnow().isoformat() + "Z"),
            recent_posts=data.get("recent_posts", []),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MatchResult:
    candidate: SiteProfile
    score: float
    reasons: List[Tuple[str, str]]
