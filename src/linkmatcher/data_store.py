from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

from .models import SiteProfile

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DATA_FILE = DATA_DIR / "sites.json"


def _ensure_store() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        DATA_FILE.write_text("[]", encoding="utf-8")


def load_sites() -> List[SiteProfile]:
    _ensure_store()
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return [SiteProfile.from_dict(item) for item in raw]


def save_sites(sites: List[SiteProfile]) -> None:
    _ensure_store()
    payload = [site.to_dict() for site in sites]
    DATA_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def upsert_site(site: SiteProfile) -> None:
    sites = load_sites()
    existing_index = next((idx for idx, s in enumerate(sites) if s.domain == site.domain), None)
    if existing_index is None:
        sites.append(site)
    else:
        sites[existing_index] = site
    save_sites(sites)


def find_site(identifier: str) -> Optional[SiteProfile]:
    identifier = normalize_identifier(identifier)
    for site in load_sites():
        if site.domain == identifier:
            return site
    return None


def normalize_identifier(raw: str) -> str:
    identifier = (raw or "").strip().lower()
    if identifier.startswith("http://") or identifier.startswith("https://"):
        parsed = urlparse(identifier)
        if parsed.netloc:
            return parsed.netloc
    return identifier.rstrip("/")
