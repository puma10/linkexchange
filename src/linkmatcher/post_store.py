from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .data_store import DATA_DIR, ROOT_DIR

POSTS_DIR = DATA_DIR / "posts"


def save_post(domain: str, slug: str, payload: Dict[str, Any]) -> str:
    POSTS_DIR.mkdir(parents=True, exist_ok=True)
    domain_dir = POSTS_DIR / domain.lower()
    domain_dir.mkdir(parents=True, exist_ok=True)
    file_path = domain_dir / f"{slug}.json"
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        return str(file_path.relative_to(ROOT_DIR))
    except ValueError:
        return str(file_path)


def load_post(domain: str, slug: str) -> Optional[Dict[str, Any]]:
    file_path = POSTS_DIR / domain.lower() / f"{slug}.json"
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_post_by_path(content_path: str) -> Optional[Dict[str, Any]]:
    path = Path(content_path)
    if not path.is_absolute():
        path = ROOT_DIR / content_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
