from __future__ import annotations

import re
from urllib.parse import urlparse

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .crawler import CrawlResult, crawl_recent_posts
from .data_store import find_site, load_sites, upsert_site
from .embedder import EmbeddingService
from .matcher import MatchEngine
from .models import SiteProfile
from .post_store import save_post
from .scraper import ScrapeError, scrape_site
from .text_utils import chunk_content

app = typer.Typer(help="Prototype CLI for AI-assisted link exchange matching")
console = Console()


@app.command()
def ingest(
    url: str = typer.Argument(..., help="Homepage URL of the site to add"),
    authority: float = typer.Option(40.0, help="Domain authority score (0-100)"),
    monthly_visits: int = typer.Option(10000, help="Estimated monthly organic visits"),
    topics: str = typer.Option("", help="Comma separated high-level topics"),
    link_formats: str = typer.Option(
        "guest_post,resource_link",
        help="Comma separated preferred link formats",
    ),
    notes: str = typer.Option("", help="Optional note or context"),
    manual_title: str = typer.Option("", help="Override the scraped title"),
    manual_description: str = typer.Option("", help="Override the scraped description"),
    skip_scrape: bool = typer.Option(False, help="Skip live scraping and rely on manual data"),
):
    """Add or update a site profile."""

    try:
        snapshot = scrape_site(url) if not skip_scrape else None
    except ScrapeError as exc:
        console.print(f"[bold red]Scrape failed[/bold red]: {exc}")
        raise typer.Exit(code=1)

    title = manual_title or (snapshot["title"] if snapshot else "")
    description = manual_description or (snapshot["description"] if snapshot else "")
    language = snapshot["language"] if snapshot else "unknown"
    keywords = snapshot["keywords"] if snapshot else []
    capture_topics = split_csv(topics) or keywords[:5]
    formats = split_csv(link_formats)

    profile = SiteProfile.create(
        url=url,
        title=title,
        description=description,
        language=language,
        topics=capture_topics,
        keywords=keywords,
        link_formats=formats,
        authority=authority,
        monthly_visits=monthly_visits,
        notes=notes,
        extra_text=snapshot["raw_text"] if snapshot else "",
    )
    upsert_site(profile)

    console.print(
        f"[green]Stored profile for[/green] {profile.domain} "
        f"(language={profile.language}, topics={', '.join(profile.topics)})"
    )


@app.command("list")
def list_sites() -> None:
    """List the onboarded sites"""
    sites = load_sites()
    if not sites:
        console.print("[yellow]No sites stored yet. Use `python -m linkmatcher.cli ingest ...`[/yellow]")
        return

    table = Table(
        "Domain",
        "Authority",
        "Monthly Visits",
        "Language",
        "Topics",
        "Link Formats",
        box=box.SIMPLE_HEAVY,
    )
    for site in sites:
        table.add_row(
            site.domain,
            f"{site.authority:.0f}",
            f"{site.monthly_visits:,}",
            site.language,
            ", ".join(site.topics[:3]),
            ", ".join(site.link_formats) or "-",
        )
    console.print(table)


@app.command()
def match(
    identifier: str = typer.Argument(..., help="Domain or URL to use as the source site"),
    limit: int = typer.Option(5, help="Maximum matches to display"),
):
    """Find compatible link exchange partners for a stored site."""
    subject = find_site(identifier)
    if not subject:
        console.print(f"[red]No site found for {identifier}. Ingest it first.[/red]")
        raise typer.Exit(code=1)

    sites = load_sites()
    engine = MatchEngine()
    matches = engine.find_matches(subject, sites, limit=limit)

    if not matches:
        console.print("[yellow]No candidates available yet.[/yellow]")
        return

    table = Table(
        "Score",
        "Domain",
        "Authority",
        "Language",
        "Details",
        box=box.SIMPLE_HEAVY,
        show_lines=False,
    )
    for match_result in matches:
        candidate = match_result.candidate
        details_renderable = _format_match_details(match_result.reasons)
        table.add_row(
            f"{match_result.score:.2f}",
            candidate.domain,
            f"{candidate.authority:.0f}",
            candidate.language,
            details_renderable,
        )
    console.print(table)
    console.print(
        f"[dim]Embedding backend: {engine.embedder.backend}. Higher score means better fit.[/dim]"
    )


@app.command()
def crawl(
    identifier: str = typer.Argument(..., help="Domain or URL of the stored site"),
    max_pages: int = typer.Option(5, help="Maximum number of blog/article pages to ingest"),
) -> None:
    """Fetch recent blog-style pages and enrich the stored profile."""
    site = find_site(identifier)
    if not site:
        console.print(f"[red]No site found for {identifier}. Ingest it first.[/red]")
        raise typer.Exit(code=1)

    start_url = identifier if identifier.startswith("http") else site.url
    console.print(
        f"[cyan]Crawling recent posts for[/cyan] {site.domain} "
        f"(start={start_url}, limit={max_pages})"
    )
    embedder = EmbeddingService()
    try:
        result = crawl_recent_posts(start_url, max_pages=max_pages)
    except ScrapeError as exc:
        console.print(f"[bold red]Crawl failed[/bold red]: {exc}")
        raise typer.Exit(code=1)

    if not result.pages:
        console.print("[yellow]No blog-style links discovered on the homepage.[/yellow]")
        return

    updated = _merge_crawl(site, result, embedder)
    upsert_site(updated)

    console.print(
        f"[green]Updated[/green] {updated.domain} with {len(result.pages)} recent posts. "
        f"Keywords now: {', '.join(updated.keywords[:6]) or 'n/a'}"
    )


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


HIGHLIGHT_MARKER = "\n\nRecent blog highlights:\n"
POST_CONTENT_MARKER = "\n\nPost content sample:\n"
SLUG_SANITIZE_RE = re.compile(r"[^a-z0-9-]+")


def _merge_crawl(site: SiteProfile, result: CrawlResult, embedder: EmbeddingService) -> SiteProfile:
    contents = [page.content for page in result.pages]
    embeddings = embedder.encode(contents)
    if not embeddings:
        embeddings = [[0.0] for _ in contents]

    new_posts = []
    for page, vector in zip(result.pages, embeddings):
        chunk_texts = chunk_content(page.content, max_chars=320)
        chunk_embeddings = embedder.encode(chunk_texts) if chunk_texts else []
        chunk_records = [
            {
                "index": idx,
                "text": chunk_text,
                "embedding": chunk_embeddings[idx] if idx < len(chunk_embeddings) else [],
            }
            for idx, chunk_text in enumerate(chunk_texts)
        ]

        slug = _slugify_url(page.url)
        content_path = save_post(
            site.domain,
            slug,
            {
                "url": page.url,
                "title": page.title,
                "content": page.content,
                "excerpt": page.excerpt,
                "word_count": page.word_count,
                "published_at": page.published_at,
                "embedding": vector,
                "chunks": chunk_records,
            },
        )
        new_posts.append(
            {
                "url": page.url,
                "title": page.title,
                "excerpt": page.excerpt[:400],
                "slug": slug,
                "word_count": page.word_count,
                "content_path": content_path,
                "published_at": page.published_at,
                "embedding": vector,
                "has_chunks": bool(chunk_records),
            }
        )

    existing_posts = site.recent_posts or []
    merged_posts = _merge_posts(new_posts, existing_posts)

    combined_keywords = (
        _dedupe(result.keywords + site.keywords)[:24] if result.keywords else site.keywords
    )
    highlight_lines = [
        f"- {post['title']}: {post['excerpt'][:220]}..."
        for post in merged_posts[:4]
        if post.get("excerpt")
    ]
    base_profile = _strip_post_sections(site.content_profile)
    content_profile = base_profile
    if highlight_lines:
        content_profile = f"{base_profile}{HIGHLIGHT_MARKER}" + "\n".join(highlight_lines)
    if result.aggregated_text:
        content_profile += POST_CONTENT_MARKER + result.aggregated_text[:6000]

    payload = site.to_dict()
    payload["recent_posts"] = merged_posts
    payload["content_profile"] = content_profile
    payload["keywords"] = combined_keywords
    return SiteProfile.from_dict(payload)


def _merge_posts(
    new_posts: list[dict[str, str]], existing_posts: list[dict[str, str]]
) -> list[dict[str, str]]:
    seen: set[str] = set()
    merged: list[dict[str, str]] = []

    for post in new_posts + existing_posts:
        url = post.get("url")
        slug = post.get("slug") or url
        dedupe_key = f"{url}-{slug}"
        if not url or dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        merged.append(post)
        if len(merged) >= 10:
            break
    return merged


def _strip_post_sections(content_profile: str) -> str:
    markers = [HIGHLIGHT_MARKER, POST_CONTENT_MARKER]
    indices = [content_profile.find(marker) for marker in markers if marker in content_profile]
    if not indices:
        return content_profile
    cut = min(index for index in indices if index != -1)
    return content_profile[:cut]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = item.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def _slugify_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/") or parsed.netloc or "post"
    slug = path.replace("/", "-").lower()
    slug = SLUG_SANITIZE_RE.sub("-", slug).strip("-")
    if not slug:
        slug = "post"
    return slug[:80]


def _format_match_details(reasons: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for label, value in reasons:
        lines.append(f"{label:<26} {value}")
        lines.append("")
    return escape("\n".join(lines).rstrip())


if __name__ == "__main__":
    app()
