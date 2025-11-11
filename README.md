# Link Exchange CLI Prototype

This command-line prototype shows how an "AI-assisted" link exchange marketplace could behave before building a full product. It lets you onboard sites, scrape basic metadata, embed their content, and score potential exchange partners directly from the terminal.

## Features
- `ingest`: scrape a site (title/meta/keywords), attach authority + traffic estimates, and store a normalized profile.
- `match`: run an embedding-powered scorer (SentenceTransformers if available, TF-IDF fallback) to rank the closest partners.
- `crawl`: discover recent blog/article links on a site, store full article bodies under `data/posts/<domain>/`, and append summaries so matching can use deeper topical context.
- `list`: inspect the current catalog of sites stored under `data/sites.json`.

## Getting Started
```bash
cd /Users/joshwardini/Documents/dev/serpwatch/linkExchange
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
python3 -m pip install -r requirements.txt
```

All commands assume `PYTHONPATH=src` so the `linkmatcher` package is discoverable:

```bash
PYTHONPATH=src python3 -m linkmatcher.cli list
```

## Typical Workflow
1. **Add a new site** (scrapes automatically):
   ```bash
   PYTHONPATH=src python3 -m linkmatcher.cli ingest https://example.com \
     --authority 52 --monthly-visits 45000 \
     --topics "ai tools,marketing automation" \
     --link-formats "guest_post,newsletter_swap"
   ```
2. **Review the catalog**:
   ```bash
   PYTHONPATH=src python3 -m linkmatcher.cli list
   ```
3. **Optionally pull recent blog posts** (you can target the homepage or a specific blog listing URL). This saves raw article JSON under `data/posts/<domain>/` and updates the in-memory text used for matching:
   ```bash
   PYTHONPATH=src python3 -m linkmatcher.cli crawl example.com --max-pages 5
   PYTHONPATH=src python3 -m linkmatcher.cli crawl https://example.com/blog/ --max-pages 10
   ```
4. **Find matches for a given domain**:
   ```bash
   PYTHONPATH=src python3 -m linkmatcher.cli match growthledger.io --limit 5
   ```

## Implementation Notes
- **Scraping**: quick `requests + BeautifulSoup` fetch for the homepage plus keyword extraction.
- **Language detection**: `langdetect` provides a rough guess so dissimilar locales can be filtered.
- **Embeddings**: defaults to `all-MiniLM-L6-v2` (SentenceTransformers); if the model cannot load, it falls back to a lightweight hashing vectorizer so the CLI still works offline.
- **Blog crawler**: when you run `crawl`, it looks for `<article>` cards, follows the canonical URLs, extracts the full body text (up to ~12k chars), stores it in `data/posts/<domain>/<slug>.json`, and refreshes the site’s summary so embeddings incorporate the latest content.
- **Per-post embeddings & snippets**: each saved article gets its own vector plus sentence-level chunk vectors, enabling article-to-article matching. The `match` output now calls out the exact snippet inside each post where a link would make sense and proposes anchor text ideas for both directions.
- **Scoring**: composite of semantic similarity, article overlap, authority delta, traffic parity, link format overlap, and language alignment.
- **Storage**: simple JSON file at `data/sites.json` plus per-article blobs in `data/posts/` so it’s easy to inspect or reset.

## Next Ideas
- Pipe real authority/traffic metrics from Moz/Ahrefs APIs.
- Persist embeddings to avoid recomputing and add nightly refresh jobs.
- Track link exchange lifecycle states (proposed/accepted/live) and CLI notifications.
- Push this logic into a worker + API stack once the prototype feels right.
