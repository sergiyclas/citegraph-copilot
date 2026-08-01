"""HTTP clients for arXiv and Semantic Scholar.

Split by what each source is trusted for:

* arXiv supplies titles, abstracts, dates and categories. Its metadata is CC0, so
  the abstracts can be committed to a public repository without ambiguity.
* Semantic Scholar supplies citation edges only, as pairs of identifiers. Facts
  about who cites whom are not copyrightable, which keeps the committed dump
  clean regardless of how the API terms evolve.

Every response is cached on disk. The crawl is re-run often while tuning the seed
set, and Semantic Scholar allows roughly one request per second without a key.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx

logger = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1"

ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_SCHEMA = "{http://arxiv.org/schemas/atom}"

# arXiv asks for a three second delay between calls. Unauthenticated Semantic
# Scholar is stricter than its documented 1 rps in practice, so the delay is
# deliberately generous: the dump is built once and cached forever.
ARXIV_DELAY = 3.0
S2_DELAY = 3.5


class Cache:
    """Content-addressed disk cache so a re-run costs nothing."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def get(self, key: str):
        path = self._path(key)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def put(self, key: str, value) -> None:
        self._path(key).write_text(json.dumps(value), encoding="utf-8")


class SemanticScholar:
    """Citation edges. Never used for abstracts."""

    def __init__(self, cache: Cache, api_key: str | None = None):
        self.cache = cache
        headers = {"x-api-key": api_key} if api_key else {}
        self.client = httpx.Client(timeout=60, headers=headers, follow_redirects=True)
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < S2_DELAY:
            time.sleep(S2_DELAY - elapsed)
        self._last_call = time.monotonic()

    def _get(self, url: str, params: dict, attempts: int = 7):
        for attempt in range(attempts):
            self._throttle()
            response = self.client.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            if response.status_code in (429, 502, 503, 504):
                wait = min(60, 3 * 2 ** attempt)
                logger.warning("S2 %s, retrying in %ss", response.status_code, wait)
                time.sleep(wait)
                continue
            response.raise_for_status()
        raise RuntimeError(
            f"Semantic Scholar kept returning errors for {url}. "
            f"Set SEMANTIC_SCHOLAR_API_KEY in .env to raise the rate limit, or retry later; "
            f"progress so far is cached and will not be refetched."
        )

    def references(self, arxiv_id: str, limit: int = 200) -> list[str]:
        """arXiv ids this paper cites."""
        return self._edge_list(arxiv_id, "references", limit)

    def citations(self, arxiv_id: str, limit: int = 200) -> list[str]:
        """arXiv ids that cite this paper."""
        return self._edge_list(arxiv_id, "citations", limit)

    def _edge_list(self, arxiv_id: str, kind: str, limit: int) -> list[str]:
        key = f"{kind}::{arxiv_id}::{limit}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        out: list[str] = []
        offset = 0
        while len(out) < limit:
            page = self._get(
                f"{S2_API}/paper/arXiv:{arxiv_id}/{kind}",
                {"fields": "externalIds", "limit": min(100, limit - len(out)), "offset": offset},
            )
            rows = page.get("data", [])
            if not rows:
                break
            for row in rows:
                inner = row.get("citedPaper" if kind == "references" else "citingPaper") or {}
                other = (inner.get("externalIds") or {}).get("ArXiv")
                if other:
                    out.append(other)
            if len(rows) < 100:
                break
            offset += len(rows)

        self.cache.put(key, out)
        return out

    def close(self) -> None:
        self.client.close()


class ArxivMetadata:
    """Titles, abstracts, dates, categories and authors. CC0."""

    def __init__(self, cache: Cache):
        self.cache = cache
        self.client = httpx.Client(timeout=90, follow_redirects=True)
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < ARXIV_DELAY:
            time.sleep(ARXIV_DELAY - elapsed)
        self._last_call = time.monotonic()

    def find_by_title(self, title: str) -> dict | None:
        """Resolve a seed title to an arXiv id.

        Done here rather than through Semantic Scholar because the S2 search
        endpoint rate-limits far more aggressively than its other endpoints and
        rejects even a slow crawl without an API key.
        """
        key = f"title::{title}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached or None

        match = None
        for attempt in range(4):
            self._throttle()
            response = self.client.get(
                ARXIV_API, params={"search_query": f'ti:"{title}"', "max_results": 1}
            )
            if response.status_code != 200:
                time.sleep(2 ** attempt)
                continue
            try:
                root = ET.fromstring(response.text)
            except ET.ParseError:
                time.sleep(2 ** attempt)
                continue
            entry = root.find("a:entry", ATOM)
            if entry is not None:
                record = self._parse_entry(entry)
                if record:
                    match = {"arxiv_id": record["arxiv_id"], "title": record["title"]}
                    self.cache.put(f"meta::{record['arxiv_id']}", record)
            break

        self.cache.put(key, match or {})
        return match

    def fetch(self, arxiv_ids: list[str], batch_size: int = 100) -> dict[str, dict]:
        out: dict[str, dict] = {}
        pending: list[str] = []

        for arxiv_id in arxiv_ids:
            cached = self.cache.get(f"meta::{arxiv_id}")
            if cached:
                out[arxiv_id] = cached
            else:
                pending.append(arxiv_id)

        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            logger.info("arXiv metadata %d-%d of %d", start, start + len(batch), len(pending))
            for arxiv_id, record in self._fetch_batch(batch).items():
                self.cache.put(f"meta::{arxiv_id}", record)
                out[arxiv_id] = record

        return out

    def _fetch_batch(self, batch: list[str], attempts: int = 4) -> dict[str, dict]:
        for attempt in range(attempts):
            self._throttle()
            response = self.client.get(
                ARXIV_API, params={"id_list": ",".join(batch), "max_results": len(batch)}
            )
            if response.status_code != 200:
                time.sleep(2 ** attempt)
                continue
            try:
                root = ET.fromstring(response.text)
            except ET.ParseError:
                time.sleep(2 ** attempt)
                continue
            return {
                record["arxiv_id"]: record
                for record in (self._parse_entry(e) for e in root.findall("a:entry", ATOM))
                if record
            }
        logger.warning("arXiv batch failed after %d attempts (%d ids)", attempts, len(batch))
        return {}

    @staticmethod
    def _parse_entry(entry) -> dict | None:
        raw_id = entry.find("a:id", ATOM)
        if raw_id is None:
            return None
        # Strip the version suffix so ids match the ones Semantic Scholar returns.
        arxiv_id = raw_id.text.rsplit("/", 1)[-1].split("v")[0]

        title_el = entry.find("a:title", ATOM)
        summary_el = entry.find("a:summary", ATOM)
        published_el = entry.find("a:published", ATOM)
        if title_el is None or summary_el is None or published_el is None:
            return None

        primary = entry.find(f"{ARXIV_SCHEMA}primary_category")
        return {
            "arxiv_id": arxiv_id,
            "title": " ".join(title_el.text.split()),
            "abstract": " ".join(summary_el.text.split()),
            "published": published_el.text[:10],
            "primary_category": primary.get("term") if primary is not None else None,
            "categories": [c.get("term") for c in entry.findall("a:category", ATOM)],
            "authors": [
                a.find("a:name", ATOM).text
                for a in entry.findall("a:author", ATOM)
                if a.find("a:name", ATOM) is not None
            ],
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        }

    def close(self) -> None:
        self.client.close()
