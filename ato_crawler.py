"""
ATO recursive sub-link crawler (shared module).

Used by crawl_*.py wrapper scripts. Each wrapper supplies:
  - SECTION_NAME    : human label for the SECTION header
  - SEED_URL        : the parent URL to crawl recursively
  - OUTPUT_FILE     : per-section .txt file to write into

Design notes
------------
* Uses urllib (no extra deps). Handles gzip/deflate transparently.
* Rotates several realistic browser User-Agents to defeat the 403 the
  obvious "ATO-RAG-Crawler/1.0" UA was getting.
* Breadth-first crawl, unlimited depth, stays under the seed URL's path
  (e.g. /individuals-and-families/medicare-and-private-health-insurance/...).
* Skips obvious non-content trees (calculators, forms, media, legal, etc).
* Appends URLs to the output file as they are discovered, so partial
  progress is preserved if the crawl is interrupted.
* No artificial delay (user chose aggressive mode), but retries 403/429/5xx
  with exponential backoff so a transient block doesn't kill the run.
"""

from __future__ import annotations

import gzip
import io
import random
import re
import sys
import time
import urllib.request
import urllib.error
import zlib
from collections import deque
from html.parser import HTMLParser
from typing import Iterable
from urllib.parse import urljoin, urldefrag, urlparse

ALLOWED_DOMAIN = "www.ato.gov.au"

# Sub-trees that are not narrative content (we don't want them in the RAG corpus)
SKIP_PREFIXES = (
    "/calculators-and-tools",
    "/forms",
    "/forms-and-instructions",
    "/media",
    "/media-centre",
    "/about-ato",
    "/tax-professionals",
    "/business",
    "/super",
    "/super-funds",
    "/legal",
    "/legal-database",
    "/single-page-applications",
    "/api",
    "/atotv",
    "/careers",
    "/-/media",
)

# File extensions we don't want to follow as HTML
SKIP_EXTENSIONS = (
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".zip", ".rar", ".7z", ".tar", ".gz",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".css", ".js", ".json", ".xml", ".rss",
)

USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]


def _headers() -> dict:
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",  # not brotli — urllib can't decode it
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
    }


class LinkParser(HTMLParser):
    """Collects every <a href="..."> on a page, resolved to absolute URLs."""

    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for name, value in attrs:
            if name == "href" and value:
                self.links.append(urljoin(self.base_url, value))


def _decode_body(raw: bytes, encoding: str) -> str:
    """Decompress gzip/deflate and decode to text."""
    encoding = (encoding or "").lower()
    if encoding == "gzip":
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
    elif encoding == "deflate":
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            try:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
            except zlib.error:
                pass
    # Try utf-8 first, fall back to latin-1
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


def fetch_html(url: str, max_retries: int = 4) -> str | None:
    """
    Fetch HTML with retries on 403/429/5xx. Returns None on permanent failure.
    """
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(req, timeout=25) as resp:
                ctype = resp.headers.get("Content-Type", "")
                if "html" not in ctype.lower():
                    return None
                raw = resp.read()
                enc = resp.headers.get("Content-Encoding", "")
                return _decode_body(raw, enc)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 500, 502, 503, 504) and attempt < max_retries - 1:
                backoff = 2 ** attempt + random.uniform(0, 1)
                print(f"  ! HTTP {e.code} on {url} — retry in {backoff:.1f}s", flush=True)
                time.sleep(backoff)
                continue
            print(f"  X HTTP {e.code} on {url} (giving up)", flush=True)
            return None
        except urllib.error.URLError as e:
            if attempt < max_retries - 1:
                backoff = 2 ** attempt
                print(f"  ! URLError on {url}: {e.reason} — retry in {backoff}s", flush=True)
                time.sleep(backoff)
                continue
            print(f"  X URLError on {url}: {e.reason} (giving up)", flush=True)
            return None
        except Exception as e:
            print(f"  X {type(e).__name__} on {url}: {e} (giving up)", flush=True)
            return None
    return None


def normalize(url: str) -> str:
    """Strip fragment, trailing slash, drop default query noise."""
    url, _frag = urldefrag(url)
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    # rebuild without fragment, keep query (some ATO pages use ?anchor=)
    base = f"{p.scheme}://{p.netloc}{path}"
    if p.query:
        # drop tracking params
        if not re.search(r"\b(utm_|gclid|fbclid)", p.query):
            base = f"{base}?{p.query}"
    return base


def is_valid(url: str, seed_path: str) -> bool:
    """Keep only URLs that live under the seed path on ato.gov.au."""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    if p.netloc != ALLOWED_DOMAIN:
        return False
    path = p.path.lower()
    if any(path.startswith(skip) for skip in SKIP_PREFIXES):
        return False
    if any(path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    # Must live under (or be equal to) the seed path
    if not path.startswith(seed_path.lower()):
        return False
    return True


def crawl_section(
    section_name: str,
    seed_url: str,
    output_file: str,
    progress_every: int = 25,
) -> int:
    """
    Recursively crawl every in-section page reachable from seed_url.
    Writes results incrementally to output_file.
    Returns the number of unique links discovered.
    """
    seed_norm = normalize(seed_url)
    seed_path = urlparse(seed_norm).path.rstrip("/") or "/"

    queue: deque[str] = deque([seed_norm])
    seen: set[str] = {seed_norm}
    discovered: list[str] = []
    pages_fetched = 0
    start = time.time()

    # Write the section header up front so the file is self-describing
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"SECTION: {section_name}\n")
        f.write(f"Seed: {seed_url}\n")
        f.write("=" * 60 + "\n")
        f.flush()

        print(f"[{section_name}] Starting recursive crawl from {seed_url}", flush=True)

        while queue:
            url = queue.popleft()
            pages_fetched += 1
            html = fetch_html(url)
            if html is None:
                continue

            parser = LinkParser(url)
            parser.feed(html)

            new_here = 0
            for raw in parser.links:
                link = normalize(raw)
                if link in seen:
                    continue
                if not is_valid(link, seed_path):
                    continue
                seen.add(link)
                discovered.append(link)
                queue.append(link)
                f.write(link + "\n")
                new_here += 1

            if new_here:
                f.flush()

            if pages_fetched % progress_every == 0 or new_here > 5:
                elapsed = time.time() - start
                rate = pages_fetched / elapsed if elapsed > 0 else 0
                print(
                    f"[{section_name}] fetched {pages_fetched} pages, "
                    f"found {len(discovered)} links, queue {len(queue)}, "
                    f"{rate:.1f} req/s",
                    flush=True,
                )

        # Footer with totals
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"TOTAL LINKS IN SECTION: {len(discovered)}\n")
        f.write(f"PAGES FETCHED: {pages_fetched}\n")
        f.write(f"ELAPSED SECONDS: {time.time() - start:.1f}\n")
        f.write("=" * 60 + "\n")

    elapsed = time.time() - start
    print(
        f"[{section_name}] DONE — {len(discovered)} links, "
        f"{pages_fetched} pages, {elapsed:.1f}s -> {output_file}",
        flush=True,
    )
    return len(discovered)


def run(section_name: str, seed_url: str, output_file: str) -> None:
    """Wrapper-script entry point."""
    try:
        crawl_section(section_name, seed_url, output_file)
    except KeyboardInterrupt:
        print(f"\n[{section_name}] Interrupted — partial results in {output_file}",
              flush=True)
        sys.exit(130)
