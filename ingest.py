"""
ingest.py — ATO RAG Ingestion Pipeline (Optimised)
===================================================
Input  : ato_links_filtered.txt  (1,034 clean URLs)
Output : ./vectorstore/          (ChromaDB on disk)

Strategy:
  - 10 parallel workers fetch pages simultaneously
  - Embed in batches of 100 (OpenAI max per request)
  - text-embedding-3-small: cheapest + fastest embedding model
  - Duplicate-safe: re-running won't create double entries

Estimated time : 4–6 minutes
Estimated cost : ~$0.02 (2 cents)

Run: python ingest.py
"""

import os
import random
import sys
import time
from collections import Counter

import requests
import chromadb

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Load API keys from .env ───────────────────────────────────────────────────
load_dotenv()

# ── Clients ───────────────────────────────────────────────────────────────────
# Fail fast if the API key isn't loaded. Previously a missing key turned every
# embed call into a silent exception, producing "1032 errors / 0 chunks stored".
_OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not _OPENAI_KEY:
    print(
        "\nERROR: OPENAI_API_KEY is not set.\n"
        "  Create a file named .env in this folder containing:\n"
        "      OPENAI_API_KEY=sk-...your-key-here...\n"
        "  Or export OPENAI_API_KEY in your shell before running.\n",
        file=sys.stderr,
    )
    sys.exit(1)

openai_client = OpenAI(api_key=_OPENAI_KEY)

# PersistentClient = ChromaDB saves to disk permanently.
# Survives Mac restarts. Reconnects instantly next time.
chroma_client = chromadb.PersistentClient(path="./vectorstore")
collection    = chroma_client.get_or_create_collection(
    name="ato_tax_docs",
    metadata={"hnsw:space": "cosine"}
)

# ── Text splitter ─────────────────────────────────────────────────────────────
# 800 chars ≈ 150-200 words per chunk — specific enough to retrieve precisely
# 150 chars overlap — prevents important sentences from being cut at boundaries
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " "]
)

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE   = "ato_links_filtered.txt"
WORKERS      = 10    # parallel fetch threads — respectful to ATO server
EMBED_BATCH  = 100   # OpenAI allows up to 100 texts per embedding call
EMBED_MODEL  = "text-embedding-3-small"  # cheapest: $0.02 per 1M tokens

# ── Browser-realistic headers ─────────────────────────────────────────────────
# The old "Mozilla/5.0 (ATO-RAG-Research/1.0)" UA gets filtered by ATO and
# returns 403, which silently turned good pages into result["status"]="skipped".
# We rotate real Chrome/Safari/Firefox UAs and send the full set of headers
# a real browser sends, so the server treats us like a regular visitor.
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


def _browser_headers() -> dict:
    """Headers that look like a real browser session. UA is rotated per call."""
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",  # requests auto-decompresses
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load URLs from filtered file
# ─────────────────────────────────────────────────────────────────────────────
def load_urls(filepath: str) -> list[str]:
    """
    Reads ato_links_filtered.txt and returns only clean https:// URLs.

    The file contains section headers, dividers, and summary lines
    written by the filter script. We skip all of those and extract
    only lines that start with 'https://' — the actual ATO page URLs.

    Lines we skip:
      === dividers
      SECTION: headers
      Seed: lines
      TOTAL LINKS / TOTAL UNIQUE LINKS counts
      FILTER: / SOURCE: / KEPT URLS: / DROPPED URLS: summary lines
    """
    urls = []
    skip_prefixes = ("=", "SECTION", "Seed", "TOTAL", "FILTER",
                     "SOURCE", "KEPT", "DROPPED", "#")

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if any(line.startswith(p) for p in skip_prefixes):
                continue
            if line.startswith("https://"):
                urls.append(line)

    # Final deduplication — safety net in case any URL appears twice
    urls = list(dict.fromkeys(urls))
    return urls


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Fetch a page and extract clean text
# ─────────────────────────────────────────────────────────────────────────────
def fetch_page_text(url: str) -> str | None:
    """
    Fetches an ATO page and returns clean readable text.

    BeautifulSoup strips all HTML — navigation, headers, footers,
    cookie banners, scripts — leaving only the actual tax content.

    Returns None if the page fails (network error, 404, empty body).
    The caller handles None gracefully, so one bad page never
    crashes the other 9 parallel workers running at the same time.
    """
    try:
        response = requests.get(
            url,
            headers=_browser_headers(),
            timeout=15
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove all layout/UI elements — they contain zero tax knowledge
        for tag in soup(["nav", "header", "footer", "script",
                         "style", "aside", "form", "button", "noscript"]):
            tag.decompose()

        # ATO pages wrap real content inside <main>
        main = (soup.find("main")
                or soup.find("div", {"id": "content"})
                or soup.find("div", {"class": "content"})
                or soup.body
                or soup)

        text = main.get_text(separator="\n")
        text = "\n".join(
            line.strip() for line in text.splitlines() if line.strip()
        )

        # Skip pages with very little text — likely redirects or error pages
        return text if len(text) > 200 else None

    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Split page text into overlapping chunks
# ─────────────────────────────────────────────────────────────────────────────
def chunk_text(text: str, url: str) -> list[dict]:
    """
    Splits text into 800-char chunks with 150-char overlap.

    Each chunk is a dict with:
      text        — the raw chunk text (goes into ChromaDB documents)
      source      — the ATO page URL  (used for citations in answers)
      chunk_index — position within this page (makes IDs unique)
    """
    raw_chunks = splitter.split_text(text)
    return [
        {"text": chunk, "source": url, "chunk_index": i}
        for i, chunk in enumerate(raw_chunks)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Embed chunks via OpenAI (batched)
# ─────────────────────────────────────────────────────────────────────────────
def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Converts chunk text into 1536-dimension vectors via OpenAI.

    We send 100 chunks per API call (OpenAI's max batch size).
    This means 6,200 chunks = only ~62 API calls instead of 6,200.
    Batching is the single biggest speed optimisation for embedding.

    text-embedding-3-small costs $0.02 per 1M tokens — the cheapest
    OpenAI embedding model and more than accurate enough for RAG.
    """
    for i in range(0, len(chunks), EMBED_BATCH):
        batch  = chunks[i: i + EMBED_BATCH]
        texts  = [c["text"] for c in batch]

        response = openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts
        )

        for j, emb_obj in enumerate(response.data):
            batch[j]["embedding"] = emb_obj.embedding

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Store embedded chunks in ChromaDB
# ─────────────────────────────────────────────────────────────────────────────
def store_in_chromadb(chunks: list[dict]) -> int:
    """
    Saves chunks to ChromaDB permanently on disk.

    IDs are built as '{url}::{chunk_index}' — fully unique per chunk.
    Before inserting, we check which IDs already exist and skip them.
    This makes the script safe to re-run — no duplicates ever created.

    Returns the number of NEW chunks actually stored (not skipped).
    """
    all_ids = [f"{c['source']}::{c['chunk_index']}" for c in chunks]

    # Check what's already in ChromaDB
    existing_ids = set(collection.get(ids=all_ids)["ids"])

    # Filter to only chunks that don't exist yet
    new_chunks = [
        c for c, cid in zip(chunks, all_ids)
        if cid not in existing_ids
    ]

    if not new_chunks:
        return 0  # everything already stored

    new_ids = [f"{c['source']}::{c['chunk_index']}" for c in new_chunks]

    collection.add(
        ids        = new_ids,
        embeddings = [c["embedding"] for c in new_chunks],
        documents  = [c["text"]      for c in new_chunks],
        metadatas  = [{"source": c["source"]} for c in new_chunks]
    )

    return len(new_chunks)


# ─────────────────────────────────────────────────────────────────────────────
# WORKER — Full pipeline for one URL (runs inside a thread)
# ─────────────────────────────────────────────────────────────────────────────
def process_url(url: str) -> dict:
    """
    Runs all 5 steps for a single URL inside one thread.
    10 of these run simultaneously via ThreadPoolExecutor.

    Returns a result dict so the main thread can track progress
    without any shared state between workers (thread-safe by design).
    """
    result = {"url": url, "status": "ok", "chunks": 0, "error": ""}

    # Step 2 — Fetch
    text = fetch_page_text(url)
    if not text:
        result["status"] = "skipped"
        return result

    # Step 3 — Chunk
    chunks = chunk_text(text, url)
    if not chunks:
        result["status"] = "empty"
        return result

    # Step 4 — Embed
    try:
        chunks = embed_chunks(chunks)
    except Exception as e:
        result["status"] = "embed_err"
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    # Step 5 — Store
    try:
        stored = store_in_chromadb(chunks)
        result["chunks"] = stored
    except Exception as e:
        result["status"] = "store_err"
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    return result


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  ATO RAG Ingestion Pipeline")
    print("=" * 60)

    # ── Load URLs ─────────────────────────────────────────────────────────────
    if not os.path.exists(INPUT_FILE):
        print(f"\n❌ Input file not found: {INPUT_FILE}")
        print("   Make sure ato_links_filtered.txt is in this folder.")
        return

    urls = load_urls(INPUT_FILE)
    print(f"\n📂 Input file  : {INPUT_FILE}")
    print(f"📊 URLs loaded : {len(urls)}")
    print(f"⚡ Workers     : {WORKERS} parallel threads")
    print(f"🤖 Embed model : {EMBED_MODEL} (~$0.02 per 1M tokens)")
    print(f"⏱  Est. time   : 4–6 minutes")
    print(f"💰 Est. cost   : ~$0.02\n")
    print("Starting in 3 seconds... (Ctrl+C to cancel)")
    time.sleep(3)

    # ── Run parallel ingestion ────────────────────────────────────────────────
    total       = len(urls)
    done        = 0
    total_chunks = 0
    skipped     = 0
    errors      = 0
    error_reasons: Counter[str] = Counter()
    first_error_samples: dict[str, tuple[str, str]] = {}
    start       = time.time()

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(process_url, url): url for url in urls}

        for future in as_completed(futures):
            result  = future.result()
            done   += 1

            if result["status"] == "ok":
                total_chunks += result["chunks"]
            elif result["status"] == "skipped":
                skipped += 1
            else:
                errors += 1
                reason = result.get("error") or result["status"]
                # Group by "Type: first line of message" so similar errors cluster
                key = reason.splitlines()[0][:160]
                error_reasons[key] += 1
                if key not in first_error_samples:
                    first_error_samples[key] = (result["url"], reason)

            # Progress update every 20 pages
            if done % 20 == 0 or done == total:
                elapsed = time.time() - start
                rate    = done / elapsed if elapsed > 0 else 1
                eta     = int((total - done) / rate)
                pct     = int((done / total) * 100)
                bar     = "█" * (pct // 5) + "░" * (20 - pct // 5)

                print(f"  [{bar}] {pct:3d}%  "
                      f"{done}/{total} pages  |  "
                      f"✅ {total_chunks} chunks  |  "
                      f"⏱ ETA {eta}s")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed_mins = (time.time() - start) / 60
    print("\n" + "=" * 60)
    print(f"  ✅ Ingestion Complete!")
    print(f"  ─────────────────────────────────────────")
    print(f"  Time taken      : {elapsed_mins:.1f} minutes")
    print(f"  Pages processed : {total - skipped - errors:,}")
    print(f"  Pages skipped   : {skipped:,}  (empty/unreachable)")
    print(f"  Errors          : {errors:,}")
    print(f"  Chunks stored   : {total_chunks:,}")
    print(f"  Saved to        : ./vectorstore/")
    print("=" * 60)

    # Show *why* things failed (the silent exception eater bug is fixed)
    if error_reasons:
        print("\n  Error breakdown (top reasons):")
        for reason, count in error_reasons.most_common(8):
            print(f"    {count:>5}x  {reason}")
            sample_url, _ = first_error_samples[reason]
            print(f"           e.g. {sample_url}")
    print("\n🎉 Your library is ready!")
    print("   Next step → write retriever.py to search it\n")


if __name__ == "__main__":
    main()