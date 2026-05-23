"""
Quick end-to-end diagnostic for ingest.py.

Runs ONE URL through the pipeline (fetch -> chunk -> embed -> store)
with every error printed in full. Use this whenever ingest.py reports
mysterious "errors" — it tells you exactly which step is breaking and why.

Usage:
    python debug_ingest.py
    python debug_ingest.py https://www.ato.gov.au/individuals-and-families/medicare-and-private-health-insurance/medicare-levy
"""
from __future__ import annotations

import os
import sys
import traceback

# Pull the actual pipeline pieces from the real ingest module so we test
# the same code path the full run uses.
from ingest import (
    fetch_page_text,
    chunk_text,
    embed_chunks,
    store_in_chromadb,
)

DEFAULT_URL = "https://www.ato.gov.au/individuals-and-families/medicare-and-private-health-insurance/medicare-levy"


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL

    section("0. Environment check")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("  ! OPENAI_API_KEY is NOT set in the environment.")
        print("    -> ingest.py would silently fail every embed call.")
        print("    Fix: create a .env file in this folder with:")
        print("         OPENAI_API_KEY=sk-...your-key-here...")
    else:
        masked = key[:6] + "..." + key[-4:] if len(key) > 12 else "<short>"
        print(f"  OK  OPENAI_API_KEY is set ({masked}, length {len(key)})")

    section(f"1. Fetch  -> {url}")
    try:
        text = fetch_page_text(url)
    except Exception:
        traceback.print_exc()
        return 1
    if not text:
        print("  ! fetch_page_text returned None or empty")
        print("    -> page was unreachable, 403'd, or < 200 chars of text")
        return 1
    print(f"  OK  fetched {len(text)} chars")
    print(f"  preview: {text[:200].replace(chr(10), ' / ')!r}")

    section("2. Chunk")
    try:
        chunks = chunk_text(text, url)
    except Exception:
        traceback.print_exc()
        return 1
    print(f"  OK  {len(chunks)} chunks created (chunk[0] = {len(chunks[0]['text'])} chars)")

    section("3. Embed (OpenAI API call)")
    try:
        chunks = embed_chunks(chunks)
    except Exception as exc:
        print(f"  ! EMBED FAILED: {type(exc).__name__}: {exc}")
        print()
        traceback.print_exc()
        print()
        print("  Most common causes:")
        print("    - OPENAI_API_KEY missing or invalid (see step 0)")
        print("    - Account out of credit / spending cap reached")
        print("    - Wrong model name")
        print("    - Network blocked from this machine")
        return 1
    dims = len(chunks[0].get("embedding") or [])
    print(f"  OK  all {len(chunks)} chunks embedded (vector dim = {dims})")

    section("4. Store in ChromaDB")
    try:
        n = store_in_chromadb(chunks)
    except Exception:
        traceback.print_exc()
        return 1
    print(f"  OK  stored {n} new chunks (the rest were already present)")

    section("ALL FOUR STEPS PASSED")
    print("  ingest.py should work end-to-end now.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
