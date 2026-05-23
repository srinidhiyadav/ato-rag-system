"""
ATO Sub-Link Extractor
Run: python extract_ato_links.py
Saves all found links to ato_links.txt
"""

import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

# ── Target ATO sections ──────────────────────────────────────────────────────
SEED_URLS = [
    "https://www.ato.gov.au/individuals-and-families/your-tax-return",
    "https://www.ato.gov.au/individuals-and-families/income-deductions-offsets-and-records",
    "https://www.ato.gov.au/individuals-and-families/medicare-and-private-health-insurance",
    "https://www.ato.gov.au/individuals-and-families/jobs-and-employment-types",
]

ALLOWED_DOMAIN = "www.ato.gov.au"
SKIP_PREFIXES  = ("/calculators-and-tools", "/forms", "/media", "/about-ato",
                  "/tax-professionals", "/business", "/super-funds", "/legal")

# ── Simple HTML parser to pull <a href="..."> ────────────────────────────────
class LinkParser(HTMLParser):
    def __init__(self, base_url):
        super().__init__()
        self.base_url = base_url
        self.links    = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    full = urljoin(self.base_url, value)
                    self.links.append(full)


def is_valid(url: str, seed: str) -> bool:
    """Keep only ATO pages under the same section as the seed."""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    if p.netloc != ALLOWED_DOMAIN:
        return False
    if any(p.path.startswith(skip) for skip in SKIP_PREFIXES):
        return False
    # Must live under the same top-level section
    seed_section = "/" + urlparse(seed).path.strip("/").split("/")[0]
    if not p.path.startswith(seed_section):
        return False
    # Skip anchors-only and query-only links
    if not p.path or p.path == urlparse(seed).path:
        return False
    return True


def fetch_links(url: str) -> list[str]:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (ATO-RAG-Crawler/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        parser = LinkParser(url)
        parser.feed(html)
        return parser.links
    except Exception as e:
        print(f"  ⚠ Could not fetch {url}: {e}")
        return []


def crawl(seed_urls: list[str]) -> dict[str, list[str]]:
    """Crawl each seed URL one level deep and collect sub-links."""
    results: dict[str, list[str]] = {}

    for seed in seed_urls:
        print(f"\n🔍 Crawling: {seed}")
        raw_links  = fetch_links(seed)
        clean      = []
        seen       = set()

        for link in raw_links:
            # Strip fragment
            link = link.split("#")[0].rstrip("/")
            if link in seen:
                continue
            seen.add(link)
            if is_valid(link, seed):
                clean.append(link)

        print(f"   Found {len(clean)} sub-links")
        for l in clean:
            print(f"   → {l}")
        results[seed] = clean

    return results


def save(results: dict[str, list[str]], path: str = "ato_links.txt"):
    all_links = []
    with open(path, "w") as f:
        for seed, links in results.items():
            section = urlparse(seed).path.split("/")[-1].replace("-", " ").title()
            f.write(f"\n{'='*60}\n")
            f.write(f"SECTION: {section}\n")
            f.write(f"Seed: {seed}\n")
            f.write(f"{'='*60}\n")
            for link in links:
                f.write(link + "\n")
                all_links.append(link)

        f.write(f"\n{'='*60}\n")
        f.write(f"TOTAL UNIQUE LINKS: {len(all_links)}\n")
        f.write(f"{'='*60}\n")

    print(f"\n✅ Saved {len(all_links)} links to '{path}'")


if __name__ == "__main__":
    results = crawl(SEED_URLS)
    save(results)
    print("\n🎉 Done! Open ato_links.txt to review the links.")
    print("   Paste the contents back to Claude for the next step.")