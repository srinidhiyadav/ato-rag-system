"""
Merge the 4 per-section crawler outputs into a single ato_links.txt
with the original SECTION-headered format.

Run after run_all.sh finishes (or call standalone at any time —
it works even if some sections are missing).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# (Section label, source file, seed URL)
SECTIONS = [
    (
        "Your Tax Return",
        "ato_links_your_tax_return.txt",
        "https://www.ato.gov.au/individuals-and-families/your-tax-return",
    ),
    (
        "Income Deductions Offsets And Records",
        "ato_links_income_deductions_offsets_and_records.txt",
        "https://www.ato.gov.au/individuals-and-families/income-deductions-offsets-and-records",
    ),
    (
        "Medicare And Private Health Insurance",
        "ato_links_medicare_and_private_health_insurance.txt",
        "https://www.ato.gov.au/individuals-and-families/medicare-and-private-health-insurance",
    ),
    (
        "Jobs And Employment Types",
        "ato_links_jobs_and_employment_types.txt",
        "https://www.ato.gov.au/individuals-and-families/jobs-and-employment-types",
    ),
]

OUT = "ato_links.txt"


def extract_links(path: Path) -> list[str]:
    """
    Pull just the URLs from a section file. Skips the SECTION header
    block and the trailing TOTAL/PAGES/ELAPSED footer.
    """
    links: list[str] = []
    if not path.exists():
        return links
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("="):
                continue
            if line.startswith("SECTION:") or line.startswith("Seed:"):
                continue
            if line.startswith("TOTAL") or line.startswith("PAGES") or line.startswith("ELAPSED"):
                continue
            if line.startswith("http://") or line.startswith("https://"):
                links.append(line)
    return links


def main() -> None:
    here = Path(__file__).parent
    all_links: list[str] = []
    summary: list[tuple[str, int, bool]] = []

    with (here / OUT).open("w", encoding="utf-8") as out:
        for section, fname, seed in SECTIONS:
            src = here / fname
            links = extract_links(src)
            present = src.exists()

            out.write("\n" + "=" * 60 + "\n")
            out.write(f"SECTION: {section}\n")
            out.write(f"Seed: {seed}\n")
            out.write("=" * 60 + "\n")
            for link in links:
                out.write(link + "\n")
                all_links.append(link)

            summary.append((section, len(links), present))

        # Dedupe global total (a URL could conceivably appear in two sections)
        unique_total = len(set(all_links))

        out.write("\n" + "=" * 60 + "\n")
        out.write(f"TOTAL LINKS (all sections, with dupes): {len(all_links)}\n")
        out.write(f"TOTAL UNIQUE LINKS: {unique_total}\n")
        out.write("=" * 60 + "\n")

    print(f"\nWrote {OUT}")
    print("-" * 60)
    for section, count, present in summary:
        status = " " if present else "MISSING"
        print(f"  [{status:>7}] {section:<45} {count:>6} links")
    print("-" * 60)
    print(f"  TOTAL: {len(all_links)}  (unique: {unique_total})")


if __name__ == "__main__":
    main()
