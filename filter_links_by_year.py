"""
Filter a section link file by year.

Rule
----
For every URL line in the input file, extract every year-like token from the
URL and keep the line only if:
  * no year was found anywhere in the URL, OR
  * the LATEST year found is >= MIN_YEAR (default 2024).

A URL is considered to mention a year when it contains:
  * a 4-digit year between 1990 and 2099  (e.g. ".../tax-time-2023")
  * an Australian financial-year range YYYY-YY where YY = (YYYY+1) % 100
    (e.g. "2023-24", "2024-25") -> contributes both YYYY and YYYY+1
  * a full-form range YYYY-YYYY where the second year = first + 1
    (e.g. "2023-2024")

Header lines (those starting with "=" or with "SECTION:", "Seed:",
"TOTAL", "PAGES", "ELAPSED") are passed through unchanged, so the new
file still has the same readable structure.

The input file is NEVER modified. A new file is written.

Usage
-----
Interactive (no arguments):
    python filter_links_by_year.py
    -> you'll be prompted for the input file path, output path, and min-year

Non-interactive (still works):
    python filter_links_by_year.py <input.txt> [output.txt] [--min-year 2024]

If no output path is given, "<input_stem>_filtered.txt" is written
next to the input.

Examples
--------
    python filter_links_by_year.py
    python filter_links_by_year.py ato_links_your_tax_return.txt
    python filter_links_by_year.py ato_links.txt ato_links_2024plus.txt --min-year 2024
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_MIN_YEAR = 2024

# Match a 4-digit year that isn't part of a longer digit run (so "20240" or
# "12023" don't match). Limited to 1990-2099 plausibly-year tokens.
RE_YEAR_4 = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

# Match YYYY-YY (Australian financial-year shorthand, e.g. 2023-24)
RE_FY_SHORT = re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{2})(?!\d)")

# Match YYYY-YYYY (e.g. 2023-2024)
RE_FY_LONG = re.compile(r"(?<!\d)((?:19|20)\d{2})-((?:19|20)\d{2})(?!\d)")


def years_in_url(url: str) -> set[int]:
    """
    Return the set of plausibly-year integers referenced in this URL.
    Handles both standalone years and YYYY-YY / YYYY-YYYY ranges.
    """
    found: set[int] = set()

    # Financial-year shorthand: 2023-24 -> add 2023 and 2024
    for m in RE_FY_SHORT.finditer(url):
        y1 = int(m.group(1))
        y2_short = int(m.group(2))
        # Only treat as a FY range if the second part is the consecutive year.
        # This rules out things like "2023-12" (a date) or "2023-25" (random).
        if y2_short == (y1 + 1) % 100:
            found.add(y1)
            found.add(y1 + 1)

    # Full-form range: 2023-2024 -> add both
    for m in RE_FY_LONG.finditer(url):
        y1 = int(m.group(1))
        y2 = int(m.group(2))
        if y2 == y1 + 1:
            found.add(y1)
            found.add(y2)

    # Any remaining standalone 4-digit years
    for m in RE_YEAR_4.finditer(url):
        y = int(m.group(1))
        if 1990 <= y <= 2099:
            found.add(y)

    return found


# Header/footer line prefixes that should be passed through unchanged
PASSTHROUGH_PREFIXES = ("=", "SECTION:", "Seed:", "TOTAL", "PAGES", "ELAPSED")


def is_url_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("http://") or s.startswith("https://")


def is_passthrough_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True  # preserve blank lines
    return any(s.startswith(p) for p in PASSTHROUGH_PREFIXES)


def filter_file(input_path: Path, output_path: Path, min_year: int) -> dict:
    kept_urls = 0
    dropped_urls = 0
    no_year = 0
    has_recent_year = 0
    dropped_examples: list[str] = []

    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            if is_url_line(line):
                url = line.strip()
                years = years_in_url(url)
                if not years:
                    fout.write(line if line.endswith("\n") else line + "\n")
                    kept_urls += 1
                    no_year += 1
                elif max(years) >= min_year:
                    fout.write(line if line.endswith("\n") else line + "\n")
                    kept_urls += 1
                    has_recent_year += 1
                else:
                    dropped_urls += 1
                    if len(dropped_examples) < 8:
                        dropped_examples.append(
                            f"{url}  (years: {sorted(years)})"
                        )
            elif is_passthrough_line(line):
                # Keep the section header/footer scaffolding intact
                fout.write(line)
            else:
                # Unknown non-URL line — pass through to be safe
                fout.write(line)

        # Append a small filter-summary block
        fout.write("\n" + "=" * 60 + "\n")
        fout.write(f"FILTER: kept URLs with no year OR latest year >= {min_year}\n")
        fout.write(f"SOURCE: {input_path.name}\n")
        fout.write(f"KEPT URLS: {kept_urls}  (no-year: {no_year}, year>={min_year}: {has_recent_year})\n")
        fout.write(f"DROPPED URLS: {dropped_urls}\n")
        fout.write("=" * 60 + "\n")

    return {
        "kept": kept_urls,
        "dropped": dropped_urls,
        "no_year": no_year,
        "recent": has_recent_year,
        "dropped_examples": dropped_examples,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default=None,
                   help="Path to the section .txt file to filter. If omitted, you'll be prompted.")
    p.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Optional output path. Default: <input_stem>_filtered.txt next to input.",
    )
    p.add_argument(
        "--min-year",
        type=int,
        default=None,
        help=f"Drop URLs whose latest year < this value (default: {DEFAULT_MIN_YEAR})",
    )
    return p.parse_args()


def _prompt(label: str, default: str = "") -> str:
    """Read a line from stdin with an optional default shown in [brackets]."""
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{label}{suffix}: ").strip()
    except EOFError:
        # No interactive stdin — fall back to the default
        ans = ""
    return ans or default


def _resolve_input_path(raw: str) -> Path | None:
    """Strip quotes and ~, resolve. Return None if it isn't a file."""
    raw = raw.strip().strip('"').strip("'")
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    return p if p.is_file() else None


def main() -> int:
    args = parse_args()

    # ---- Resolve input path (CLI arg wins; otherwise prompt, with retries) ----
    if args.input:
        input_path = _resolve_input_path(args.input)
        if input_path is None:
            print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
            return 1
    else:
        print("ATO link filter — keeps URLs with no year, or latest year >= cutoff.")
        input_path = None
        for attempt in range(3):
            raw = _prompt("Path to input .txt file")
            if not raw:
                print("  (no path entered — try again, or Ctrl-C to quit)")
                continue
            input_path = _resolve_input_path(raw)
            if input_path is not None:
                break
            print(f"  File not found: {raw}")
        if input_path is None:
            print("ERROR: gave up after 3 attempts.", file=sys.stderr)
            return 1

    # ---- Resolve output path ----
    default_output = input_path.with_name(input_path.stem + "_filtered" + input_path.suffix)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    elif sys.stdin.isatty() and not args.input:
        # Interactive mode — let the user override the default
        raw = _prompt("Output file path", default=str(default_output))
        output_path = Path(raw).expanduser().resolve()
    else:
        output_path = default_output

    if output_path.resolve() == input_path.resolve():
        print("ERROR: output path equals input path. The script never overwrites the source.",
              file=sys.stderr)
        return 1

    # ---- Resolve min-year ----
    if args.min_year is not None:
        min_year = args.min_year
    elif sys.stdin.isatty() and not args.input:
        raw = _prompt("Minimum year to keep", default=str(DEFAULT_MIN_YEAR))
        try:
            min_year = int(raw)
        except ValueError:
            print(f"  Not a number — using default {DEFAULT_MIN_YEAR}")
            min_year = DEFAULT_MIN_YEAR
    else:
        min_year = DEFAULT_MIN_YEAR

    print()
    print(f"Filtering: {input_path.name}")
    print(f"  -> output:   {output_path.name}")
    print(f"  -> min-year: {min_year}")

    stats = filter_file(input_path, output_path, min_year)

    print("-" * 60)
    print(f"  Kept:    {stats['kept']:>6}  (no-year: {stats['no_year']}, "
          f"year>={min_year}: {stats['recent']})")
    print(f"  Dropped: {stats['dropped']:>6}")
    if stats["dropped_examples"]:
        print("  Sample dropped URLs:")
        for ex in stats["dropped_examples"]:
            print(f"    - {ex}")
    print("-" * 60)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
