"""Crawler for ATO section: Your Tax Return."""
from ato_crawler import run

SECTION_NAME = "Your Tax Return"
SEED_URL = "https://www.ato.gov.au/individuals-and-families/your-tax-return"
OUTPUT_FILE = "ato_links_your_tax_return.txt"

if __name__ == "__main__":
    run(SECTION_NAME, SEED_URL, OUTPUT_FILE)
