"""Crawler for ATO section: Income Deductions Offsets And Records."""
from ato_crawler import run

SECTION_NAME = "Income Deductions Offsets And Records"
SEED_URL = "https://www.ato.gov.au/individuals-and-families/income-deductions-offsets-and-records"
OUTPUT_FILE = "ato_links_income_deductions_offsets_and_records.txt"

if __name__ == "__main__":
    run(SECTION_NAME, SEED_URL, OUTPUT_FILE)
