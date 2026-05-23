"""Crawler for ATO section: Jobs And Employment Types."""
from ato_crawler import run

SECTION_NAME = "Jobs And Employment Types"
SEED_URL = "https://www.ato.gov.au/individuals-and-families/jobs-and-employment-types"
OUTPUT_FILE = "ato_links_jobs_and_employment_types.txt"

if __name__ == "__main__":
    run(SECTION_NAME, SEED_URL, OUTPUT_FILE)
