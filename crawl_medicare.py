"""Crawler for ATO section: Medicare And Private Health Insurance."""
from ato_crawler import run

SECTION_NAME = "Medicare And Private Health Insurance"
SEED_URL = "https://www.ato.gov.au/individuals-and-families/medicare-and-private-health-insurance"
OUTPUT_FILE = "ato_links_medicare_and_private_health_insurance.txt"

if __name__ == "__main__":
    run(SECTION_NAME, SEED_URL, OUTPUT_FILE)
