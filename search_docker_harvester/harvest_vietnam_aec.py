"""
Vietnamese Architecture, Interior Design, Renovation & Construction Harvester.
Combines:
  1) Local SearXNG JSON API search dorks (from dorks_vietnam_aec.txt)
  2) Polite pagination across Trang Vang Viet Nam public categories
Outputs deduplicated CSVs under ./output/
"""
import csv
import os
import re
import time
import urllib.parse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:8080").rstrip("/")
TARGET_COMPANIES = int(os.getenv("TARGET_COMPANIES", "1500"))
DELAY_SEC = float(os.getenv("DELAY_SEC", "1.2"))
DORKS_FILE = Path(os.getenv("DORKS_FILE", "dorks_vietnam_aec.txt"))
OUT_DIR = Path("output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; VietnamAECCostResearch/1.0)"
}
