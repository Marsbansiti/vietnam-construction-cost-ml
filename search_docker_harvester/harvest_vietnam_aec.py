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
