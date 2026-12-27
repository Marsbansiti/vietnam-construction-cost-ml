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

TRANG_VANG_CATEGORIES = [
    ("Interior Design & Build", "https://trangvangvietnam.com/categories/131910/thiet-ke-noi-that-cong-ty-thiet-ke-va-thi-cong-noi-that.html"),
    ("Construction Companies", "https://trangvangvietnam.com/categories/319435/xay-dung-cong-ty-xay-dung.html"),
    ("Civil Construction", "https://trangvangvietnam.com/categories/92210/xay-dung-dan-dung.html"),
    ("Design Consulting", "https://trangvangvietnam.com/categories/37160/thiet-ke-xay-dung-cong-ty-tu-van-thiet-ke-xay-dung.html"),
    ("General Contractors", "https://trangvangvietnam.com/tagclass/20069160/thau-xay-dung-tong-hop.html"),
]

SKIP_DOMAINS = {
    "facebook.com", "youtube.com", "tiktok.com", "instagram.com",
    "pinterest.com", "linkedin.com", "wikipedia.org", "shopee.vn", "lazada.vn"
}


def load_dorks() -> list[str]:
    if not DORKS_FILE.exists():
        return []
    return [
        ln.strip()
        for ln in DORKS_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def harvest_searxng(dorks: list[str], domains: dict) -> None:
    session = requests.Session()
    for dork in dorks:
        for page in (1, 2, 3):
            try:
                resp = session.get(
                    f"{SEARXNG_URL}/search",
                    params={"q": dork, "format": "json", "pageno": page, "language": "vi"},
                    headers=HEADERS,
                    timeout=20,
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                if not results:
                    break
                for r in results:
                    url = r.get("url", "")
                    if not url:
                        continue
                    dom = urllib.parse.urlparse(url).netloc.lower().replace("www.", "")
                    if not dom or any(dom.endswith(s) for s in SKIP_DOMAINS):
                        continue
                    if dom not in domains:
                        domains[dom] = {
                            "domain": dom,
                            "title": (r.get("title") or "").strip()[:160],
                            "url": url,
                            "snippet": (r.get("content") or "").replace("\n", " ").strip()[:240],
                            "has_pricing_signal": "Yes" if any(k in url.lower() for k in ("bao-gia", "bang-gia", "don-gia", "cost", "pricing")) else "No",
                            "source_dork": dork,
                        }
            except Exception as exc:
                print(f"[SearXNG] warn ({dork[:40]} p{page}): {exc}")
                break
            time.sleep(DELAY_SEC)


def harvest_trang_vang(companies: dict, max_pages_per_cat: int = 20) -> None:
    session = requests.Session()
    for cat_name, base_url in TRANG_VANG_CATEGORIES:
        for page in range(1, max_pages_per_cat + 1):
            if len(companies) >= TARGET_COMPANIES:
                return
            url = base_url if page == 1 else f"{base_url}?page={page}"
            try:
                resp = session.get(url, headers=HEADERS, timeout=20)
                if resp.status_code != 200:
                    break
                soup = BeautifulSoup(resp.text, "lxml")
                links = soup.select("a[href*='/listings/']")
                added = 0
                for a in links:
                    name = re.sub(r"\s+", " ", a.get_text(strip=True))
                    href = urllib.parse.urljoin(base_url, a.get("href", ""))
                    if len(name) < 5 or "/listings/" not in href:
                        continue
                    key = name.lower()
                    if key not in companies:
                        companies[key] = {
                            "company_name": name[:160],
                            "category": cat_name,
                            "listing_url": href,
                            "source_page": url,
                        }
                        added += 1
                print(f"[TrangVang] {cat_name} p{page}: +{added} (total={len(companies)})")
                if added == 0:
                    break
            except Exception as exc:
                print(f"[TrangVang] warn ({url}): {exc}")
                break
            time.sleep(DELAY_SEC)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    domains: dict[str, dict] = {}
    companies: dict[str, dict] = {}

    dorks = load_dorks()
    print(f"Loaded {len(dorks)} search dorks. Running SearXNG discovery...")
    harvest_searxng(dorks, domains)
    write_csv(OUT_DIR / "searxng_vietnam_websites.csv", list(domains.values()))
    print(f"Saved {len(domains)} unique domains -> output/searxng_vietnam_websites.csv")

    print(f"Harvesting Trang Vang Viet Nam categories (target={TARGET_COMPANIES})...")
    harvest_trang_vang(companies)
    write_csv(OUT_DIR / "trang_vang_companies.csv", list(companies.values()))
    print(f"Saved {len(companies)} unique companies -> output/trang_vang_companies.csv")


if __name__ == "__main__":
    main()
