# Dockerized Search Dorker & Company Harvester (Vietnam AEC)

Scales the verified datasets in the parent folder past **1,000–5,000+ Vietnamese architecture, interior design, renovation, and construction companies**.

## What it does
1. Launches a local **SearXNG** metasearch engine (`searxng/searxng:latest`) with JSON output enabled.
2. Runs all **45+ curated Vietnamese & English search dorks** in `dorks_vietnam_aec.txt`.
3. Politely paginates **Trang Vàng Việt Nam** public categories (`131910` interior design, `319435` construction, `92210` civil construction, `37160` design consulting, `20069160` general contractors — 3,600+ listed contractors).
4. Saves deduplicated UTF-8-BOM CSVs (Excel-safe for Vietnamese diacritics) under `./output/`.

## Quick Start
```bash
cd search_docker_harvester
# Replace secret_key in searxng_settings.yml with a random string first
docker compose up --build
```

Outputs:
- `output/searxng_vietnam_websites.csv`
- `output/trang_vang_companies.csv`

> Note: Respect site rate limits (`DELAY_SEC=1.2` default) and terms of service. Check `TARGET_COMPANIES` in `docker-compose.yml` to adjust scale.
