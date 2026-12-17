"""
Dataset Downloader for ScamShield
---------------------------------
Downloads public datasets with zero paid API keys:
1. UCI SMS Spam Collection -> data/raw/sms_spam_collection.csv
2. OpenPhish / URLhaus public phishing URLs -> data/raw/phishing_urls.csv
3. Tranco Top Domains -> data/tranco_top50k.txt + data/raw/benign_urls.csv

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import List, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

UCI_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]
UCI_MIRROR_CSV = (
    "https://raw.githubusercontent.com/mohitgupta-omg/"
    "Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
)

OPENPHISH_FEED = "https://openphish.com/feed.txt"
URLHAUS_FEED = "https://urlhaus.abuse.ch/downloads/text_online/"
TRANCO_ZIP_URLS = [
    "https://tranco-list.eu/top-1m.csv.zip",
    "https://tranco-list.eu/download/daily/top-1m.csv.zip",
]

TIMEOUT = 25


def _download_bytes(url: str) -> bytes:
    resp = requests.get(
        url,
        timeout=TIMEOUT,
        headers={"User-Agent": "ScamShield-Research-Downloader/1.0"},
    )
    resp.raise_for_status()
    return resp.content


def download_uci_sms() -> Path:
    out_path = RAW_DIR / "sms_spam_collection.csv"
    rows: List[Tuple[int, str]] = []

    for url in UCI_URLS:
        try:
            print(f"[1/3] Downloading UCI SMS Spam Collection from {url} ...")
            content = _download_bytes(url)
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                target_name = next(
                    (n for n in zf.namelist() if "SMSSpamCollection" in n),
                    zf.namelist()[0],
                )
                raw_text = zf.read(target_name).decode("utf-8", errors="replace")
            for line in raw_text.splitlines():
                if "\t" not in line:
                    continue
                lbl, msg = line.split("\t", 1)
                lbl_int = 1 if lbl.strip().lower() == "spam" else 0
                msg_clean = msg.strip()
                if msg_clean:
                    rows.append((lbl_int, msg_clean))
            if rows:
                break
        except Exception as exc:
            print(f"  -> Source failed ({exc}), trying fallback...")

    if not rows:
        try:
            print(f"[1/3] Trying GitHub mirror: {UCI_MIRROR_CSV} ...")
            raw_csv = _download_bytes(UCI_MIRROR_CSV).decode("latin-1", errors="replace")
            reader = csv.DictReader(io.StringIO(raw_csv))
            for r in reader:
                lbl = (r.get("v1") or "").strip().lower()
                msg = (r.get("v2") or "").strip()
                if msg:
                    rows.append((1 if lbl == "spam" else 0, msg))
        except Exception as exc:
            raise RuntimeError(f"Failed to download UCI SMS Spam Collection: {exc}") from exc

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(rows)

    spam_cnt = sum(lbl for lbl, _ in rows)
    print(f"  -> Saved {len(rows)} SMS rows ({spam_cnt} spam, {len(rows) - spam_cnt} ham) to {out_path}")
    return out_path


def download_phishing_urls(limit: int = 2000) -> Path:
    out_path = RAW_DIR / "phishing_urls.csv"
    urls: List[str] = []

    for feed_name, feed_url in [("OpenPhish", OPENPHISH_FEED), ("URLhaus", URLHAUS_FEED)]:
        try:
            print(f"[2/3] Downloading phishing URLs from {feed_name} ({feed_url}) ...")
            raw_text = _download_bytes(feed_url).decode("utf-8", errors="ignore")
            for line in raw_text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("http://", "https://")):
                    urls.append(line)
                if len(urls) >= limit:
                    break
            if len(urls) >= 300:
                break
        except Exception as exc:
            print(f"  -> {feed_name} unavailable ({exc})")

    # Deduplicate preserving order
    unique_urls = list(dict.fromkeys(urls))[:limit]
    if not unique_urls:
        raise RuntimeError(
            "Could not download public phishing URLs from OpenPhish or URLhaus. "
            "Check internet connectivity and retry."
        )

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label"])
        for u in unique_urls:
            writer.writerow([u, 1])

    print(f"  -> Saved {len(unique_urls)} phishing URLs to {out_path}")
    return out_path


def download_tranco_and_benign_urls(top_n: int = 50000, sample_urls: int = 2000) -> Path:
    tranco_txt_path = DATA_DIR / "tranco_top50k.txt"
    benign_csv_path = RAW_DIR / "benign_urls.csv"
    domains: List[str] = []

    for url in TRANCO_ZIP_URLS:
        try:
            print(f"[3/3] Downloading Tranco top domains from {url} ...")
            content = _download_bytes(url)
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    for i, raw_line in enumerate(io.TextIOWrapper(f, encoding="utf-8", errors="ignore")):
                        if "," not in raw_line:
                            continue
                        _, domain = raw_line.strip().split(",", 1)
                        domain = domain.strip().lower()
                        if domain:
                            domains.append(domain)
                        if len(domains) >= top_n:
                            break
            if domains:
                break
        except Exception as exc:
            print(f"  -> Tranco source failed ({exc}), trying next...")

    if not domains:
        print("  -> Warning: Tranco download failed; using curated trusted domain fallback.")
        domains = [
            "google.com", "youtube.com", "wikipedia.org", "amazon.in", "flipkart.com",
            "sbi.co.in", "onlinesbi.sbi", "hdfcbank.com", "icicibank.com", "axisbank.com",
            "kotak.com", "npci.org.in", "paytm.com", "phonepe.com", "irctc.co.in",
            "rbi.org.in", "uidai.gov.in", "incometax.gov.in", "cybercrime.gov.in",
            "microsoft.com", "apple.com", "github.com", "python.org", "streamlit.io",
        ]

    with tranco_txt_path.open("w", encoding="utf-8") as f:
        for d in domains:
            f.write(f"{d}\n")

    benign_paths = ["/", "/login", "/support", "/help", "/account", "/services", "/about", "/contact"]
    benign_rows = []
    for idx, d in enumerate(domains[:sample_urls]):
        path = benign_paths[idx % len(benign_paths)]
        benign_rows.append((f"https://{d}{path}", 0))

    with benign_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label"])
        writer.writerows(benign_rows)

    print(f"  -> Saved {len(domains)} Tranco domains to {tranco_txt_path}")
    print(f"  -> Saved {len(benign_rows)} benign URLs to {benign_csv_path}")
    return benign_csv_path


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_uci_sms()
    download_phishing_urls()
    download_tranco_and_benign_urls()

    synth_path = DATA_DIR / "india_synthetic_test.csv"
    if synth_path.exists():
        print(f"[OK] Verified India synthetic benchmark present at {synth_path}")
    else:
        print(f"[WARN] Missing {synth_path}. Ensure the repository data file is present.")

    print("\nAll datasets ready! Next step: python scripts/train_eval.py")


if __name__ == "__main__":
    main()
