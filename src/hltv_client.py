"""Polite HLTV fetcher: local cache, rate limiting, robots.txt check, and a hard stop when blocked.
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser

import requests

BASE = "https://www.hltv.org"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DELAY_SECONDS = 4.0
JITTER_SECONDS = 2.0
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) cs441-course-project",
    "Accept-Language": "en-US,en;q=0.9",
}


class BlockedError(RuntimeError):
    """Raised when HLTV refuses or challenges a request. Do not retry aggressively."""


class HLTVClient:
    def __init__(self, delay: float = DELAY_SECONDS, jitter: float = JITTER_SECONDS):
        self.delay = delay
        self.jitter = jitter
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last_request = 0.0
        self.n_network = 0
        self.n_cached = 0
        self.robots = RobotFileParser()
        self.robots.parse(self._get_network(f"{BASE}/robots.txt").splitlines())

    @staticmethod
    def cache_path(path: str) -> Path:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", path.strip("/")) or "index"
        return RAW_DIR / f"{name[:180]}.html"

    def _get_network(self, url: str) -> str:
        wait = self._last_request + self.delay + random.uniform(0, self.jitter) - time.time()
        if wait > 0:
            time.sleep(wait)
        resp = self.session.get(url, timeout=30)
        self._last_request = time.time()
        self.n_network += 1
        if resp.status_code in (403, 429, 503) or resp.headers.get("cf-mitigated"):
            raise BlockedError(f"{resp.status_code} for {url}; stopping.")
        resp.raise_for_status()
        return resp.text

    def get(self, path: str, refresh: bool = False) -> str:
        """Fetch a site path such as '/results?event=1234', using the cache when possible."""
        cp = self.cache_path(path)
        if cp.exists() and not refresh:
            self.n_cached += 1
            return cp.read_text(encoding="utf-8")
        url = BASE + path
        if not self.robots.can_fetch(HEADERS["User-Agent"], url):
            raise PermissionError(f"robots.txt disallows {url}")
        html = self._get_network(url)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        cp.write_text(html, encoding="utf-8")
        return html
