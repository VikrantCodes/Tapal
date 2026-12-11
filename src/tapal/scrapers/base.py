"""Shared scraper base: robots.txt, polite fetching, retries, error isolation."""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.parse
import urllib.robotparser
from abc import ABC, abstractmethod
from typing import Any

import requests

from tapal.config import REQUEST_DELAY, REQUEST_TIMEOUT, USER_AGENT

logger = logging.getLogger("tapal.scrapers")

_LAST_FETCH: float = 0.0
_ROBOTS_CACHE: dict[str, tuple[bool, urllib.robotparser.RobotFileParser | None]] = {}


def _respect_delay() -> None:
    global _LAST_FETCH
    elapsed = time.monotonic() - _LAST_FETCH
    if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)
    _LAST_FETCH = time.monotonic()


def robots_allowed(url: str) -> tuple[bool, str]:
    """Check robots.txt for url. Returns (allowed, reason).

    On 403/404 robots (server hides policy), log and allow with a note;
    on explicit Disallow, deny.
    """
    parsed = urllib.parse.urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    if robots_url in _ROBOTS_CACHE:
        cached = _ROBOTS_CACHE[robots_url]
        rp = cached[1]
        if rp is None:
            return cached[0], cached[0] and "robots unavailable (proceeding politely)" or "robots unavailable"
        ua = USER_AGENT
        allowed = rp.can_fetch(ua, url)
        return allowed, "ok" if allowed else "disallowed by robots.txt"
    try:
        resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
        if resp.status_code in (403, 404):
            _ROBOTS_CACHE[robots_url] = (True, None)
            logger.warning("robots.txt %s for %s; proceeding with polite limits", resp.status_code, parsed.netloc)
            return True, f"robots {resp.status_code} (proceeding politely)"
        resp.raise_for_status()
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.parse(resp.text.splitlines())
        _ROBOTS_CACHE[robots_url] = (True, rp)
        allowed = rp.can_fetch(USER_AGENT, url)
        return allowed, "ok" if allowed else "disallowed by robots.txt"
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not fetch robots.txt for %s: %s; proceeding", parsed.netloc, exc)
        _ROBOTS_CACHE[robots_url] = (True, None)
        return True, "robots fetch failed (proceeding politely)"


def fetch(url: str, retries: int = 3) -> requests.Response | None:
    """GET with clear UA, timeout, and exponential backoff on 429/5xx."""
    backoff = 2.0
    for attempt in range(1, retries + 1):
        try:
            _respect_delay()
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
            if resp.status_code in (429, 500, 502, 503, 504):
                logger.warning("%s %s (attempt %d/%d), backing off", resp.status_code, url, attempt, retries)
                time.sleep(backoff)
                backoff *= 2
                continue
            resp.raise_for_status()
            # requests falls back to ISO-8859-1 when a page does not declare
            # its charset, which turns curly quotes into mojibake.  These
            # sites serve UTF-8, so say so when the server does not.
            if "charset=" not in resp.headers.get("Content-Type", "").lower():
                resp.encoding = "utf-8"
            return resp
        except requests.RequestException as exc:
            logger.warning("fetch error %s (attempt %d/%d): %s", url, attempt, retries, exc)
            if attempt == retries:
                return None
            time.sleep(backoff)
            backoff *= 2
    return None


class Article(dict):
    """Article dict: title, snippet, link, source, published."""


class ScraperBase(ABC):
    def __init__(self, source_id: str, name: str, delay: float = REQUEST_DELAY):
        self.source_id = source_id
        self.name = name
        self.delay = delay

    @abstractmethod
    def parse(self, html_or_xml: str, url: str) -> list[Article]:
        ...

    def run(self, limit: int | None = None) -> list[Article]:
        """Run the scraper; one failure never raises outside this method."""
        articles: list[Article] = []
        try:
            allowed, reason = robots_allowed(self.entry_url())
            if not allowed:
                logger.info("Skipping %s: %s", self.name, reason)
                return articles
            articles = self.scrape(limit=limit)
        except Exception as exc:  # noqa: BLE001 - isolate source failures
            logger.exception("Scraper %s failed: %s", self.name, exc)
        logger.info("%s: %d articles", self.name, len(articles))
        return articles

    @abstractmethod
    def entry_url(self) -> str:
        ...

    def scrape(self, limit: int | None = None) -> list[Article]:
        return self.parse("", "")
