"""Multi-format public-source adapters for Football AI Pro.

Sources are explicitly registered per existing league through FAP_CRAWLER_SOURCES_JSON.
Supported formats: CSV, JSON, XML, RSS/Atom and HTML tables. Parsing never promotes
records into model datasets; callers must validate and quarantine them.
"""
from __future__ import annotations

import csv
import io
import json
import os

from app.leagues import LEAGUES
from app.config import settings
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any


class SourceConfigError(ValueError):
    pass


def load_source_registry() -> dict[str, list[dict[str, Any]]]:
    """Load explicit per-league source definitions; no arbitrary URL discovery."""
    raw = os.getenv("FAP_CRAWLER_SOURCES_JSON", "")
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SourceConfigError("FAP_CRAWLER_SOURCES_JSON is not valid JSON") from exc
    if not isinstance(value, dict):
        raise SourceConfigError("source registry must be an object keyed by league")
    registry: dict[str, list[dict[str, Any]]] = {}
    enabled_leagues = {key for key, cfg in LEAGUES.items() if cfg.get("dataset") and cfg.get("provider_collection_enabled") is True}
    for league, sources in value.items():
        league_key = str(league).upper()
        if league_key not in enabled_leagues:
            raise SourceConfigError(f"league {league_key} is not an enabled existing target league")
        if not isinstance(sources, list):
            raise SourceConfigError(f"sources for {league} must be a list")
        clean = []
        for source in sources:
            if not isinstance(source, dict):
                raise SourceConfigError(f"source entry for {league} must be an object")
            if not source.get("name") or not source.get("url") or source.get("format") not in {
                "csv", "json", "xml", "rss", "atom", "html"
            }:
                raise SourceConfigError(f"source for {league} requires name, url and supported format")
            if not isinstance(source.get("field_map", {}), dict):
                raise SourceConfigError(f"field_map for {league}/{source['name']} must be an object")
            clean.append(source)
        registry[league_key] = clean
    # Register the native adapter when its existing credential is present.
    # League identity and entitlement are verified by the adapter at collection time.
    if settings.api_football_api_key and settings.api_football_api_key.strip():
        native = {
            "EPL": ("Premier League", "England"),
            "EFL_CHAMPIONSHIP": ("Championship", "England"),
            "LALIGA": ("La Liga", "Spain"),
            "SERIE_A": ("Serie A", "Italy"),
            "BUNDESLIGA": ("Bundesliga", "Germany"),
            "LIGUE_1": ("Ligue 1", "France"),
            "J_LEAGUE": ("J1 League", "Japan"),
            "A_LEAGUE_MEN": ("A-League", "Australia"),
        }
        for key in enabled_leagues:
            if key in native:
                league_name, country = native[key]
                registry.setdefault(key, []).append({
                    "name": "API-Football",
                    "provider": "api_football",
                    "league_name": league_name,
                    "country": country,
                    "status": "registered_coverage_pending",
                })
    return registry


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "tr":
            self._row = []
        elif tag.lower() in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join(x for x in self._cell if x))
            self._cell = None
        elif tag.lower() == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def _xml_records(payload: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(payload)
    items = []
    for node in root.iter():
        if node.tag.split("}")[-1].lower() in {"item", "entry", "event", "match", "fixture"}:
            item = {child.tag.split("}")[-1]: (child.text or "").strip() for child in list(node)}
            if item:
                items.append(item)
    return items


def parse_source_payload(payload: bytes, content_type: str, fmt: str,
                         field_map: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Parse a registered source and map provider fields to canonical field names."""
    field_map = field_map or {}
    fmt = fmt.lower()
    if fmt == "csv":
        text = payload.decode("utf-8-sig")
        records = list(csv.DictReader(io.StringIO(text)))
    elif fmt == "json":
        obj = json.loads(payload.decode("utf-8-sig"))
        if isinstance(obj, list):
            records = obj
        elif isinstance(obj, dict):
            candidates = next((v for v in obj.values() if isinstance(v, list)), None)
            records = candidates if candidates is not None else [obj]
        else:
            records = []
    elif fmt in {"xml", "rss", "atom"}:
        records = _xml_records(payload)
    elif fmt == "html":
        parser = _TableParser()
        parser.feed(payload.decode("utf-8", errors="replace"))
        records = []
        if parser.rows:
            headers = parser.rows[0]
            records = [dict(zip(headers, row)) for row in parser.rows[1:] if len(row) == len(headers)]
    else:
        raise SourceConfigError(f"unsupported format: {fmt}")
    normalized = []
    for record in records:
        if not isinstance(record, dict):
            continue
        row = {canonical: record.get(provider) for provider, canonical in field_map.items()}
        row["_provider_fields"] = sorted(str(k) for k in record.keys())
        normalized.append(row)
    return normalized
