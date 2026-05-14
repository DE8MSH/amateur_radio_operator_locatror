#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extrahiert Funkamateure mit Adresse in Bremen/Bremerhaven aus der BNetzA-Rufzeichenliste
und erzeugt daraus CSV + GPX.

Installation:
    python3 -m pip install pypdf geopy tqdm

Beispiel:
    python3 bremen_afu_to_gpx.py rufzeichenliste_afu.pdf --out bremen_afu.gpx --csv bremen_afu.csv

Hinweis: Nominatim/OpenStreetMap bitte fair nutzen: Rate-Limit ist standardmäßig 1.1s.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    print("Fehlendes Paket: pypdf. Installiere mit: python3 -m pip install pypdf", file=sys.stderr)
    raise SystemExit(2)

try:
    from geopy.geocoders import Nominatim
except ImportError:  # pragma: no cover
    print("Fehlendes Paket: geopy. Installiere mit: python3 -m pip install geopy", file=sys.stderr)
    raise SystemExit(2)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x  # type: ignore


CALL_START_RE = re.compile(
    # deutsche Rufzeichen in der Liste, gefolgt von Komma; bewusst breit gefasst
    r"(?=(?P<call>D[A-Z0-9]{2,11})\s*,\s*(?:(?P<class>[A-Z])\s*,\s*)?)"
)

ENTRY_HEAD_RE = re.compile(
    r"^(?P<call>D[A-Z0-9]{2,11})\s*,\s*(?:(?P<class>[A-Z])\s*,\s*)?(?P<body>.*)$",
    re.DOTALL,
)

# Nur Land Bremen: Stadt Bremen und Stadt Bremerhaven.
# Du kannst die Liste per --cities erweitern.
ADDRESS_RE_TEMPLATE = r"(?P<street>[A-ZÄÖÜa-zäöüß0-9][^;,\n]*?)\s*,\s*(?P<postcode>\d{{5}})\s+(?P<city>{cities})(?=\b|\s|,|;|$)"


@dataclass
class HamEntry:
    call: str
    license_class: str
    name: str
    street: str
    postcode: str
    city: str
    address: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    geocode_display_name: str = ""
    geocode_status: str = "pending"


def normalize_text(text: str) -> str:
    """Macht PDF-Extraktion regex-freundlich."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufffe", "-")  # in manchen Extraktionen steht dieses Zeichen an Bindestrichstellen
    text = text.replace("\u00ad", "")    # soft hyphen
    text = text.replace("\r", "\n")

    # Seitenkopf/-nummern entfernen; nicht kritisch, aber reduziert Störungen.
    text = re.sub(r"\bSeite\s+\d+\b", " ", text)
    text = re.sub(r"\n+", "\n", text)

    # Zeilenumbrüche innerhalb von Einträgen zu Leerzeichen machen.
    # Dadurch werden z.B. "Lübberstedter Str.\n9" wieder suchbar.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def read_pdf_text(pdf_path: Path, first_page: int = 1, last_page: Optional[int] = None) -> str:
    reader = PdfReader(str(pdf_path))
    if last_page is None:
        last_page = len(reader.pages)
    # first_page/last_page sind 1-basiert für CLI-Nutzer.
    start = max(first_page - 1, 0)
    stop = min(last_page, len(reader.pages))
    parts: list[str] = []
    for page in tqdm(reader.pages[start:stop], desc="PDF lesen"):
        parts.append(page.extract_text() or "")
    return normalize_text("\n".join(parts))


def split_entries(text: str) -> Iterable[str]:
    matches = list(CALL_START_RE.finditer(text))
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip(" ,;\n\t")
        if chunk:
            yield chunk


def parse_entries(text: str, cities: list[str]) -> tuple[list[HamEntry], list[dict[str, str]]]:
    city_pattern = "|".join(re.escape(c) for c in cities)
    address_re = re.compile(ADDRESS_RE_TEMPLATE.format(cities=city_pattern), re.IGNORECASE)

    found: list[HamEntry] = []
    skipped: list[dict[str, str]] = []

    for raw in split_entries(text):
        head = ENTRY_HEAD_RE.match(raw)
        if not head:
            continue

        call = head.group("call").strip()
        license_class = (head.group("class") or "").strip()
        body = head.group("body").strip()

        if ";" not in body:
            skipped.append({"call": call, "reason": "keine Adresse im Eintrag", "raw": raw[:300]})
            continue

        name_part, addr_part = body.split(";", 1)
        name = re.sub(r"\s+", " ", name_part).strip(" ,;")

        matches = list(address_re.finditer(addr_part))
        if not matches:
            # Nicht Bremen/Bremerhaven oder nicht parsbar.
            continue

        for am in matches:
            street = re.sub(r"\s+", " ", am.group("street")).strip(" ,;")
            postcode = am.group("postcode")
            # Schreibweise aus --cities normalisieren, nicht aus Regex-Case übernehmen.
            city_raw = am.group("city")
            city = next((c for c in cities if c.lower() == city_raw.lower()), city_raw)
            address = f"{street}, {postcode} {city}, Deutschland"
            found.append(
                HamEntry(
                    call=call,
                    license_class=license_class,
                    name=name,
                    street=street,
                    postcode=postcode,
                    city=city,
                    address=address,
                )
            )

    # Duplikate entfernen: gleiches Rufzeichen + gleiche Adresse.
    unique: dict[tuple[str, str], HamEntry] = {}
    for e in found:
        unique[(e.call, e.address.lower())] = e
    return list(unique.values()), skipped


def load_cache(path: Path) -> dict[str, dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path: Path, cache: dict[str, dict]) -> None:
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def geocode_entries(
    entries: list[HamEntry],
    cache_path: Path,
    user_agent: str,
    rate_limit: float,
) -> None:
    geolocator = Nominatim(user_agent=user_agent, timeout=20)
    cache = load_cache(cache_path)

    for e in tqdm(entries, desc="Geocoding"):
        key = e.address
        if key in cache:
            c = cache[key]
            e.lat = c.get("lat")
            e.lon = c.get("lon")
            e.geocode_display_name = c.get("display_name", "")
            e.geocode_status = c.get("status", "cached")
            continue

        try:
            location = geolocator.geocode(key, country_codes="de", exactly_one=True)
        except Exception as ex:  # Netzwerk/API-Fehler: protokollieren und weiter
            e.geocode_status = f"error: {ex}"
            cache[key] = {"lat": None, "lon": None, "display_name": "", "status": e.geocode_status}
            save_cache(cache_path, cache)
            time.sleep(rate_limit)
            continue

        if location:
            e.lat = float(location.latitude)
            e.lon = float(location.longitude)
            e.geocode_display_name = location.address
            e.geocode_status = "ok"
        else:
            e.geocode_status = "not_found"

        cache[key] = {
            "lat": e.lat,
            "lon": e.lon,
            "display_name": e.geocode_display_name,
            "status": e.geocode_status,
        }
        save_cache(cache_path, cache)
        time.sleep(rate_limit)


def write_csv(entries: list[HamEntry], path: Path) -> None:
    fieldnames = list(asdict(entries[0]).keys()) if entries else [
        "call", "license_class", "name", "street", "postcode", "city", "address",
        "lat", "lon", "geocode_display_name", "geocode_status",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in entries:
            w.writerow(asdict(e))


def write_skipped(skipped: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["call", "reason", "raw"])
        w.writeheader()
        for row in skipped:
            w.writerow(row)


def write_gpx(entries: list[HamEntry], path: Path) -> None:
    gpx = ET.Element(
        "gpx",
        version="1.1",
        creator="bremen_afu_to_gpx.py",
        xmlns="http://www.topografix.com/GPX/1/1",
    )

    for e in entries:
        if e.lat is None or e.lon is None:
            continue
        wpt = ET.SubElement(gpx, "wpt", lat=f"{e.lat:.8f}", lon=f"{e.lon:.8f}")
        ET.SubElement(wpt, "name").text = e.call
        desc_parts = [
            f"Rufzeichen: {e.call}",
            f"Klasse: {e.license_class or '-'}",
            f"Name: {e.name}",
            f"Adresse: {e.address}",
        ]
        if e.geocode_display_name:
            desc_parts.append(f"Geocoding: {e.geocode_display_name}")
        ET.SubElement(wpt, "desc").text = " | ".join(desc_parts)

    ET.indent(gpx, space="  ")  # Python >= 3.9
    tree = ET.ElementTree(gpx)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extrahiert Bremer/Bremerhavener Amateurfunkrufzeichen aus einem PDF und erzeugt GPX."
    )
    ap.add_argument("pdf", type=Path, help="Pfad zur Rufzeichenliste als PDF")
    ap.add_argument("--out", type=Path, default=Path("bremen_afu.gpx"), help="GPX-Ausgabedatei")
    ap.add_argument("--csv", type=Path, default=Path("bremen_afu.csv"), help="CSV-Ausgabedatei")
    ap.add_argument("--skipped", type=Path, default=Path("bremen_afu_ohne_adresse.csv"), help="Protokoll für Einträge ohne Adresse")
    ap.add_argument("--cache", type=Path, default=Path("geocode_cache.json"), help="Geocoding-Cache als JSON")
    ap.add_argument("--cities", nargs="+", default=["Bremen", "Bremerhaven"], help="Orte, die als Bremer Treffer gelten")
    ap.add_argument("--first-page", type=int, default=1, help="erste PDF-Seite, 1-basiert")
    ap.add_argument("--last-page", type=int, default=None, help="letzte PDF-Seite, 1-basiert")
    ap.add_argument("--rate-limit", type=float, default=1.1, help="Sekunden Pause zwischen Nominatim-Anfragen")
    ap.add_argument("--user-agent", default="bremen-afu-gpx/1.0 (private use)", help="User-Agent für Nominatim")
    ap.add_argument("--no-geocode", action="store_true", help="nur extrahieren/CSV schreiben, keine GPX-Koordinaten holen")
    args = ap.parse_args()

    if not args.pdf.exists():
        print(f"PDF nicht gefunden: {args.pdf}", file=sys.stderr)
        return 2

    text = read_pdf_text(args.pdf, first_page=args.first_page, last_page=args.last_page)
    entries, skipped = parse_entries(text, cities=args.cities)

    print(f"Gefundene Bremer/Bremerhavener Adress-Treffer: {len(entries)}")
    print(f"Einträge ohne Adresse protokolliert: {len(skipped)}")

    if not args.no_geocode:
        geocode_entries(entries, args.cache, args.user_agent, args.rate_limit)

    write_csv(entries, args.csv)
    write_skipped(skipped, args.skipped)
    write_gpx(entries, args.out)

    ok = sum(1 for e in entries if e.lat is not None and e.lon is not None)
    failed = len(entries) - ok
    print(f"CSV geschrieben: {args.csv}")
    print(f"GPX geschrieben: {args.out} ({ok} Wegpunkte, {failed} ohne Koordinaten)")
    print(f"Cache: {args.cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
