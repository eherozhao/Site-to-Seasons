"""Readable site titles.

A visitor reads a site by its place name when it has one ("Gas Works
Park", "Amazon Spheres"), otherwise by its street address; under that the
neighbourhood and city ("Mueller, Austin"); the parcel number is small print.

The names and neighbourhoods are curated in batch/sites.txt (offline,
reviewable); nothing here looks anything up. The ranking page
(s2s.ranking), index.json (s2s.batch) and each site's viewer.json
(s2s.viewer) all take their title from ``label``, and viewer/lib.js
``siteHeader`` applies the same rule in the page. Standard library only.
"""

from __future__ import annotations

import re

_REGION = {"seattle": ("wa",), "austin": ("tx",), "vancouver": ("bc",)}


def street(address: str, city_name: str = "") -> str:
    """``address`` without its trailing city, state or province and postcode:
    "4612 Berkman Dr, Austin" -> "4612 Berkman Dr"."""
    parts = [p.strip() for p in (address or "").split(",") if p.strip()]
    drop = {city_name.strip().lower()} | {r for rs in _REGION.values() for r in rs}
    while len(parts) > 1:
        tail = parts[-1].lower()
        if tail in drop or re.fullmatch(r"[a-z]{2}|\d{5}(-\d{4})?|[a-z]\d[a-z] ?\d[a-z]\d", tail):
            parts.pop()
        else:
            break
    return ", ".join(parts)


def place(neighbourhood: str | None, city_name: str) -> str:
    """ "Mueller, Austin", or just the city when no neighbourhood is known."""
    n = (neighbourhood or "").strip()
    return f"{n}, {city_name}" if n and n.lower() != city_name.lower() else city_name


def label(address: str, city_name: str, name: str | None = None, neighbourhood: str | None = None,
          pin: str | None = None) -> dict:
    """The title (place name, else the street address), the place line and
    the small print of one site."""
    st = street(address, city_name)
    nm = (name or "").strip()
    return {
        "title": nm or st,
        "place": place(neighbourhood, city_name),
        "street": st,
        "named": bool(nm),
        "pin": pin,
    }
