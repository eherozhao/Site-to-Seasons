"""The supported sites and the address -> site lookup.

Two kinds of site, both resolved offline:

* The fixed table ``SITES``: the demo parcel (the Amazon Spheres block) and
  its fallback (Denny Park), pre-downloaded into data/raw/ by
  scripts/fetch_data.py.
* Looked-up sites: any address cached by ``python -m s2s.lookup`` under
  ``data/raw/sites/<key>/`` (parcel.geojson, tile.laz, site.json). The key
  is the King County PIN in Seattle and ``<city>-<PIN>`` in Austin and
  Vancouver.

``resolve(address)`` checks the fixed table, then the cache, by normalised
street address (and city when given), by the 10-digit PIN or by the key. Nothing here
touches the network; an address that is not cached raises UnsupportedAddress
with the lookup command to run.

Pick a site by config with ``S2S_SITE``: a fixed key (``denny_park``) or a
cached PIN. Runs inside Blender, so it uses only the standard library.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SITE = "spheres"
SITE_ENV = "S2S_SITE"
SITES_DIR = Path("data") / "raw" / "sites"  # repo-relative
SITE_FILE = "site.json"
DEFAULT_CITY = "seattle"
_CITIES = ("seattle", "austin", "vancouver")


class UnsupportedAddress(ValueError):
    """The address is neither a fixed site nor a cached looked-up one."""


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    address: str  # as King County's locator writes it
    pin: str  # King County parcel number (MAJOR + MINOR)
    parcel_path: str  # repo-relative
    lidar_path: str  # repo-relative
    city: str = "Seattle"
    lat: float | None = None  # parcel centroid, cached sites only
    lon: float | None = None


SITES: dict[str, Site] = {
    "spheres": Site(
        key="spheres",
        name="Amazon Spheres block",
        address="2111 7TH AVE, Seattle, WA, 98121",
        pin="0660000220",
        parcel_path="data/raw/parcel.geojson",
        lidar_path="data/raw/tile.laz",
    ),
    "denny_park": Site(
        key="denny_park",
        name="Denny Park",
        address="100 DEXTER AVE N, Seattle, WA, 98109",
        pin="1991201077",
        parcel_path="data/raw/denny_park/parcel.geojson",
        lidar_path="data/raw/denny_park/tile.laz",
    ),
}

_WORDS = {
    "avenue": "ave",
    "av": "ave",
    "street": "st",
    "boulevard": "blvd",
    "drive": "dr",
    "place": "pl",
    "road": "rd",
    "court": "ct",
    "lane": "ln",
    "terrace": "ter",
    "parkway": "pkwy",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
    "seventh": "7th",
    "washington": "wa",
    "texas": "tx",
    "british": "bc",
}
_REGIONS = {"wa", "tx", "bc", "usa", "us", "canada", "columbia"}
_PIN = re.compile(r"^\d{10}$")
_ZIP = re.compile(r"^(\d{5}(\d{4})?|[a-z]\d[a-z]|\d[a-z]\d)$")  # US ZIP or a half of a Canadian postal code


def _tokens(text: str) -> list[str]:
    return [_WORDS.get(t, t) for t in re.sub(r"[^\w\s]", " ", text.lower()).split()]


_HOUSE = re.compile(r"^(\d+)([a-z]?)$")
_DIRECTION_LETTERS = {"n", "s", "e", "w"}


def house_number(tokens: list[str]) -> tuple[str, str, list[str]]:
    """(number, letter, the rest) of a street's tokens.

    The house number is digits with an optional letter, written either way:
    "123c nw example st" and "123 c nw example st" are both ("123", "c", [nw, example,
    st]). A lone N, S, E or W after the number is the street's direction, not
    a letter ("100 e olive way"). Tokens with no leading number give
    ("", "", tokens).
    """
    m = _HOUSE.match(tokens[0]) if tokens else None
    if not m:
        return "", "", list(tokens)
    num, letter = m.groups()
    rest = list(tokens[1:])
    if not letter and len(rest) > 1 and len(rest[0]) == 1 and rest[0].isalpha() \
            and rest[0] not in _DIRECTION_LETTERS:
        letter, rest = rest[0], rest[1:]
    return num, letter, rest


def _street(tokens: list[str]) -> str:
    num, letter, rest = house_number(tokens)
    return " ".join(([num + letter] if num else []) + rest)


def _strip_state_zip(tokens: list[str]) -> list[str]:
    while tokens and (tokens[-1] in _REGIONS or _ZIP.match(tokens[-1])):
        tokens = tokens[:-1]
    return tokens


def split_address(address: str) -> tuple[str, str | None]:
    """(normalised street, normalised city or None) of a King County address.

    "2111 Seventh Avenue, Seattle WA 98121" -> ("2111 7th ave", "seattle").
    With commas the city is the second part; without, only a trailing
    "seattle" is recognised as the city.
    """
    parts = [p for p in address.split(",")]
    if len(parts) > 1:
        street = _street(_strip_state_zip(_tokens(parts[0])))
        city = " ".join(_strip_state_zip(_tokens(" ".join(parts[1:]))))
        return street, city or None
    tokens = _strip_state_zip(_tokens(address))
    if tokens and tokens[-1] in _CITIES:
        return _street(tokens[:-1]), tokens[-1]
    return _street(tokens), None


def normalize_address(address: str) -> str:
    """Lower-case street part of an address: '2111 7th ave'. A house letter
    joins its number: '123 C NW Example St' and '123C NW Example St' are both
    '123c nw example st'."""
    return split_address(address)[0]


def _matches(address: str, site: Site) -> bool:
    street, city = split_address(address)
    s_street, s_city = split_address(site.address)
    want_city = (s_city or site.city or DEFAULT_CITY).lower()
    return bool(street) and street == s_street and (city is None or city == want_city)


def sites_dir(root: str | Path | None = None) -> Path:
    return Path(REPO if root is None else root) / SITES_DIR


def load_cached_site(site_json: str | Path, root: str | Path | None = None) -> Site:
    """A Site from data/raw/sites/<PIN>/site.json."""
    path = Path(site_json)
    rec = json.loads(path.read_text())
    pin = str(rec["pin"])
    key = str(rec.get("key") or path.parent.name or pin)
    rel = SITES_DIR / path.parent.name
    files = rec.get("files") or {}
    centroid = rec.get("centroid") or {}
    return Site(
        key=key,
        name=f"{rec.get('pin_label') or 'King County parcel'} {pin}",
        address=rec["address"],
        pin=pin,
        parcel_path=str(rel / files.get("parcel", "parcel.geojson")),
        lidar_path=str(rel / files.get("lidar", "tile.laz")),
        city=rec.get("city") or "",
        lat=centroid.get("lat"),
        lon=centroid.get("lon"),
    )


def cached_sites(root: str | Path | None = None) -> list[Site]:
    """Every looked-up site under data/raw/sites/, sorted by PIN. A site.json
    that does not parse is skipped."""
    out = []
    for p in sorted(sites_dir(root).glob(f"*/{SITE_FILE}")):
        try:
            out.append(load_cached_site(p, root))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _present(s: Site, root: str | Path | None, cached: list[Site]) -> Site:
    """A fixed site, or the cached copy of the same PIN when only the lookup
    cache holds its files (s2s.lookup run instead of fetch_data.py)."""
    base = Path(REPO if root is None else root)
    if (base / s.parcel_path).is_file():
        return s
    return next((c for c in cached if c.pin == s.pin), s)


def resolve(address: str, root: str | Path | None = None) -> Site:
    """The site for ``address`` (or a 10-digit PIN): the fixed table first,
    then the lookup cache. Raises UnsupportedAddress otherwise."""
    text = address.strip()
    cached = cached_sites(root)
    if _PIN.match(text):
        for s in SITES.values():
            if s.pin == text:
                return _present(s, root, cached)
        for s in cached:
            if s.pin == text:
                return s
    elif any(s.key == text for s in cached):
        return next(s for s in cached if s.key == text)
    else:
        for s in SITES.values():
            if _matches(text, s):
                return _present(s, root, cached)
        for s in cached:
            if _matches(text, s):
                return s
    known = "; ".join(s.address for s in list(SITES.values()) + cached)
    raise UnsupportedAddress(
        f"unsupported address {address!r}: not a fixed site and not cached; look it up first (needs network):\n"
        f'  python -m s2s.lookup --address "{text}"\n'
        f"known sites: {known}"
    )


def default_site(env: Mapping[str, str] | None = None, root: str | Path | None = None) -> Site:
    """The configured site: ``S2S_SITE`` (a fixed key or a cached PIN) if set,
    else the Spheres block."""
    env = os.environ if env is None else env
    key = env.get(SITE_ENV, DEFAULT_SITE)
    if key in SITES:
        return SITES[key]
    for s in cached_sites(root):
        if key in (s.pin, s.key):
            return s
    raise UnsupportedAddress(
        f"unsupported site {key!r} in {SITE_ENV}; choose one of {sorted(SITES)} or a PIN cached by s2s.lookup"
    )
