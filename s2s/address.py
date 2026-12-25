"""The address bar's address format. Standard library only.

The pattern a visitor types is ``<house number>[letter] <street name and
type>``; the city comes from the city list, so it is not typed (a typed city,
state or ZIP is still accepted). Unit and apartment numbers are left out: a
townhouse letter goes after the house number (``123C NW Example St`` or
``123 C NW Example St``).

This module holds the text shown to the visitor (pattern, hint, one example
per city) and the two rewrites s2s.serve tries when the lookup misses an
address with a unit: the unit letter moved onto the house number, then the
unit dropped. The page's own checks while typing are in s2s/address_bar.js.
"""

from __future__ import annotations

import re

PATTERN = "<house number>[letter] <street name and type>"
EXAMPLES = {"seattle": "219 2nd Ave S", "austin": "4612 Berkman Dr", "vancouver": "1100 Melville St"}
LETTER_EXAMPLE = "123C NW Example St"
HINT = ("House number and street, e.g. 219 2nd Ave S. No unit numbers; put a townhouse letter after "
        "the number: 123C NW Example St.")
HELP = [
    "Type the house number and the street: " + PATTERN + ".",
    "The city comes from the city list, so you don't need to type it. \"Any of the three\" uses a city typed "
    "in the address, or tries Seattle, Austin, then Vancouver BC.",
    "In Seattle include the direction (NW, NE, S…) and the street type (St, Ave…).",
    "Leave out apartment and unit numbers. For a townhouse with a letter, put the letter after the house "
    "number: 123C NW Example St (123 C NW Example St works too).",
    "Use only letters, digits, spaces and . , ' # & / -",
]
CITY_SUFFIX = {"seattle": "Seattle", "austin": "Austin", "vancouver": "Vancouver"}

_UNIT_WORDS = r"(?:unit|apt|apartment|suite|ste)\.?"
_UNIT_PART = re.compile(rf"(?:{_UNIT_WORDS}\s*#?\s*|#\s*)([0-9a-z][0-9a-z-]*)", re.I)
_UNIT_TAIL = re.compile(rf"(.*?\S)\s+(?:{_UNIT_WORDS}\s*#?\s*|#\s*)([0-9a-z][0-9a-z-]*)", re.I)
_UNIT_HASH = re.compile(r"(.*?\S)\s*#\s*([0-9a-z][0-9a-z-]*)", re.I)
_NUMBER = re.compile(r"(\d+)([a-z]?)\s+(.+)", re.I)


def split_unit(address: str) -> tuple[str, str | None]:
    """(``address`` without its unit, the unit or None), for an address as
    s2s.serve.normalise writes it (parts joined by ", ").

    "123 NW Example St, Unit C, Seattle" -> ("123 NW Example St, Seattle", "C");
    "219 2nd Ave S Apt 2" -> ("219 2nd Ave S", "2"); "123 NW Example St #C" too.
    """
    parts = address.split(", ")
    for i, p in enumerate(parts[1:], 1):
        m = _UNIT_PART.fullmatch(p.strip())
        if m:
            return ", ".join(parts[:i] + parts[i + 1:]), m.group(1)
    m = _UNIT_TAIL.fullmatch(parts[0]) or _UNIT_HASH.fullmatch(parts[0])
    if m and _NUMBER.fullmatch(m.group(1)):
        return ", ".join([m.group(1)] + parts[1:]), m.group(2)
    return address, None


def letter_form(address: str) -> str | None:
    """``address`` with a one-letter unit moved onto the house number:
    "123 NW Example St, Unit C" -> "123C NW Example St". None when the unit is not
    one letter or the house number already has one."""
    rest, unit = split_unit(address)
    if not unit or len(unit) != 1 or not unit.isalpha():
        return None
    parts = rest.split(", ")
    m = _NUMBER.fullmatch(parts[0])
    if not m or m.group(2):
        return None
    return ", ".join([f"{m.group(1)}{unit.upper()} {m.group(3)}"] + parts[1:])


def retry_forms(address: str) -> list[tuple[str, str]]:
    """The other forms to look ``address`` up by, in order, when it misses:
    (form, "letter") with the unit letter on the house number, then
    (form, "no unit") with the unit dropped. Empty without a unit."""
    rest, unit = split_unit(address)
    if not unit:
        return []
    out = []
    lf = letter_form(address)
    if lf:
        out.append((lf, "letter"))
    out.append((rest, "no unit"))
    return out


def with_city(address: str, city: str, named: bool) -> str:
    """``address`` with the picked city appended when it names none."""
    if named or city not in CITY_SUFFIX:
        return address
    return f"{address}, {CITY_SUFFIX[city]}"


def street_of(matched: str) -> str:
    """The street part of a geocoder answer: "123 C NW EXAMPLE ST"."""
    return matched.split(",")[0].strip()
