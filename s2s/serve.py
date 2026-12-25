"""Generate a site live from an address, on this machine only.

    python -m s2s.serve [--port 8010]     # then open http://127.0.0.1:8010/

A small server for the ranking page and the site viewers in output/sites/,
with an address bar on the ranking page. Type an address (Seattle, Austin
or Vancouver BC, or let the geocoder decide) and the server builds the site:

1. **Fast phase, about a minute:** s2s.lookup (no network when the address is
   cached), the terrain, the footprints and streets, the growing-season sun
   (plangen's ray march) and a sun-led plan in the city's style. The site's
   viewer is staged at once with the parcel, the plan and the "Will it be too
   shady?" answer.
2. **Render phase:** s2s.pipeline in the background (renders at 16 samples /
   50%), with per-step progress. When the sun maps are ready the viewer is
   restaged with them; when the run ends the ranking is rewritten. The SDXL
   step is off here; use s2s.batch or s2s.pipeline for it.

Guard rails: one render at a time, the rest queued with their place; an
address outside the three cities is refused before any lookup, and a
geocoded match outside the city after it; a site already built is reused;
the address is checked against a short character list and never reaches a
shell, and every path is built from the resolved parcel number.

The server binds 127.0.0.1 only; there is no option to change that. It
refuses a request whose Host is not 127.0.0.1 or localhost on its own port
(DNS rebinding), a POST from another Origin, and a POST that is not
application/json (so a page on another site cannot send one without a CORS
preflight, which is never answered).

Do not run ``python -m s2s.batch`` while the server runs: both write
build/batch/state.json. Requests are kept in memory.
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from s2s import address as addr
from s2s import batch, sources

REPO = batch.REPO
HOST = "127.0.0.1"
DEFAULT_PORT = 8010
CITY_CHOICES = ("auto",) + tuple(sources.CITIES)
CITY_NAMES = "Seattle, Austin or Vancouver BC"
MAX_BODY = 4096
MAX_ADDRESS = 120
POLL_S = 2.0
LIVE_FILE = "live.json"
NOTE = "added from the address bar"
TERMINAL = ("done", "failed", "canceled", "rejected")


class Rejected(ValueError):
    """The request cannot be served; the message is safe to show. A rejection
    after the lookup may carry ``suggestions``: addresses the visitor can
    pick ({"address", "city", "use"}; ``use`` makes it a one-click "Use it")."""

    def __init__(self, message: str, suggestions=()):
        super().__init__(message)
        self.suggestions = list(suggestions)


# Every message the address bar can show, in plain English with a
# next step. No internal names (geocoder, locator, BatchError, "Not run:")
# reach the visitor; the technical detail goes to the server log, scrubbed.
CITY_LABEL = {"seattle": "Seattle", "austin": "Austin", "vancouver": "Vancouver BC"}
SERVICE = {"seattle": "King County's address service", "austin": "The City of Austin's address service",
           "vancouver": "The BC address service"}
MESSAGES = {
    "not_text": "Type the address as text, e.g. 219 2nd Ave S.",
    "control": "The address has a line break or a hidden character. Type it on one line, e.g. 219 2nd Ave S.",
    "empty": "Type an address first: the house number and street, e.g. 219 2nd Ave S.",
    "too_long": "That address is longer than {n} characters. Type just the house number and street, "
                "e.g. 219 2nd Ave S.",
    "chars": "Use only letters, digits, spaces and . , ' # & / - in the address{bad}.",
    "no_number": "Start with the house number, e.g. 219 2nd Ave S.",
    "pick_city": "Pick a city from the list: Seattle, Austin or Vancouver BC.",
    "outside": "{where} is outside the area we cover. Site to Seasons works in Seattle, Austin and "
               "Vancouver BC; pick one from the city list.",
    "mismatch": "The address says {typed}, but the city list says {picked}. Pick the city that matches from "
                "the list (Seattle, Austin or Vancouver BC), or take the city out of the address.",
    "bad_pin": "We found the address, but not a parcel we can use. Try the house number and street of "
               "another lot.",
    "no_match": "We couldn't find that address in {city}. Try the house number and street, like {example}.",
    "no_match_any": "We couldn't find that address in Seattle, Austin or Vancouver BC. Pick the city from "
                    "the list and type the house number and street, like 219 2nd Ave S.",
    "on_street": " Addresses we found on that street:",
    "near": "We found a different address, {found}. Is that the one you meant?",
    "different": "We found {found}, which isn't the address you typed. Check the house number, street name "
                 "and direction, like {example}.",
    "found_as": "Found it as {found}.",
    "down": "{service} isn't answering right now. Try again in a minute.",
    "no_parcel": "We found the address in {city}, but no single parcel holds it, so there is no lot to "
                 "design. Try the main street address of the lot.",
    "too_large": "That parcel is {area:,.0f} m², a park or campus. Site to Seasons designs gardens on lots "
                 "up to {max:,.0f} m²; try a house or a smaller lot.",
    "lookup_failed": "We couldn't look up that address just now. Try again in a minute.",
    "step_failed": "Something went wrong while {doing}. Try again in a few minutes; if it keeps happening, "
                   "try another address.",
    "no_blender": "The plan is ready, but this server can't find Blender, so the renders won't be made. "
                  "Install Blender 4.2 LTS (the README says how to point to it), then restart the server.",
    "run_failed": "We couldn't finish this site's renders. The plan is still shown; the server log says why.",
    "cancel_failed": "We couldn't cancel the run just now. Try again in a minute.",
}
DOING = {
    "lookup": "looking up the address", "terrain": "building the ground from the LiDAR",
    "context": "fetching the neighbours' buildings", "sun": "estimating the sun", "plan": "drawing the plan",
    "scene": "building the 3D scene", "submitting": "starting the renders",
    "rendering": "making the sun maps and renders", "gathering": "collecting the results",
}
# words that must never reach the visitor (tests check every message)
INTERNAL = ("geocoder", "locator", "BatchError", "LookupFailed", "Not run", "Traceback", "python -m",
            "S2S_", "Exception")


def say(key: str, **kw) -> str:
    return MESSAGES[key].format(**kw)


# ---------------------------------------------------------------- input

_ALLOWED = re.compile(r"[0-9A-Za-z .,'#&/-]+")
_HOUSE = re.compile(r"\d+[A-Za-z]?(-\d+[A-Za-z]?)?\s+\S")
_UNIT = re.compile(r"(apt|apartment|unit|suite|ste|#)\s*\S+", re.I)
_POSTAL = re.compile(r"(\d{5}(-\d{4})?|[a-z]\d[a-z] ?\d[a-z]\d)", re.I)
_CITY_WORDS = {"seattle": "seattle", "austin": "austin", "vancouver": "vancouver"}
_REGION_WORDS = {"wa": "seattle", "washington": "seattle", "tx": "austin", "texas": "austin",
                 "bc": "vancouver", "british columbia": "vancouver"}
_COUNTRY = {"usa", "us", "united states", "canada", "ca"}
_PIN = re.compile(r"[0-9]{6,12}")


def normalise(address) -> str:
    """The address with spaces collapsed, checked against a short character
    list: letters, digits, spaces and . , ' # & / -. Raises Rejected."""
    if not isinstance(address, str):
        raise Rejected(say("not_text"))
    a = unicodedata.normalize("NFKC", address)
    if any(unicodedata.category(ch).startswith("C") and ch not in " \t" for ch in a):
        raise Rejected(say("control"))
    a = re.sub(r"\s+", " ", a).strip()
    a = re.sub(r"\s*,\s*", ", ", a).strip(" ,")
    if not a:
        raise Rejected(say("empty"))
    if len(a) > MAX_ADDRESS:
        raise Rejected(say("too_long", n=MAX_ADDRESS))
    if not _ALLOWED.fullmatch(a) or ".." in a:
        bad = sorted({ch for ch in a if not _ALLOWED.fullmatch(ch)})
        shown = " ".join(ch for ch in bad if ch.isprintable() and ch != " ")[:20]
        raise Rejected(say("chars", bad=f"; remove {shown}" if shown else ""))
    if not _HOUSE.match(a):
        raise Rejected(say("no_number"))
    return a


def _outside(where: str) -> Rejected:
    return Rejected(say("outside", where=where))


def _hints(address: str) -> tuple[set[str], bool]:
    """(the cities ``address`` names, whether it names a place at all: a
    city, state, ZIP or country after the street). A unit is not a place.
    Raises Rejected for a place outside the three cities."""
    hints: set[str] = set()
    named = False
    for part in address.split(",")[1:]:
        p = part.strip().lower()
        if not p or _UNIT.fullmatch(p):
            continue
        named = True
        if p in _COUNTRY:
            continue
        p = _POSTAL.sub("", p).strip()
        words = [w for w in p.split() if w not in _COUNTRY]
        if not words:
            continue
        rest = []
        i = 0
        while i < len(words):
            two = " ".join(words[i:i + 2])
            if two in _REGION_WORDS:
                hints.add(_REGION_WORDS[two])
                i += 2
                continue
            w = words[i]
            if w in _CITY_WORDS:
                hints.add(_CITY_WORDS[w])
            elif w in _REGION_WORDS:
                hints.add(_REGION_WORDS[w])
            else:
                rest.append(w)
            i += 1
        if rest:
            raise _outside(part.strip().title())
    if len(hints) > 1:
        raise _outside(", ".join(x.strip() for x in address.split(",")[1:]))
    return hints, named


def cities_for(address: str, picked: str = "auto") -> list[str]:
    """The cities to look ``address`` up in: the picker's, or the one the
    address names, or all three in turn. Raises Rejected for a place
    outside the three cities or a picker that disagrees with the address."""
    if picked not in CITY_CHOICES:
        raise Rejected(say("pick_city"))
    hints, _ = _hints(address)
    if picked != "auto":
        if hints and hints != {picked}:
            raise Rejected(say("mismatch", typed=CITY_LABEL[hints.pop()], picked=CITY_LABEL[picked]))
        return [picked]
    return sorted(hints) if hints else list(sources.CITIES)


def check_city(city: str, matched: str, cand_city: str | None) -> None:
    """Refuse a geocoded match outside ``city`` (King County's locator also
    answers for Bellevue, Kent, ...)."""
    name = sources.city(city).name
    if cand_city and cand_city.strip().lower() != name.lower():
        raise _outside(f"{addr.street_of(matched)} is in {cand_city.title()}, not {CITY_LABEL[city]}, so it")


def safe_pin(pin) -> str:
    """A resolved parcel number, the only thing a path is built from."""
    pin = str(pin)
    if not _PIN.fullmatch(pin):
        raise Rejected(say("bad_pin"))
    return pin


# ---------------------------------------------------------------- scrubbing

def scrub(text) -> str:
    """``text`` without the project's and the user's own folder names, cut to 600 characters."""
    s = str(text).replace(str(REPO), "[project]").replace(str(Path.home()), "~")
    return s[:600]


# ---------------------------------------------------------------- requests

LABELS = {
    "waiting": "Another address is being prepared first; yours is number {position} in line.",
    "lookup": "Looking up the address and parcel…",
    "terrain": "Building the terrain from the LiDAR…",
    "context": "Fetching the neighbours' buildings and streets…",
    "sun": "Estimating the growing-season sun locally…",
    "plan": "Drawing the planting plan…",
    "scene": "Plan ready; the Blender scene is next…",
    "render_queue": "Plan ready. This machine renders one site at a time; "
                  "yours is number {position} in the queue.",
    "submitting": "Starting the renders…",
    "rendering": "making the sun maps and renders…",
    "gathering": "Collecting the results…",
    "canceling": "Canceling…",
    "done": "Done",
    "failed": "Something went wrong",
    "canceled": "Canceled",
    "rejected": "We couldn't use that address",
}
# The pipeline's steps. Stylize is off for the address bar, so its total is 0.
STEPS = (("prepare", 1), ("shade", 180), ("summarize", 1), ("render", 12), ("stylize", 0))


@dataclass
class Request:
    id: str
    address: str
    cities: list[str]
    created: float
    state: str = "waiting"
    position: int | None = None
    city: str | None = None
    pin: str | None = None
    key: str | None = None  # state.json entry
    viewer: str | None = None
    site: dict = field(default_factory=dict)
    progress: dict = field(default_factory=lambda: {k: {"done": 0, "total": n} for k, n in STEPS})
    run_state: str | None = None
    run_id: str | None = None  # never leaves the server
    outputs: int = 0
    partial: bool = False
    garden: bool | None = None
    lot: dict | None = None  # s2s.viewpoint.assess, before the renders
    reused: bool = False
    error: str | None = None
    suggestions: list = field(default_factory=list)  # Addresses to pick after a miss
    notice: str | None = None  # "Found it as 123 C NW EXAMPLE ST."
    timings: dict = field(default_factory=dict)
    marks: dict = field(default_factory=dict)
    cancel_wanted: bool = False

    @property
    def label(self) -> str:
        base = LABELS.get(self.state, self.state).format(position=self.position or 1)
        if self.state == "rendering":
            p = self.progress
            base = "Plan ready; making the sun maps and renders… " + ", ".join(
                f"{k} {p[k]['done']}/{p[k]['total']}" for k, _ in STEPS if p.get(k, {}).get("total"))
        if self.state == "done" and self.reused:
            base = "Already built; showing the existing site"
        elif self.state == "done" and self.garden is False:
            base = f"Done. {batch.NO_GARDEN}; the parcel's sun is still shown."
        if self.error and self.state in ("failed", "rejected"):
            base = self.error
        return base

    def public(self) -> dict:
        """What the browser may see: no run ID and no paths."""
        return {
            "id": self.id, "address": self.address, "city": self.city, "state": self.state, "label": self.label,
            "position": self.position, "viewer": self.viewer, "site": dict(self.site),
            "progress": {k: dict(v) for k, v in self.progress.items()}, "runState": self.run_state,
            "outputs": self.outputs, "garden": self.garden, "lot": public_lot(self.lot),
            "reused": self.reused, "error": self.error,
            "suggestions": [dict(x) for x in self.suggestions], "notice": self.notice,
            "timings": dict(self.timings), "created": self.created,
            "cancelable": self.state in ("waiting", "lookup", "terrain", "context", "sun", "plan", "scene",
                                         "render_queue", "submitting", "rendering"),
        }


LOT_KEYS = ("verdict", "badge", "reason", "viewClear", "plantableM2", "plantableShare", "areaM2", "cameraMode",
            "levelNearWallShare", "levelPlantingShare", "thresholds")


def public_lot(lot: dict | None) -> dict | None:
    """The lot verdict the browser sees: only the known fields
    (verdict, badge, reason and the numbers behind them)."""
    if not lot:
        return None
    return {k: lot.get(k) for k in LOT_KEYS}


# ---------------------------------------------------------------- engine


class Engine:
    """The requests, a fast-phase queue and a render queue (one run at a time).

    ``fast_once`` and ``render_once`` each do one step and return whether
    there was work; ``start`` runs them on two threads. ``prep`` and
    ``renderer`` are LocalPrep and LocalRenderer unless given (tests pass fakes).
    """

    def __init__(self, root: str | Path = REPO, prep=None, renderer=None, clock=time.time, log=None,
                 poll_s: float = POLL_S):
        self.root = Path(root)
        self.prep = prep or LocalPrep(self.root)
        self.renderer = renderer or LocalRenderer(self.root)
        self.clock = clock
        self.log = log or (lambda msg: print(scrub(msg), file=sys.stderr, flush=True))
        self.poll_s = poll_s
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.requests: dict[str, Request] = {}
        self.fast_q: deque[str] = deque()
        self.render_q: deque[str] = deque()
        self.current: str | None = None
        self.state = batch.load_state(self.root)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # -- bookkeeping

    def get(self, rid: str) -> Request:
        with self.lock:
            return self.requests[rid]

    def _save(self) -> None:
        with self.lock:
            batch.save_state(self.state, self.root)

    def _positions(self) -> None:
        for r in self.requests.values():
            if r.state not in ("waiting", "render_queue"):
                r.position = None
        for i, rid in enumerate(self.fast_q, 1):
            self.requests[rid].position = i
        for i, rid in enumerate(self.render_q, 1):
            self.requests[rid].position = i

    def _set(self, r: Request, state: str, live: bool = True) -> None:
        with self.lock:
            r.state = state
            self._positions()
            if live:
                self._write_live(r)
            for rid in list(self.fast_q) + list(self.render_q):
                if rid != r.id:
                    self._write_live(self.requests[rid])

    def _write_live(self, r: Request) -> None:
        """live.json beside the site's viewer: the banner the viewer polls."""
        if not (r.city and r.pin) or r.reused:
            return
        out = batch.site_paths(r.city, r.pin, self.root).out
        if not out.is_dir():
            return
        doc = r.public()
        doc["cancel"] = f"../../api/requests/{r.id}/cancel"
        tmp = out / (LIVE_FILE + ".tmp")
        try:
            tmp.write_text(json.dumps(doc, indent=1) + "\n")
            tmp.replace(out / LIVE_FILE)
        except OSError as exc:
            self.log(f"live.json for {r.id}: {exc}")

    def _mark(self, r: Request, name: str) -> None:
        r.marks[name] = self.clock()

    def _took(self, r: Request, name: str, since: str) -> None:
        if since in r.marks:
            r.timings[name] = round(self.clock() - r.marks[since], 1)

    def status(self) -> dict:
        with self.lock:
            cur = self.requests.get(self.current) if self.current else None
            recent = sorted(self.requests.values(), key=lambda r: -r.created)[:20]
            return {
                "current": cur.public() if cur else None,
                "preparing": [self.requests[i].public() for i in self.fast_q],
                "queue": [self.requests[i].public() for i in self.render_q],
                "recent": [r.public() for r in recent],
                "renderer": "ready" if self.renderer.ready() is None else "no blender",
                "cities": [{"key": c.key, "name": c.name} for c in sources.CITIES.values()],
            }

    # -- reuse

    def _existing(self, address: str, cities: list[str], pin: str | None = None) -> dict | None:
        from s2s.site import normalize_address

        street = normalize_address(address)
        for e in self.state["sites"].values():
            if e.get("city") not in cities or not e.get("pin"):
                continue
            if pin is not None:
                if str(e["pin"]) != pin:
                    continue
            elif normalize_address(e.get("address") or "") != street:
                continue
            last = (e.get("runs") or [{}])[-1].get("status")
            if last and last not in batch.TERMINAL:
                continue  # a run cut short when the server stopped: start again
            if (e.get("finished") or e.get("status") == "no_garden") and self._staged(e):
                return e
        return None

    def _staged(self, e: dict) -> bool:
        """Whether the site's viewer is in output/sites. A site `batch stage --sites` left out
        (moved to build/batch/unlisted/, never served) is new for the address bar: the fast phase runs."""
        try:
            pin = safe_pin(e["pin"])
        except Rejected:
            return False
        return (batch.site_paths(e["city"], pin, self.root).out / "index.html").is_file()

    def _reuse(self, r: Request, e: dict) -> None:
        r.city, r.pin, r.reused = e["city"], safe_pin(e["pin"]), True
        out = batch.site_paths(r.city, r.pin, self.root).out
        r.viewer = f"{r.city}/{r.pin}/index.html" if (out / "index.html").is_file() else None
        r.site = {"city": r.city, "pin": r.pin, "dir": f"{r.city}/{r.pin}", "title": batch.site_label(e)["title"]}
        r.garden = batch.has_garden(e)
        last = (e.get("runs") or [{}])[-1].get("status")
        r.run_state = last
        self._set(r, "done" if not last or last in batch.TERMINAL else "rendering", live=False)

    # -- API

    def submit(self, address, city="auto") -> Request:
        """Queue ``address``. The city list is the source of the city: when
        the address names none, the picked city is appended."""
        if not isinstance(city, str):
            raise Rejected(say("pick_city"))
        a = normalise(address)
        picked = city.strip().lower() or "auto"
        cities = cities_for(a, picked)
        if picked != "auto":
            a = addr.with_city(a, picked, _hints(a)[1])
            if len(a) > MAX_ADDRESS:
                raise Rejected(say("too_long", n=MAX_ADDRESS))
        from s2s.site import normalize_address

        street = normalize_address(a)
        with self.lock:
            for r in self.requests.values():
                if r.state not in TERMINAL and normalize_address(r.address) == street and \
                        (set(r.cities) & set(cities)):
                    return r
            r = Request(secrets.token_hex(6), a, cities, self.clock())
            self.requests[r.id] = r
            e = self._existing(a, cities)
            if e is not None:
                self._reuse(r, e)
                return r
            self.fast_q.append(r.id)
            self._set(r, "waiting", live=False)
            self.wake.notify_all()
            return r

    def cancel(self, rid: str) -> Request:
        """Cancel a request of this server: leave a queue, stop the fast
        phase between steps, or stop the running pipeline."""
        with self.lock:
            r = self.requests[rid]  # KeyError: not ours
            if r.state in TERMINAL or r.state == "canceling":
                return r
            if rid in self.fast_q or rid in self.render_q:
                (self.fast_q if rid in self.fast_q else self.render_q).remove(rid)
                self._set(r, "canceled")
                self._entry_status(r, "canceled")
                return r
            if not (rid == self.current and r.run_id):
                r.cancel_wanted = True  # the running step finishes, then the request stops
                return r
            job = r.run_id
        try:
            self.renderer.cancel(job)
        except Exception as exc:  # noqa: BLE001 - say why, keep polling
            self.log(f"request {r.id}: cancel: {scrub(f'{type(exc).__name__}: {exc}')}")
            r.error = say("cancel_failed")
            return r
        self._set(r, "canceling")
        return r

    def _entry_status(self, r: Request, status: str) -> None:
        if r.key and r.key in self.state["sites"]:
            self.state["sites"][r.key]["status"] = status
            self._save()

    # -- fast phase

    def fast_once(self) -> bool:
        with self.lock:
            if not self.fast_q:
                return False
            rid = self.fast_q.popleft()
            r = self.requests[rid]
        try:
            self._fast(r)
        except Rejected as exc:
            r.error = scrub(exc)
            r.suggestions = list(exc.suggestions)
            self._set(r, "rejected")
        except _Canceled:
            self._set(r, "canceled")
        except Exception as exc:  # noqa: BLE001 - the request fails, the server keeps going
            self.log(f"request {r.id} failed in {r.state}: {scrub(f'{type(exc).__name__}: {exc}')}")
            r.error = say("step_failed", doing=DOING.get(r.state, "building the site"))
            self._set(r, "failed")
            self._entry_status(r, "error")
        return True

    def _assess(self, r: Request, e: dict, st) -> None:
        """The lot verdict (s2s.viewpoint.assess) into the request,
        live.json and the state entry; a failure only loses the notice."""
        fn = getattr(self.prep, "assess", None)
        if fn is None:
            return
        try:
            r.lot = public_lot(fn(e, st))
        except Exception as exc:  # noqa: BLE001 - the notice is a hint; the site still builds
            self.log(f"assess {r.id}: {scrub(exc)}")
            return
        e["lot"] = r.lot
        self._write_live(r)

    def _step(self, r: Request, state: str) -> None:
        if r.cancel_wanted:
            raise _Canceled()
        self._set(r, state)

    def _fast(self, r: Request) -> None:
        self._mark(r, "start")
        self._step(r, "lookup")
        res = self.prep.resolve(r.address, r.cities)
        city, st = res[0], res[1]
        found_as = res[2] if len(res) > 2 else None
        if found_as:
            r.notice = say("found_as", found=found_as)
        form = res[3] if len(res) > 3 else r.address  # the form the lookup found
        pin = safe_pin(st.pin)
        with self.lock:
            e = self._existing(r.address, [city], pin)
            if e is not None:
                self._reuse(r, e)
                return
            for o in self.requests.values():
                if o is not r and o.pin == pin and o.city == city and o.state not in TERMINAL:
                    r.viewer, r.site, r.city, r.pin, r.reused = o.viewer, dict(o.site), city, pin, True
                    self._set(r, "done", live=False)
                    return
            r.city, r.pin = city, pin
            old = self.state["sites"].get(batch.SiteLine(city, form).id) or {}
            # A site the batch named (Waterfall Garden Park) keeps its name and neighbourhood
            line = batch.SiteLine(city, form, old.get("note") or NOTE, old.get("line") or 0, old.get("name") or "",
                                  old.get("neighbourhood") or "")
            e = batch._entry(self.state, line)
            r.key = line.id
            e.update(status="preparing", reason=None)
            if e.get("finished") and not self._staged(e):
                e["finished"] = False  # Its outputs are not in output/sites
        self.prep.describe(e, city, st)
        e["pin"] = pin
        r.site = {"city": city, "pin": pin, "dir": f"{city}/{pin}", "title": batch.site_label(e)["title"]}
        self._save()
        self._took(r, "lookup", "start")
        self._step(r, "terrain")
        self.prep.terrain(e, st)
        self._step(r, "context")
        try:
            self.prep.context(e, st)
        except Exception as exc:  # noqa: BLE001 - the LiDAR surface stands in, as in the batch
            self.log(f"no footprints for {r.id}: {scrub(exc)}")
        self._step(r, "sun")
        r.garden = bool(self.prep.sun(e, st))
        self._assess(r, e, st)
        if not r.garden:
            e.update(status="no_garden", reason=batch.NO_GARDEN)
            self._save()
            self.prep.stage(e)
            r.viewer = f"{city}/{pin}/index.html"
            self.prep.index(self.state)
            self._took(r, "fast", "start")
            self._took(r, "total", "start")
            self._set(r, "done")
            return
        self._step(r, "plan")
        self.prep.plan(e, st)
        self._assess(r, e, st)  # with the plan's camera: the notice shows before the renders
        self._save()
        self.prep.stage(e)
        r.viewer = f"{city}/{pin}/index.html"
        self._took(r, "fast", "start")
        self._mark(r, "scene_start")
        self._step(r, "scene")
        self.prep.scene(e, st)
        e.update(status="prepared", reason=None)
        self._save()
        self._took(r, "scene", "scene_start")
        with self.lock:
            if r.cancel_wanted:
                raise _Canceled()
            self.render_q.append(r.id)
            self._set(r, "render_queue")
            self.wake.notify_all()

    # -- render phase

    def render_once(self) -> bool:
        """Start the next queued run when none is running, else poll the
        running one. Returns whether a run is going or was started."""
        with self.lock:
            rid = self.current
            if rid is None:
                if not self.render_q:
                    return False
                rid = self.render_q.popleft()
                self.current = rid
                self._positions()
            r = self.requests[rid]
        try:
            if r.run_id is None:
                self._submit(r)
            else:
                self._poll(r)
        except Rejected as exc:
            r.error = scrub(exc)
            self._finish(r, "failed")
        except Exception as exc:  # noqa: BLE001
            self.log(f"request {r.id} failed in {r.state}: {scrub(f'{type(exc).__name__}: {exc}')}")
            r.error = say("step_failed", doing=DOING.get(r.state, "making the renders"))
            self._finish(r, "failed")
        return True

    def _submit(self, r: Request) -> None:
        why = self.renderer.ready()
        if why:
            self.log(f"request {r.id}: {why}")
            raise Rejected(say("no_blender"))
        self._mark(r, "render_start")
        self._set(r, "submitting")
        e = self.state["sites"][r.key]
        r.run_id = self.renderer.submit(e)
        self._save()
        r.run_state = "RUNNING"
        self._set(r, "rendering")
        self._poll(r)

    def _poll(self, r: Request) -> None:
        p = self.renderer.progress(r.run_id)
        status = p["status"]
        for k, total in STEPS:
            s = (p.get("steps") or {}).get(k) or {}
            r.progress[k] = {"done": int(s.get("done", 0)), "total": int(s.get("total") or total)}
        r.run_state = status
        e = self.state["sites"][r.key]
        if e.get("runs"):
            e["runs"][-1].update(status=status)
        summ = r.progress["summarize"]
        if not r.partial and summ["total"] and summ["done"] >= summ["total"] and status not in batch.TERMINAL:
            r.partial = True  # the sun maps are in: show them before the renders finish
            self._took(r, "sun_maps", "render_start")
            self.prep.stage(e)
            r.outputs += 1
        if status not in batch.TERMINAL:
            self._set(r, "canceling" if r.state == "canceling" else "rendering")
            return
        self._took(r, "render", "render_start")
        if status == "SUCCEEDED":
            self._set(r, "gathering")
            self.prep.stage(e)
            e.update(status="succeeded", finished=True)
            r.outputs += 1
            self._save()
            self.prep.index(self.state)
            self._took(r, "total", "start")
            self._finish(r, "done")
        else:
            e["status"] = status.lower()
            self._save()
            if status != "CANCELED":
                self.log(f"request {r.id}: the run ended {status}: {scrub(p.get('error') or '')}")
                r.error = say("run_failed")
            self._finish(r, "canceled" if status == "CANCELED" else "failed")

    def _finish(self, r: Request, state: str) -> None:
        with self.lock:
            if self.current == r.id:
                self.current = None
            self._set(r, state)
            self.wake.notify_all()

    # -- threads

    def start(self) -> None:
        def fast_loop():
            while not self._stop.is_set():
                if not self.fast_once():
                    with self.lock:
                        self.wake.wait(1.0)

        def render_loop():
            while not self._stop.is_set():
                busy = self.render_once()
                with self.lock:
                    self.wake.wait(self.poll_s if busy and self.current else 1.0)

        for fn in (fast_loop, render_loop):
            t = threading.Thread(target=fn, daemon=True, name=fn.__name__)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        with self.lock:
            self.wake.notify_all()


class _Canceled(Exception):
    pass


# ---------------------------------------------------------------- the real steps


class LocalPrep:
    """The fast phase with the batch's own steps (s2s.batch, plangen, terrain).

    ``look``, ``write`` and ``candidates`` default to s2s.lookup's lookup,
    write_site and candidates (network); tests pass fakes.
    """

    MAX_SUGGESTIONS = 3

    def __init__(self, root: Path = REPO, log=None, look=None, write=None, candidates=None):
        self.root = Path(root)
        self.log = log or (lambda m: print(scrub(m), file=sys.stderr, flush=True))
        self._sun = {}
        self._look, self._write, self._candidates = look, write, candidates

    def _lookup_fns(self):
        from s2s import lookup

        raw = self._look or lookup.lookup

        def look(a, min_score, city):
            r = raw(a, min_score, city)
            check_city(city, r.candidate.address, r.candidate.city)
            return r

        return look, self._write or lookup.write_site, self._candidates or lookup.candidates

    def resolve(self, address: str, cities: list[str]):
        """(city, site, found_as, form) for ``address``: the first city whose
        lookup finds it, as typed or, on a miss, in the forms of
        s2s.address.retry_forms (the unit letter on the house number, then
        the unit dropped). ``found_as`` names the street found when a
        rewritten form was used. Every form passes normalise() again and the
        batch's same_street() check. Raises Rejected in plain English, with
        suggestions when the lookup found something close."""
        from s2s import lookup

        look, write, _ = self._lookup_fns()
        misses = []  # (city, form, exception)
        for c in cities:
            forms = [(address, None)] + [(normalise(f), how) for f, how in addr.retry_forms(address)]
            for form, how in forms:
                try:
                    st = batch.resolve_site(batch.SiteLine(c, form), self.root, look, write)
                except Rejected:
                    raise
                except (lookup.LowScore, batch.DifferentStreet, lookup.HttpError) as exc:
                    self.log(f"lookup {c} {form!r}: {type(exc).__name__}: {scrub(exc)}")
                    misses.append((c, form, exc))
                    if isinstance(exc, lookup.HttpError):
                        break  # the service is down: no point trying the other forms
                    continue
                except lookup.NoParcel as exc:
                    self.log(f"lookup {c} {form!r}: NoParcel: {scrub(exc)}")
                    raise Rejected(say("no_parcel", city=CITY_LABEL[c])) from None
                except batch.TooLarge as exc:
                    raise Rejected(say("too_large", area=exc.area_m2, max=batch.MAX_AREA_M2)) from None
                except (lookup.LookupFailed, batch.BatchError) as exc:
                    self.log(f"lookup {c} {form!r}: {type(exc).__name__}: {scrub(exc)}")
                    raise Rejected(say("lookup_failed")) from None
                found_as = addr.street_of(st.address) if how else None
                return c, st, found_as, form
        raise self._miss(address, cities, misses)

    def _miss(self, address: str, cities: list[str], misses: list) -> Rejected:
        """The plain-English rejection for an address no form found: a near
        match to confirm ("Use it"), another street, the service down, or no
        match with up to three addresses found on the same street."""
        from s2s import lookup

        first = [(c, f, e) for c, f, e in misses if f == address]
        for c, f, e in first:
            if isinstance(e, batch.DifferentStreet):
                found = addr.street_of(e.matched)
                if batch.near_street(f, e.matched):
                    return Rejected(say("near", found=found), [{"address": found, "city": c, "use": True}])
                return Rejected(say("different", found=found, example=addr.EXAMPLES[c]),
                                [{"address": found, "city": c, "use": False}])
        down = [c for c, f, e in misses if isinstance(e, lookup.HttpError)]
        if down and len(down) == len(cities):
            return Rejected(say("down", service=SERVICE[down[0]]))
        if len(cities) > 1:
            return Rejected(say("no_match_any"))
        c = cities[0]
        sugg = self.nearby(address, c, [e for _, _, e in misses])
        msg = say("no_match", city=CITY_LABEL[c], example=addr.EXAMPLES[c])
        if sugg:
            msg += MESSAGES["on_street"]
        return Rejected(msg, [{"address": a, "city": c, "use": True} for a in sugg])

    def nearby(self, address: str, city: str, errors=()) -> list[str]:
        """Up to MAX_SUGGESTIONS addresses on the same street as ``address``:
        the service's own low-score candidates first, then probes of the same
        number with a letter (A-D, when it has none) and of the numbers 2 and
        4 either side (at most 8 lookups). Each must reach the city's score
        and pass same_street() for the probe it answered."""
        from s2s import lookup

        _, _, candidates = self._lookup_fns()
        src = sources.city(city)
        base, _ = addr.split_unit(address)
        num, letter, name, dirs, _ = batch.street_parts(base)
        out: list[str] = []

        def add(a: str) -> None:
            s = addr.street_of(a)
            if s and s not in out and len(out) < self.MAX_SUGGESTIONS:
                out.append(s)

        def on_street(a: str) -> bool:
            _, _, n2, d2, _ = batch.street_parts(a)
            return n2 == name and d2 == dirs

        def ok_city(cand) -> bool:
            return not cand.city or cand.city.strip().lower() == src.name.lower()

        for e in errors:
            for cand in getattr(e, "candidates", None) or []:
                if on_street(cand.address) and batch.street_parts(cand.address)[0] and ok_city(cand):
                    add(cand.address)
        parts = base.split(", ")
        m = re.match(r"(\d+)([A-Za-z]?)\s+(.+)", parts[0])
        if not (num and m):
            return out
        street = m.group(3)
        if letter and not m.group(2):  # "123 C NW Example St": the letter is the street's first word
            street = street.split(" ", 1)[1]
        tail = ", ".join(parts[1:])
        probes = []
        if not letter:
            probes += [f"{num} {ch} {street}" for ch in "ABCD"]
        n = int(num)
        probes += [f"{k} {street}" for k in (n - 2, n + 2, n - 4, n + 4) if k > 0]
        for p in probes:
            if len(out) >= self.MAX_SUGGESTIONS:
                break
            q = f"{p}, {tail}" if tail else p
            try:
                cands = candidates(q, city)
            except lookup.LookupFailed as exc:
                self.log(f"nearby {city} {q!r}: {scrub(exc)}")
                break
            for cand in cands[:1]:
                if cand.score >= src.min_score and batch.same_street(q, cand.address) and ok_city(cand):
                    add(cand.address)
        return out

    def _paths(self, e):
        return batch.site_paths(e["city"], safe_pin(e["pin"]), self.root)

    def describe(self, e, city, st):
        from s2s.parcel import load_parcel

        src = sources.city(city)
        parcel_path = self.root / st.parcel_path
        parcel = load_parcel(parcel_path)
        if parcel.area_m2 > batch.MAX_AREA_M2:
            raise Rejected(say("too_large", area=parcel.area_m2, max=batch.MAX_AREA_M2))
        rec_path = parcel_path.parent / "site.json"
        rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        paths = batch.site_paths(city, safe_pin(st.pin), self.root)
        e.update(key=st.key, pin=st.pin, matched=st.address, style=src.style, crs=parcel.crs,
                 timezone=src.timezone, area_m2=round(parcel.area_m2, 1), cityName=src.name,
                 lat=st.lat or (rec.get("centroid") or {}).get("lat"),
                 lon=st.lon or (rec.get("centroid") or {}).get("lon"), dir=paths.rel)

    def terrain(self, e, st):
        from s2s import terrain

        paths = self._paths(e)
        site_json = (self.root / st.parcel_path).parent / "site.json"
        if not (paths.terrain / "dem_occluders.tif").is_file():
            terrain.build_terrain(self.root / st.parcel_path, self.root / st.lidar_path, paths.terrain,
                                  site=terrain.site_tags(site_json if site_json.is_file() else None))

    def context(self, e, st):
        parcel_path = self.root / st.parcel_path
        if not batch.context_paths(parcel_path)["context"].is_file():
            batch.fetch_context(parcel_path, e["city"], self.log)

    def sun(self, e, st) -> bool:
        from s2s import plangen
        from s2s.parcel import load_parcel

        parcel = load_parcel(self.root / st.parcel_path)
        sun = plangen.growing_sun(self._paths(e).terrain, batch.YEAR)
        self._sun[e["pin"]] = sun
        e["plantable_m2"] = round(plangen.plantable_m2(parcel, sun), 1)
        e["localSun"] = plangen.parcel_sun(parcel, sun)
        return batch.has_garden(e)

    def plan(self, e, st):
        from s2s import plangen

        paths = self._paths(e)
        if not paths.plan.is_file():
            plan = plangen.generate(paths.terrain, self.root / st.parcel_path, e["style"], paths.plan, batch.YEAR,
                                    sun=self._sun.get(e["pin"]))
            e["plantable_m2"] = round(plan.plantable_m2, 1)
            e["zoneShares"] = plan.zone_shares

    def assess(self, e, st) -> dict:
        """s2s.viewpoint.assess on the site as built so far."""
        return batch.lot_verdict(e, self.root, self.root / st.parcel_path)

    def stage(self, e):
        batch.stage_viewer(e, self.root)

    def scene(self, e, st):
        """Nothing to do here: the pipeline's prepare step builds site.blend
        from the plan this fast phase drew."""
        return None

    def index(self, state):
        sites_file = self.root / "batch" / "sites.txt"
        order = [s.id for s in batch.read_sites(sites_file)] if sites_file.is_file() else None
        batch.write_index(state, self.root, order)


class LocalRenderer:
    """Runs s2s.pipeline for one site in a background thread."""

    def __init__(self, root: Path = REPO, run=None):
        self.root = Path(root)
        self._run = run
        self._runs: dict[str, dict] = {}

    def ready(self) -> str | None:
        import shutil

        from s2s import pipeline

        return None if shutil.which(pipeline.blender_exe()) else "Blender not found (set S2S_BLENDER)"

    def submit(self, e) -> str:
        from s2s import pipeline

        rid = secrets.token_hex(8)
        rec = {"status": "RUNNING", "steps": {}, "error": None, "cancel": threading.Event()}
        self._runs[rid] = rec
        e["runs"].append({"status": "RUNNING"})
        entry, paths = e["runs"][-1], batch.site_paths(e["city"], safe_pin(e["pin"]), self.root)
        parcel = batch.parcel_dir(e, self.root)

        def progress(step: str, done: int, total: int) -> None:
            rec["steps"][step] = {"done": done, "total": total}

        def work() -> None:
            try:
                r = (self._run or pipeline.run_site)(
                    paths.terrain, parcel, e["city"], paths.out, plan=paths.plan, year=batch.YEAR,
                    on_progress=progress, cancel=rec["cancel"], log=lambda *_: None)
                entry.update(steps=r.get("steps") or {}, seconds=r.get("seconds") or {})
                rec["status"] = "SUCCEEDED"
            except pipeline.Canceled:
                rec["status"] = "CANCELED"
            except Exception as exc:  # noqa: BLE001 - reported by progress()
                rec.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")

        threading.Thread(target=work, daemon=True, name="render").start()
        return rid

    def progress(self, run_id) -> dict:
        r = self._runs[run_id]
        return {"status": r["status"], "steps": {k: dict(v) for k, v in r["steps"].items()}, "error": r["error"]}

    def cancel(self, run_id) -> None:
        self._runs[run_id]["cancel"].set()


# ---------------------------------------------------------------- HTTP

_RID = re.compile(r"/api/requests/([0-9a-f]{12})(/cancel)?")


class Handler(SimpleHTTPRequestHandler):
    engine: Engine = None  # set by make_server
    port: int = 0

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(scrub(f"{self.address_string()} {fmt % args}") + "\n")

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.path.startswith("/api/") or self.path.endswith(LIVE_FILE):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _hosts(self) -> set[str]:
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "") in self._hosts()

    def _json(self, code: int, doc: dict) -> None:
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._json(403, {"error": "this server answers only http://127.0.0.1 and http://localhost"})
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            return self._json(200, self.engine.status())
        m = _RID.fullmatch(path)
        if m and not m.group(2):
            try:
                return self._json(200, self.engine.get(m.group(1)).public())
            except KeyError:
                return self._json(404, {"error": "no such request"})
        if path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        return super().do_GET()

    def do_HEAD(self) -> None:
        if not self._host_ok():
            return self._json(403, {"error": "forbidden"})
        return super().do_HEAD()

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._json(403, {"error": "this server answers only http://127.0.0.1 and http://localhost"})
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}" for h in self._hosts()}:
            return self._json(403, {"error": "requests from another site are refused"})
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"error": "bad Content-Length"})
        if n > MAX_BODY or n < 0:
            return self._json(413, {"error": f"the request is larger than {MAX_BODY} bytes"})
        raw = self.rfile.read(n)
        try:
            doc = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._json(400, {"error": "the request is not JSON"})
        if not isinstance(doc, dict):
            return self._json(400, {"error": "the request must be a JSON object"})
        path = self.path.split("?", 1)[0]
        if path == "/api/generate":
            if "address" not in doc:
                return self._json(400, {"error": "missing address"})
            try:
                r = self.engine.submit(doc.get("address"), doc.get("city") or "auto")
            except Rejected as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200 if r.state in TERMINAL else 202, r.public())
        m = _RID.fullmatch(path)
        if m and m.group(2):
            try:
                return self._json(200, self.engine.cancel(m.group(1)).public())
            except KeyError:
                return self._json(404, {"error": "not a request of this server"})
        return self._json(404, {"error": "not found"})


def make_server(engine: Engine, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """The API and output/sites/ on 127.0.0.1 only."""
    sites = engine.root / batch.OUTPUT_SITES
    sites.mkdir(parents=True, exist_ok=True)
    handler = type("BoundHandler", (Handler,), {"engine": engine})

    def factory(*a, **kw):
        return handler(*a, directory=str(sites), **kw)

    return ThreadingHTTPServer((HOST, port), factory)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Serve the ranking page with an address bar on 127.0.0.1.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    engine = Engine(REPO)
    if not (REPO / batch.OUTPUT_SITES / "ranking" / "index.html").is_file():
        engine.prep.index(engine.state)
    why = engine.renderer.ready()
    if why:
        print(f"warning: {why}; the fast phase still runs", file=sys.stderr)
    server = make_server(engine, a.port)
    engine.start()
    print(f"serving {REPO / batch.OUTPUT_SITES} on http://{HOST}:{a.port}/ (Ctrl-C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
