"""Run Site to Seasons on many parcels in Seattle, Austin and Vancouver BC.

    python -m s2s.batch prepare            # lookups, terrain, footprints, sun-led plans
    python -m s2s.batch run                # prepare, then the pipeline for every site without a result
        [--stylize] [--samples 16] [--percent 50] [--workers N]
    python -m s2s.batch index              # output/sites/index.json and the ranking page
    python -m s2s.batch stage              # restage every finished site's viewer and the shared pages
    python -m s2s.batch reset --only ...   # clear sites for a rebuild (plan, scene, outputs aside)

``batch/sites.txt`` lists the sites, one ``city | address | name |
neighbourhood [| note]`` a line: ``name`` is the place name people know the
site by (a park, landmark or well-known building), empty when it has none;
the title is then the street address (s2s.labels). Shorter
``city | address [| note]`` lines also read. For each site the batch

1. looks the address up with the city's services (s2s.sources), or finds
   it already cached under data/raw/ (no network then), and drops it with
   the reason when it does not resolve, the geocoder answers a different
   street, or the parcel is a park or campus (over MAX_AREA_M2);
2. builds the terrain and draws a sun-led plan in the city's style with
   s2s.plangen, in ``build/sites/<city>/<PIN>/``;
3. runs s2s.pipeline with its outputs in ``output/sites/<city>/<PIN>/`` and
   stages the site's own viewer there; and
4. writes ``output/sites/index.json`` and the ranking page.

The plan needs the site's real sun before the renders, so the growing-season
(April-September) sun is computed first (about 5 s a site). Progress is kept
in ``build/batch/state.json`` (git-ignored), so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from s2s import sources

REPO = Path(__file__).resolve().parents[1]
SITES_FILE = REPO / "batch" / "sites.txt"
STATE_FILE = Path("build") / "batch" / "state.json"  # repo-relative
BUILD_SITES = Path("build") / "sites"
OUTPUT_SITES = Path("output") / "sites"
MAX_AREA_M2 = 20000.0  # larger parcels are parks or campuses, not garden lots
# A parcel with less plantable ground than this is "mostly building":
# no plan and no render; its sun is still shown. Named in batch/sites.txt.
GARDEN_MIN_M2 = 20.0
GARDEN_MIN_SHARE = 0.05  # of the parcel's area
NO_GARDEN = "Mostly building — no garden to design"
RENDER = {"RenderSamples": 16, "RenderPercent": 50}
YEAR = 2026
TERMINAL = ("SUCCEEDED", "FAILED", "CANCELED")


class BatchError(RuntimeError):
    pass


# --- the site list ----------------------------------------------------------------

@dataclass(frozen=True)
class SiteLine:
    city: str
    address: str
    note: str = ""
    line: int = 0
    name: str = ""
    neighbourhood: str = ""

    @property
    def id(self) -> str:
        return f"{self.city}|{self.address}"


def read_sites(path: str | Path = SITES_FILE) -> list[SiteLine]:
    """``city | address | name | neighbourhood [| note]`` lines, or The batch's
    ``city | address [| note]``; # comments and blank lines skipped."""
    out, seen = [], set()
    for n, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or not parts[1]:
            raise BatchError(f"{path}:{n}: expected 'city | address | name | neighbourhood [| note]', got {raw!r}")
        if len(parts) > 5:
            raise BatchError(f"{path}:{n}: more than 5 columns: {raw!r}")
        city = sources.city(parts[0]).key
        if len(parts) >= 4:
            s = SiteLine(city, parts[1], parts[4] if len(parts) > 4 else "", n, parts[2], parts[3])
        else:
            s = SiteLine(city, parts[1], parts[2] if len(parts) > 2 else "", n)
        if s.id in seen:
            raise BatchError(f"{path}:{n}: {s.address} is listed twice")
        seen.add(s.id)
        out.append(s)
    return out


# --- layout -----------------------------------------------------------------------

@dataclass(frozen=True)
class SitePaths:
    city: str
    pin: str
    root: Path

    @property
    def rel(self) -> str:
        return f"{self.city}/{self.pin}"

    @property
    def build(self) -> Path:
        return self.root / BUILD_SITES / self.city / self.pin

    @property
    def terrain(self) -> Path:
        return self.build / "terrain"

    @property
    def plan(self) -> Path:
        return self.build / "plan.geojson"

    @property
    def scene(self) -> Path:
        return self.build / "site.blend"

    @property
    def out(self) -> Path:
        return self.root / OUTPUT_SITES / self.city / self.pin



def site_paths(city: str, pin: str, root: str | Path = REPO) -> SitePaths:
    return SitePaths(sources.city(city).key, str(pin), Path(root))


# --- state ------------------------------------------------------------------------

def load_state(root: str | Path = REPO) -> dict:
    p = Path(root) / STATE_FILE
    return json.loads(p.read_text()) if p.is_file() else {"sites": {}}


def listed(state: dict, sites: list[SiteLine]) -> dict:
    """The state with only the sites of ``sites`` (a --sites list such as
    batch/sites.txt), for index and stage; ``state`` is unchanged."""
    ids = {s.id for s in sites}
    return {**state, "sites": {k: e for k, e in state["sites"].items() if k in ids}}


def save_state(state: dict, root: str | Path = REPO, retries: int = 5, sleep=time.sleep) -> Path:
    """Write state.json atomically (a temporary file, then rename), retrying
    a few times: one failed write on a flaky filesystem (OSError) must not stop a long batch."""
    p = Path(root) / STATE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state, indent=1, sort_keys=True) + "\n"
    tmp = p.with_suffix(".json.tmp")
    for attempt in range(retries):
        try:
            tmp.write_text(text)
            tmp.replace(p)
            return p
        except OSError:
            if attempt == retries - 1:
                raise
            sleep(2 ** attempt)
    return p


def _entry(state: dict, s: SiteLine) -> dict:
    e = state["sites"].setdefault(s.id, {})
    e.update(city=s.city, address=s.address, note=s.note, line=s.line, name=s.name, neighbourhood=s.neighbourhood)
    e.setdefault("runs", [])
    return e


def refresh_labels(state: dict, sites: list[SiteLine]) -> int:
    """Copy each listed site's name, neighbourhood and note into its state
    entry (only sites already in the state; nothing is looked up or run).
    Returns how many entries were touched."""
    n = 0
    for s in sites:
        e = state["sites"].get(s.id)
        if e is not None:
            e.update(note=s.note, line=s.line, name=s.name, neighbourhood=s.neighbourhood)
            n += 1
    return n


def has_garden(e: dict) -> bool:
    """False when the parcel's plantable ground is under GARDEN_MIN_M2 or under
    GARDEN_MIN_SHARE of the parcel; True when it is more, or not measured yet."""
    p, a = e.get("plantable_m2"), e.get("area_m2")
    if p is None:
        return True
    return not (p < GARDEN_MIN_M2 or (a and p < GARDEN_MIN_SHARE * a))


def site_label(e: dict) -> dict:
    """The title, place line and PIN of a state entry (s2s.labels)."""
    from s2s import labels

    return labels.label(e["address"], sources.city(e["city"]).name, e.get("name"), e.get("neighbourhood"),
                        e.get("pin"))


# --- prepare: lookup, terrain, plan, scene -----------------------------------------------

_SUFFIX = {"st", "ave", "blvd", "dr", "pl", "rd", "ct", "ln", "ter", "pkwy", "way", "cres", "hwy", "loop", "cir"}
_DIRS = {"n", "s", "e", "w", "ne", "nw", "se", "sw"}


def street_parts(address: str) -> tuple:
    """(house number, house letter, street name, directions, street types) of
    the street part of ``address``: "123C NW Example St" and "123 C NW EXAMPLE ST"
    are both ("123", "c", ("example",), {nw}, {st})."""
    from s2s.site import _tokens, house_number

    num, letter, rest = house_number(_tokens(address.split(",")[0]))
    return (num, letter, tuple(w for w in rest if w not in _SUFFIX and w not in _DIRS),
            frozenset(w for w in rest if w in _DIRS), frozenset(w for w in rest if w in _SUFFIX))


def same_street(query: str, matched: str) -> bool:
    """Whether the geocoder answered the street that was asked for: the same
    house number and letter (123C and 123 C are the same; 123, 123B and 123C
    are not), street name and direction (N, E, ...), and the same street type
    (Ave, St, ...) when both name one. King County's locator answers
    "2511 Nob Hill Ave N" with "NOB HILL PL N" and "2201 Westlake Ave N" with
    the downtown "WESTLAKE AVE", both above its score threshold."""
    qn, ql, qname, qdir, qsuf = street_parts(query)
    mn, ml, mname, mdir, msuf = street_parts(matched)
    return (qn == mn and ql == ml and qname == mname and qdir == mdir
            and (not qsuf or not msuf or qsuf == msuf))


def near_street(query: str, matched: str) -> bool:
    """Whether ``matched`` is the asked-for house with only its letter or its
    street type different: the address bar offers it as "Is that
    the one you meant?". A different number, name or direction is not near."""
    qn, _, qname, qdir, _ = street_parts(query)
    mn, _, mname, mdir, _ = street_parts(matched)
    return bool(qn) and qn == mn and qname == mname and qdir == mdir and not same_street(query, matched)


class DifferentStreet(BatchError):
    """The geocoder's best match is another street; ``matched`` is its answer."""

    def __init__(self, matched: str):
        super().__init__(f"the geocoder answered a different street: {matched}")
        self.matched = matched


class TooLarge(BatchError):
    """The parcel is a park or campus, over MAX_AREA_M2."""

    def __init__(self, pin: str, area_m2: float):
        super().__init__(f"parcel {pin} is {area_m2:,.0f} m2, a park or campus (over {MAX_AREA_M2:,.0f} m2)")
        self.pin, self.area_m2 = pin, area_m2


def resolve_site(s: SiteLine, root: Path, look=None, write=None):
    """The cached Site for ``s``, looking it up (network) when it is not
    cached yet, or is a fixed site whose files were never downloaded. Raises lookup.LookupFailed or BatchError with the reason to
    drop it."""
    from s2s import lookup, site

    try:
        found = site.resolve(s.address, root=root)
        if (found.city or "seattle").lower() == s.city and (root / found.parcel_path).is_file():
            return found
    except site.UnsupportedAddress:
        pass
    look = look or lookup.lookup
    write = write or lookup.write_site
    r = look(s.address, None, s.city)
    if not same_street(s.address, r.candidate.address):
        raise DifferentStreet(r.candidate.address)
    from shapely.geometry import shape

    from s2s import crs

    u = crs.unit_m(r.source.crs)
    area = shape(r.parcel.feature["geometry"]).area * u * u
    if area > MAX_AREA_M2:
        raise TooLarge(r.pin, area)
    site_json = write(r, root)
    return site.load_cached_site(site_json, root)


def context_paths(parcel_path: Path) -> dict[str, Path]:
    """The neighbourhood files files next to a site's parcel.geojson (s2s.footprints)."""
    from s2s import footprints

    d = Path(parcel_path).parent
    return {"buildings": d / footprints.BUILDINGS_FILE, "streets": d / footprints.STREETS_FILE,
            "context": d / footprints.CONTEXT_FILE}


def fetch_context(parcel_path: Path, city: str, log=print) -> None:
    """Fetch the footprints and streets of a site once (network)."""
    import json as _json

    from s2s import footprints
    from s2s.parcel import load_parcel

    doc = _json.loads(Path(parcel_path).read_text())
    geom = doc["features"][0]["geometry"]
    footprints.write_context(Path(parcel_path).parent, geom, load_parcel(parcel_path).crs, city, log=log)


def scene_args(root: Path, terrain: Path, parcel_path: Path, plan: Path, scene_out: Path) -> list[str]:
    """scene.py's arguments; with the neighbourhood files files the neighbours are drawn
    as buildings, trees and streets."""
    args = ["-P", str(root / "s2s" / "scene.py"), "--", "--dem", str(terrain / "dem.tif"),
            "--dsm", str(terrain / "dsm.tif"), "--occluders", str(terrain / "dsm_occluders.tif"),
            "--parcel", str(parcel_path), "--plan", str(plan),
            "--categories", str(root / "plants" / "categories.yaml"), "--out", str(scene_out)]
    ctx = context_paths(parcel_path)
    if ctx["buildings"].is_file() and (terrain / "dem_occluders.tif").is_file():
        args += ["--dem-occluders", str(terrain / "dem_occluders.tif"), "--buildings", str(ctx["buildings"])]
        if ctx["streets"].is_file():
            args += ["--streets", str(ctx["streets"])]
    return args


def prepare_site(s: SiteLine, state: dict, root: Path = REPO, log=print, look=None,
                 write=None, context=fetch_context) -> dict:
    """Lookup, terrain, footprints and plan for one site; records the outcome.
    The pipeline's prepare step builds the Blender scene."""
    from s2s import plangen, terrain
    from s2s.parcel import load_parcel

    e = _entry(state, s)
    if e.get("status") not in (None, "dropped", "error"):
        done = site_paths(s.city, e["pin"], root) if e.get("pin") else None
        if done and done.plan.is_file():
            return e
    try:
        st = resolve_site(s, root, look, write)
    except Exception as exc:  # noqa: BLE001 - lookup or BatchError: drop the site, say why
        e.update(status="dropped", reason=f"{type(exc).__name__}: {exc}")
        log(f"drop {s.city} {s.address}: {e['reason']}")
        return e
    src = sources.city(s.city)
    parcel_path = root / st.parcel_path
    site_json = parcel_path.parent / "site.json"
    parcel = load_parcel(parcel_path)
    if parcel.area_m2 > MAX_AREA_M2:
        e.update(status="dropped", reason=f"parcel {st.pin} is {parcel.area_m2:,.0f} m2, a park or campus")
        return e
    paths = site_paths(s.city, st.pin, root)
    rec = json.loads(site_json.read_text()) if site_json.is_file() else {}
    e.update(key=st.key, pin=st.pin, matched=st.address, style=src.style, crs=parcel.crs, timezone=src.timezone,
             area_m2=round(parcel.area_m2, 1), cityName=src.name, lat=st.lat or (rec.get("centroid") or {}).get("lat"),
             lon=st.lon or (rec.get("centroid") or {}).get("lon"), dir=paths.rel, parcel=str(st.parcel_path))
    try:
        if not (paths.terrain / "dem_occluders.tif").is_file():  # The neighbourhood files; the rest is unchanged
            terrain.build_terrain(parcel_path, root / st.lidar_path, paths.terrain,
                                  site=terrain.site_tags(site_json if site_json.is_file() else None))
        if not context_paths(parcel_path)["context"].is_file():
            try:
                context(parcel_path, s.city, log)
            except Exception as exc:  # noqa: BLE001 - render the LiDAR surface as before
                log(f"  no footprints for {s.city} {s.address}: {exc}")
        if not paths.plan.is_file():
            sun = plangen.growing_sun(paths.terrain, YEAR)
            e["plantable_m2"] = round(plangen.plantable_m2(parcel, sun), 1)
            if not has_garden(e):
                e.update(status="no_garden", reason=NO_GARDEN, localSun=plangen.parcel_sun(parcel, sun))
                e["lot"] = _safe_lot(e, root, parcel_path, log)
                log(f"no garden {s.city} {s.address} -> {st.pin}: {e['plantable_m2']:.0f} m2 plantable "
                    f"of {parcel.area_m2:,.0f} m2")
                return e
            plan = plangen.generate(paths.terrain, parcel_path, src.style, paths.plan, YEAR, sun=sun)
            e["plantable_m2"] = round(plan.plantable_m2, 1)
            e["zoneShares"] = plan.zone_shares
            e["lot"] = _safe_lot(e, root, parcel_path, log)
    except plangen.PlanGenError as exc:
        e.update(status="dropped", reason=f"no plan: {exc}")
        log(f"drop {s.city} {s.address}: {e['reason']}")
        return e
    except Exception as exc:  # noqa: BLE001 - keep going with the other sites
        e.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        log(f"error {s.city} {s.address}: {e['reason']}")
        return e
    e.update(status="prepared", reason=None)
    log(f"ready {s.city} {s.address} -> {st.pin} ({parcel.area_m2:,.0f} m2, {src.style})")
    return e


# --- run --------------------------------------------------------------------------

def site_name(e: dict) -> str:
    return f"{e['cityName']} {e['pin']}"


def parcel_dir(e: dict, root: Path = REPO) -> Path:
    """The directory of the site's parcel.geojson and footprints (data/raw/...)."""
    if e.get("parcel"):
        return (Path(root) / e["parcel"]).parent
    from s2s import site

    st = site.resolve(e["pin"] if e["city"] == "seattle" else e["key"], root=root)
    return (Path(root) / st.parcel_path).parent


def run_one(e: dict, root: Path = REPO, log=print, run=None, **opts) -> dict:
    """Run the pipeline for one prepared site and stage its viewer. ``opts``
    go to s2s.pipeline.run_site (stylize, samples, percent, workers, ...)."""
    from s2s import pipeline

    paths = site_paths(e["city"], e["pin"], root)
    e["runs"].append({"status": "RUNNING"})
    this = e["runs"][-1]
    try:
        rec = (run or pipeline.run_site)(paths.terrain, parcel_dir(e, root), e["city"], paths.out,
                                         plan=paths.plan if paths.plan.is_file() else None, year=YEAR, log=log,
                                         **{"samples": RENDER["RenderSamples"], "percent": RENDER["RenderPercent"], **opts})
    except pipeline.Canceled:
        this["status"], e["status"] = "CANCELED", "canceled"
        raise
    except Exception:
        this["status"], e["status"] = "FAILED", "failed"
        raise
    this.update(status="SUCCEEDED", steps=rec.get("steps") or {}, seconds=rec.get("seconds") or {})
    stage_viewer(e, root)
    e.update(status="succeeded", finished=True)
    return rec


def run_all(state: dict, root: Path = REPO, log=print, run=None, checkpoint=lambda: None, only=None, **opts) -> int:
    """Run every prepared site without a result; keep going when one fails.
    Returns how many succeeded."""
    n = 0
    for key, e in state["sites"].items():
        if (only is not None and key not in only) or e.get("finished") or not e.get("pin") or \
                e.get("status") not in ("prepared", "failed", "canceled"):
            continue
        log(f"running {site_name(e)}")
        try:
            run_one(e, root, log, run, **opts)
            n += 1
        except Exception as exc:  # noqa: BLE001 - keep going with the other sites
            e["reason"] = f"{type(exc).__name__}: {exc}"
            log(f"error {site_name(e)}: {e['reason']}")
        checkpoint()
    return n


BEFORE_REBUILD = Path("build") / "batch" / "before_rebuild"  # repo-relative, git-ignored


def reset_site(e: dict, root: Path = REPO) -> Path:
    """Clear a site for a rebuild with new scene code: delete its plan, design
    note, plan sun and site.blend (the terrain stays), move its outputs aside
    to build/batch/before_rebuild/<city>/<PIN>/, and forget its earlier runs."""
    import shutil

    paths = site_paths(e["city"], e["pin"], root)
    for f in (paths.scene, paths.plan, paths.build / "plan_design.md", paths.build / "plan_sun_growing.tif"):
        f.unlink(missing_ok=True)
    keep = Path(root) / BEFORE_REBUILD / e["city"] / e["pin"]
    if paths.out.exists():
        if keep.exists():
            shutil.rmtree(keep)
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(paths.out), str(keep))
    e["runs"] = []
    for k in ("plantable_m2", "zoneShares", "localSun", "reason"):
        e.pop(k, None)
    e.update(status=None, finished=False)
    return keep


UNLISTED = Path("build") / "batch" / "unlisted"  # repo-relative, git-ignored: never served


def prune_unlisted(state: dict, root: Path = REPO, log=print) -> list[str]:
    """Move every ``output/sites/<city>/<PIN>/`` whose site is not in
    ``state`` (pass the --sites list, see ``listed``) to build/batch/unlisted/,
    so the output folder holds no page that no list names. Shared pages stay. Returns the
    moved ``<city>/<PIN>`` dirs."""
    import shutil

    out = Path(root) / OUTPUT_SITES
    keep = {f"{sources.city(e['city']).key}/{e['pin']}" for e in state["sites"].values() if e.get("pin")}
    moved = []
    for city in sources.CITIES:
        for d in sorted((out / city).iterdir()) if (out / city).is_dir() else []:
            rel = f"{city}/{d.name}"
            if not d.is_dir() or rel in keep:
                continue
            dest = Path(root) / UNLISTED / rel
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
            moved.append(rel)
            log(f"moved unlisted {rel} to {dest}")
    return moved


BACK_LINK = "../../ranking/index.html"  # from output/sites/<city>/<PIN>/ to the ranking page
SITES_ROOT = "../../"  # from a site viewer to output/sites (Home, the nav)


def stage_viewer(e: dict, root: Path = REPO) -> Path:
    """Stage the site's own viewer in ``output/sites/<city>/<PIN>/`` with its
    title and a back link to the ranking page."""
    from s2s import site, viewer

    paths = site_paths(e["city"], e["pin"], root)
    st = site.resolve(e["pin"] if e["city"] == "seattle" else e["key"], root=root) if e.get("pin") else None
    parcel = root / st.parcel_path if st else None
    garden = None if has_garden(e) else {"designed": False, "note": NO_GARDEN}
    kw = {"garden": garden}
    if e.get("localSun"):
        kw["sun"] = e["localSun"]  # a site with no sun maps: the plan's growing-season sun
    if garden is None and paths.plan.is_file():
        kw["plan"] = paths.plan  # The beds on the map, before the renders exist
    from s2s import pages

    nav = pages.nav_items(pages.load(Path(root) / OUTPUT_SITES), None, SITES_ROOT)
    return viewer.stage(paths.out, parcel=parcel, site=st, label=site_label(e), back=BACK_LINK, nav=nav, **kw)


def stage_all(state: dict, root: Path = REPO, log=print) -> int:
    """Restage the viewer of every finished site."""
    n = 0
    for e in state["sites"].values():
        if not (e.get("finished") or e.get("status") == "no_garden") or not e.get("pin"):
            continue
        try:
            stage_viewer(e, root)
            n += 1
        except Exception as exc:  # noqa: BLE001 - keep going with the other sites
            log(f"error staging {site_name(e)}: {exc}")
    return n


# --- the lot verdict -------------------------------------------------------

def _safe_lot(e: dict, root: Path, parcel_path: Path, log=print) -> dict | None:
    try:
        return lot_verdict(e, root, parcel_path)
    except Exception as exc:  # noqa: BLE001 - the verdict is a hint
        log(f"  no lot verdict for {e.get('city')} {e.get('pin')}: {exc}")
        return None


def lot_verdict(e: dict, root: Path = REPO, parcel_path: Path | None = None) -> dict | None:
    """s2s.viewpoint.assess for a state entry, from its terrain, parcel,
    footprints and plan; None when the terrain or parcel is not built."""
    from s2s import site as site_mod
    from s2s import viewpoint

    paths = site_paths(e["city"], e["pin"], root)
    if parcel_path is None:
        try:
            parcel_path = root / site_mod.resolve(e.get("key") or e["pin"], root=root).parcel_path
        except Exception:  # noqa: BLE001 - not cached here
            return None
    if not (paths.terrain / "dem.tif").is_file() or not Path(parcel_path).is_file():
        return None
    geo = viewpoint.load_site(paths.terrain, parcel_path, paths.plan if paths.plan.is_file() else None,
                              e.get("plantable_m2"))
    return viewpoint.assess(geo, GARDEN_MIN_M2, GARDEN_MIN_SHARE, mostly_building_note=NO_GARDEN)


# --- index --------------------------------------------------------------------------

def verdict(median_growing: float | None) -> str | None:
    """The viewer's answer to "Will it be too shady?" (viewer/lib.js)."""
    if median_growing is None:
        return None
    return "Full sun" if median_growing >= 6 else "Part sun" if median_growing >= 3 else "Shade"


def _rel_if(out: Path, rel_dir: str, rel: str) -> str | None:
    return f"{rel_dir}/{rel}" if (out / rel).is_file() else None


def site_record(e: dict, root: Path = REPO) -> dict:
    """One site of index.json, from its state entry and viewer.json."""
    lab = site_label(e)
    rec = {
        "address": e["address"], "city": e["city"], "cityName": sources.city(e["city"]).name,
        "note": e.get("note") or "", "status": e.get("status"),
        "name": e.get("name") or "", "neighbourhood": e.get("neighbourhood") or "",
        "title": lab["title"], "place": lab["place"],
    }
    if e.get("status") in ("dropped", "error") and not e.get("runs"):
        rec["reason"] = e.get("reason")
        return rec
    from s2s import render_check

    garden = has_garden(e)
    paths = site_paths(e["city"], e["pin"], root)
    out = paths.out
    vj = json.loads((out / "viewer.json").read_text()) if (out / "viewer.json").is_file() else {}
    sun = vj.get("parcelSun") or e.get("localSun")
    blank = render_check.blank_renders(out) if garden else []
    lot = e.get("lot")
    if lot is None and e.get("pin"):
        lot = _safe_lot(e, root, None, lambda *_: None)
        if lot is not None:
            e["lot"] = lot  # kept in state.json by the caller's next save
    near = render_check.near_wall(out, (lot or {}).get("planCameraNearWallShare")) if garden else None
    last = e["runs"][-1] if e.get("runs") else {}
    rec.update({
        "matched": e.get("matched"), "pin": e["pin"], "key": e.get("key"), "style": e.get("style"),
        "crs": e.get("crs"), "timezone": e.get("timezone"), "areaM2": e.get("area_m2"),
        "plantableM2": e.get("plantable_m2"), "lat": e.get("lat"), "lon": e.get("lon"),
        "parcelSun": sun, "verdict": verdict(sun["medianGrowing"]) if sun else None,
        "run": {"state": last.get("status"), "tasks": dict(last.get("steps") or {}),
                "seconds": round(sum((last.get("seconds") or {}).values()), 1), "problems": len(blank)},
        "garden": garden, "gardenNote": None if garden else NO_GARDEN,
        "blankRenders": blank, "check": "fail" if blank else "ok",
        "nearWall": near,  # s2s.render_check.near_wall
        "lot": _index_lot(lot),  # s2s.viewpoint.assess
        "dir": paths.rel,
        "viewer": _rel_if(out, paths.rel, "index.html"),
        "annualPng": _rel_if(out, paths.rel, "sun_hours/sun_hours_annual.png"),
        "summerY10": _rel_if(out, paths.rel, "render/render_summer_y10.png") if garden else None,
    })
    if e.get("reason"):
        rec["reason"] = e["reason"]
    return rec


INDEX_LOT_KEYS = ("verdict", "badge", "reason", "viewClear", "plantableM2", "plantableShare", "cameraMode",
                  "levelNearWallShare", "levelPlantingShare", "planCameraNearWallShare", "source")


def _index_lot(lot: dict | None) -> dict | None:
    return {k: lot.get(k) for k in INDEX_LOT_KEYS} if lot else None


def _rank_key(r: dict):
    sun = r.get("parcelSun") or {}
    return (sun.get("medianGrowing") is None, -(sun.get("medianGrowing") or 0), -(sun.get("medianAnnual") or 0),
            r["city"], r.get("pin") or "")


def build_index(state: dict, root: Path = REPO, order: list[str] | None = None) -> dict:
    """index.json: every site, ranked by median growing-season sun, and totals.
    Sites dropped before a run are listed separately with the reason."""
    entries = list(state["sites"].values())
    if order:
        pos = {k: i for i, k in enumerate(order)}
        entries.sort(key=lambda e: pos.get(f"{e['city']}|{e['address']}", 1 << 30))
    recs = [site_record(e, root) for e in entries]
    ranked = sorted([r for r in recs if "pin" in r], key=_rank_key)
    for i, r in enumerate(ranked, 1):
        r["rank"] = i if r.get("parcelSun") else None
    dropped = [r for r in recs if "pin" not in r]
    from s2s import render_check

    tasks = Counter()
    for r in ranked:
        tasks.update(r["run"]["tasks"])
    cities = sorted({r["city"] for r in ranked}, key=list(sources.CITIES).index)
    return {
        "version": 1,
        "year": YEAR,
        "render": dict(RENDER),
        "totals": {
            "cities": len(cities), "cityNames": [sources.city(c).name for c in cities],
            "sites": len(ranked), "dropped": len(dropped),
            "succeeded": sum(1 for r in ranked if r["run"]["state"] == "SUCCEEDED"),
            "failed": sum(1 for r in ranked if r["run"]["state"] in ("FAILED", "CANCELED")),
            "tasks": sum(tasks.values()), "tasksByStep": dict(tasks),
            "noGarden": sum(1 for r in ranked if r.get("garden") is False),
            "blankRenderSites": [r["dir"] for r in ranked if r.get("blankRenders")],
            "blankStd": render_check.BLANK_STD,
            "nearWallMax": render_check.NEAR_WALL_MAX,
            "nearWallSites": [r["dir"] for r in ranked if (r.get("nearWall") or {}).get("check") == "fail"],
            "lots": dict(Counter((r.get("lot") or {}).get("verdict") for r in ranked if r.get("lot"))),
            "garden": {"minM2": GARDEN_MIN_M2, "minShare": GARDEN_MIN_SHARE},
        },
        "sites": ranked,
        "dropped": dropped,
    }


def write_index(state: dict, root: Path = REPO, order: list[str] | None = None) -> Path:
    from s2s import ranking

    idx = build_index(state, root, order)
    out = Path(root) / OUTPUT_SITES
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    ranking.write_page(idx, out)
    return out / "index.json"


def restamp_nav(state: dict, root: Path = REPO) -> int:
    """Write pages.json's nav bar into every staged viewer.json, without restaging."""
    from s2s import pages

    nav = pages.nav_items(pages.load(Path(root) / OUTPUT_SITES), None, SITES_ROOT)
    n = 0
    for e in state["sites"].values():
        if not e.get("pin"):
            continue
        f = site_paths(e["city"], e["pin"], root).out / "viewer.json"
        if not f.is_file():
            continue
        doc = json.loads(f.read_text())
        if doc.get("nav") != nav:
            doc["nav"] = nav
            f.write_text(json.dumps(doc, indent=1) + "\n")
        n += 1
    return n


def build_pages(state: dict, root: Path = REPO, order: list[str] | None = None, sources=None) -> list[dict]:
    """The sub-pages (stylize, Sand3D, 3D) and pages.json
    in output/sites, from the files present. ``stage`` runs it after staging
    the viewers, then sets their nav (restamp_nav) and writes the ranking page."""
    from s2s import pages

    return pages.build(Path(root) / OUTPUT_SITES, sources or pages.Sources.default(root), build_index(state, root, order))


# --- CLI ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("prepare", "run", "index", "stage", "reset"))
    ap.add_argument("--sites", type=Path, default=SITES_FILE)
    ap.add_argument("--only", action="append", default=[], help="city or address substring (repeatable)")
    ap.add_argument("--stylize", action="store_true", help="run: also the SDXL step (CUDA GPU, 16 GB)")
    ap.add_argument("--samples", type=int, default=RENDER["RenderSamples"])
    ap.add_argument("--percent", type=int, default=RENDER["RenderPercent"], help="resolution, percent of 1920x1080")
    ap.add_argument("--workers", type=int, default=None, help="shade processes (default: one per core)")
    a = ap.parse_args(argv)

    sites = read_sites(a.sites)
    if a.only:
        sites = [s for s in sites if any(o.lower() in s.id.lower() for o in a.only)]
    state = load_state()
    every = read_sites(a.sites)
    order = [s.id for s in every]
    refresh_labels(state, every)

    def checkpoint():
        save_state(state)

    if a.command in ("prepare", "run"):
        for s in sites:
            prepare_site(s, state)
            checkpoint()
    if a.command == "index":
        save_state(state)
        print(write_index(listed(state, every), REPO, order))
        return 0
    if a.command == "reset":
        if not a.only:
            print("error: reset needs --only (it clears a site's plan, scene and outputs)", file=sys.stderr)
            return 2
        for s in sites:
            e = state["sites"].get(s.id)
            if e and e.get("pin"):
                print(f"reset {s.city} {s.address}: old outputs in {reset_site(e, REPO)}")
        save_state(state)
        return 0
    if a.command == "stage":
        # One order, so pages.json, every viewer's nav and the ranking page agree
        # on a fresh tree: the viewers first (the 3D page is found from them),
        # then the pages, then each viewer's nav and the ranking page from them.
        print(f"restaged {stage_all(listed(state, every), REPO)} site viewers")
        prune_unlisted(listed(state, every), REPO)
        try:
            built = build_pages(listed(state, every), REPO, order)
            print("pages: " + ", ".join(p["label"] for p in built))
        except FileExistsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"nav set in {restamp_nav(listed(state, every), REPO)} site viewers")
        save_state(state)
        print(write_index(listed(state, every), REPO, order))
        return 0
    if a.command == "run":
        n = run_all(state, checkpoint=checkpoint, only={s.id for s in sites}, stylize=a.stylize, samples=a.samples,
                    percent=a.percent, workers=a.workers)
        print(f"{n} sites run")
    path = write_index(state, REPO, order)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
