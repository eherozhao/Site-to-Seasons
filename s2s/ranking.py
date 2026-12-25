"""The ranking page, output/sites/ranking/index.html (The batch; moved by the viewer,
the Home page is output/sites/index.html, s2s.home).

    python -m s2s.ranking [--index output/sites/index.json]

One static page for every batch site, ranked by median growing-season
(April-September) sun: its verdict, full / part sun and shade shares, style,
a thumbnail of the annual sun-hours map and of the summer year-10 render,
and a link to the site's own staged viewer. Buttons filter by city; a
totals bar counts cities and sites.

The index is embedded in the page, so it opens from disk (file://) and
from ``python -m http.server --bind 127.0.0.1 -d output``. No network, no
web fonts, no build step: system fonts, inline CSS and a few lines of
script. Every value from index.json is escaped before it reaches the page.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = REPO / "output" / "sites" / "index.json"

CSS = """
:root { --ink: var(--s2s-ink, #22262a); --muted: var(--s2s-muted, #5d6670); --line: var(--s2s-line, #dde2e6);
        --bg: var(--s2s-bg, #f6f7f5); --card: var(--s2s-card, #fff); --link: var(--s2s-link, #24588f);
        --full: #e8b84a; --part: #cfd88e; --shade: #7f9a9a; --field: var(--s2s-surface, #fff); --map: #070a0e; }
* { box-sizing: border-box; }
body { margin: 0; font: 16px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: var(--ink); background: var(--bg); }
header { padding: 18px 24px 8px; }
h1 { font-size: 22px; margin: 0 0 4px; }
.sub { color: var(--muted); margin: 0; font-size: 17px; }
.totals { display: flex; flex-wrap: wrap; gap: 10px; padding: 10px 24px; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; min-width: 110px; }
.tile b { display: block; font-size: 20px; }
.tile span { color: var(--muted); font-size: 12px; }
.filters { padding: 4px 24px 10px; display: flex; gap: 6px; flex-wrap: wrap; }
.filters button { font: inherit; border: 1px solid var(--line); background: var(--card); border-radius: 16px;
                  padding: 4px 12px; cursor: pointer; }
.filters button { color: var(--ink); }
.filters button[aria-pressed="true"] { background: var(--s2s-accent, var(--ink)); color: var(--s2s-accent-ink, #fff); border-color: var(--s2s-accent, var(--ink)); }
table { border-collapse: collapse; width: calc(100% - 48px); margin: 0 24px 24px; background: var(--card);
        border: 1px solid var(--line); }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: middle; }
th { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
img.thumb { width: 96px; height: 72px; object-fit: cover; border-radius: 4px; border: 1px solid var(--line);
            display: block; background: var(--s2s-img-bg, #eee); }
img.render { width: 160px; height: 90px; }
.none { color: var(--muted); font-size: 12px; }
.verdict { font-weight: 600; white-space: nowrap; }
.verdict.full { color: var(--full); } .verdict.part { color: var(--part); } .verdict.shade { color: #9cb8b8; }
:root[data-theme="light"] .verdict.full { color: #9a6a00; } :root[data-theme="light"] .verdict.part { color: #5d7020; }
:root[data-theme="light"] .verdict.shade { color: #3f5f60; }
.bar { display: flex; width: 140px; height: 10px; border-radius: 5px; overflow: hidden; background: var(--s2s-img-bg, #eee); }
.bar i { display: block; height: 100%; }
.bar .f { background: var(--full); } .bar .p { background: var(--part); } .bar .s { background: var(--shade); }
.shares { font-size: 12px; color: var(--muted); margin-top: 3px; white-space: nowrap; }
.city { font-size: 12px; color: var(--muted); }
.place { font-size: 13px; color: var(--ink); margin-top: 1px; }
.small { font-size: 11px; color: var(--muted); margin-top: 2px; }
.nogarden { display: block; width: 160px; font-size: 12px; color: var(--muted); font-style: italic; }
.warn { color: var(--s2s-warn, #a33); font-size: 12px; font-weight: 600; }
.lot { display: inline-block; margin-left: 6px; padding: 1px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;
  vertical-align: 1px; background: #eef0e6; color: #4d5a2c; border: 1px solid #d6dbc4; }
.lot.tight { background: #f6ede0; color: #7a5420; border-color: #e6d2b3; }
.state.SUCCEEDED { color: var(--s2s-good, #2f7a3a); } .state.FAILED, .state.CANCELED { color: var(--s2s-warn, #a33); }
.dropped { margin: 0 24px 24px; color: var(--muted); }
.dropped li { margin: 2px 0; }
a { color: var(--link); }
.live { margin: 4px 24px 14px; padding: 12px 14px; background: var(--card); border: 1px solid var(--line);
        border-radius: 8px; }
.live form { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.live input[type=text] { font: inherit; flex: 1 1 320px; min-width: 220px; padding: 7px 10px; border: 1px solid var(--line);
                         border-radius: 6px; background: var(--s2s-surface, #fff); color: var(--ink); }
.live select, .live button { font: inherit; padding: 7px 10px; border: 1px solid var(--line); border-radius: 6px;
                             background: var(--s2s-surface, #fff); color: var(--ink); }
.live button[type=submit] { background: var(--s2s-accent, var(--ink)); color: var(--s2s-accent-ink, #fff); border-color: var(--s2s-accent, var(--ink)); cursor: pointer; }
.live button:disabled, .live input:disabled, .live select:disabled { opacity: .55; cursor: default; }
.live .msg { margin: 8px 0 0; font-size: 13px; color: var(--muted); }
.live .msg.err { color: var(--s2s-warn, #a33); }
.live ol { margin: 6px 0 0; padding-left: 20px; font-size: 13px; }
.live ol li { margin: 2px 0; }
.live .hint-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 0; }
.live .hint { margin: 0; font-size: 13px; color: var(--muted); }
.live .warn-line { margin: 6px 0 0; font-size: 13px; color: var(--s2s-accent, #8a5a00); }
.live .warn-line button, .live .suggest button { font-size: 13px; padding: 2px 8px; margin-left: 6px; cursor: pointer; }
.live .help-btn { font-size: 13px; padding: 3px 10px; cursor: pointer; }
.live .help { margin: 8px 0 0; padding: 8px 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--s2s-surface, #fbfbf9);
              font-size: 13px; }
.live .help p { margin: 0 0 4px; } .live .help ul { margin: 2px 0 6px; padding-left: 20px; }
.live .help code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
.live .suggest { margin: 6px 0 0; padding-left: 20px; font-size: 13px; }
.live .suggest li { margin: 3px 0; }
.live .notice { color: var(--s2s-good, #2f7a3a); }
/* The fly-over (kepler.gl look), the compact ranked list beside it, the dark theme */
header { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; }
.top-actions { display: flex; gap: 8px; flex: none; padding-top: 2px; }
.top-actions a, .top-actions button { font: inherit; font-size: 13px; color: var(--ink); background: var(--card);
  border: 1px solid var(--line); border-radius: 8px; padding: 5px 11px; cursor: pointer; text-decoration: none; }
.tagline { color: var(--muted); margin: 0 0 2px; font-size: 13px; }
.flyover { display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 12px; margin: 0 24px 14px; }
.fly-map { position: relative; height: min(62vh, 640px); min-height: 420px; border-radius: 12px; overflow: hidden;
  background: radial-gradient(900px 500px at 50% 110%, rgba(241,146,14,.10), transparent 70%), var(--map);
  border: 1px solid var(--line); }
#flyover-map { position: absolute; inset: 0; }
.fly-still { width: 100%; height: 100%; display: block; } .fly-still .city { fill: #9aa7b4; font: 600 13px system-ui; letter-spacing: .06em; text-transform: uppercase; }
.fly-labels { position: absolute; left: 0; right: 0; top: 10px; display: flex; pointer-events: none; z-index: 2; }
.fly-labels span { text-align: center; font-weight: 650; font-size: 13px; letter-spacing: .06em; text-transform: uppercase;
  color: rgba(232,237,242,.8); text-shadow: 0 1px 4px #000; }
.fly-split { position: absolute; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,.08); z-index: 2; pointer-events: none; }
.fly-legend { position: absolute; left: 12px; bottom: 12px; z-index: 2; background: rgba(14,19,26,.86); color: #e8edf2;
  border: 1px solid rgba(255,255,255,.12); border-radius: 8px; padding: 8px 10px; font-size: 12px; }
.fly-legend .ramp { width: 180px; height: 8px; border-radius: 4px; margin: 4px 0 2px;
  background: linear-gradient(90deg, rgb(90,24,70), rgb(144,12,63), rgb(199,0,57), rgb(227,97,28), rgb(241,146,14), rgb(255,195,0)); }
.fly-legend .ends { display: flex; justify-content: space-between; color: #9aa7b4; }
.fly-note { position: absolute; right: 12px; bottom: 12px; z-index: 2; color: #9aa7b4; font-size: 12px; margin: 0; }
.fly-list { background: var(--card); border: 1px solid var(--line); border-radius: 12px; height: min(62vh, 640px); min-height: 420px;
  overflow: auto; padding: 8px 0; }
.fly-list h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 2px 14px 6px; }
.fly-list ol { list-style: none; margin: 0; padding: 0; }
.fly-list li a { display: grid; grid-template-columns: 26px minmax(0,1fr) auto; gap: 8px; align-items: center; padding: 6px 14px;
  color: var(--ink); text-decoration: none; font-size: 13px; }
.fly-list li a:hover, .fly-list li a:focus-visible { background: rgba(255,195,0,.12); outline: none; }
.fly-list .n { color: var(--muted); font-variant-numeric: tabular-nums; }
.fly-list .t { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fly-list .t small { display: block; color: var(--muted); font-size: 11px; }
.fly-list .h { font-variant-numeric: tabular-nums; font-weight: 650; }
[data-theme="dark"] .filters button[aria-pressed="true"] { background: var(--full); color: #14110a; border-color: var(--full); }
[data-theme="dark"] .live button[type=submit] { background: var(--full); color: #14110a; border-color: var(--full); }
[data-theme="dark"] .bar { background: rgba(255,255,255,.08); }
[data-theme="dark"] img.thumb { background: #1a222c; }
[data-theme="dark"] .verdict.full { color: #ffc300; } [data-theme="dark"] .verdict.part { color: #c3cf6a; }
[data-theme="dark"] .verdict.shade { color: #8fb3b8; }
[data-theme="dark"] .lot { background: rgba(195,207,106,.14); color: #d7e09a; border-color: rgba(195,207,106,.35); }
[data-theme="dark"] .lot.tight { background: rgba(241,146,14,.14); color: #ffd9a0; border-color: rgba(241,146,14,.4); }
@media (max-width: 1100px) { .flyover { grid-template-columns: 1fr; } .fly-list { height: auto; max-height: 360px; min-height: 0; } }
"""

SCRIPT = """
(function () {
  var rows = document.querySelectorAll("tbody tr");
  var buttons = document.querySelectorAll(".filters button");
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      var city = b.getAttribute("data-city");
      buttons.forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
      rows.forEach(function (r) {
        r.hidden = !(city === "all" || r.getAttribute("data-city") === city);
      });
    });
  });
})();

// The address bar. Only s2s.serve answers /api/; opened from disk or
// from a plain http.server the form stays off and says how to start it.
// The city list is the source of the city, a placeholder and a hint
// show the format, S2SAddress (s2s/address_bar.js) warns while typing, and a
// miss offers addresses to pick.
(function () {
  var form = document.getElementById("address-form");
  if (!form) return;
  var A = window.S2SAddress;
  var msg = document.getElementById("live-msg");
  var list = document.getElementById("live-queue");
  var warn = document.getElementById("address-warn");
  var sugg = document.getElementById("live-suggest");
  var helpBtn = document.getElementById("address-help-btn");
  var help = document.getElementById("address-help");
  var fields = form.querySelectorAll("input, select, button");
  var watching = null;
  var seenDone = null;
  var CITY_KEY = "s2s.city";
  function say(text, err) { msg.textContent = text; msg.className = "msg" + (err ? " err" : ""); }
  function enable(on) { fields.forEach(function (f) { f.disabled = !on; }); }
  function placeholder() {
    var opt = form.city.options[form.city.selectedIndex];
    form.address.placeholder = (opt && opt.getAttribute("data-example")) || "219 2nd Ave S";
  }
  function lint() {
    var r = A.check(form.address.value);
    warn.textContent = r.warning;
    warn.hidden = !r.warning;
    if (r.fix) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = "Use " + r.fix;
      b.addEventListener("click", function () { form.address.value = r.fix; lint(); form.address.focus(); });
      warn.appendChild(b);
    }
    return r;
  }
  function clearSuggestions() { sugg.textContent = ""; sugg.hidden = true; }
  function suggestions(r) {
    clearSuggestions();
    (r.suggestions || []).forEach(function (s) {
      var li = document.createElement("li");
      if (s.use) {
        var b = document.createElement("button");
        b.type = "button";
        b.textContent = "Use it: " + s.address;
        b.addEventListener("click", function () {
          form.address.value = s.address;
          if (s.city) form.city.value = s.city;
          placeholder();
          lint();
          send();
        });
        li.appendChild(b);
      } else {
        li.textContent = s.address + " (not the address you typed)";
      }
      sugg.appendChild(li);
    });
    sugg.hidden = !sugg.firstChild;
  }
  try {
    var last = window.localStorage && localStorage.getItem(CITY_KEY);
    if (last && form.city.querySelector('option[value="' + last + '"]')) form.city.value = last;
  } catch (e) { /* storage off: Seattle stays */ }
  placeholder();
  form.city.addEventListener("change", placeholder);
  form.address.addEventListener("input", lint);
  helpBtn.addEventListener("click", function () {
    var open = helpBtn.getAttribute("aria-expanded") !== "true";
    helpBtn.setAttribute("aria-expanded", String(open));
    help.hidden = !open;
  });
  help.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") { helpBtn.setAttribute("aria-expanded", "false"); help.hidden = true; helpBtn.focus(); }
  });
  function api(path, body) {
    var opts = { cache: "no-store", headers: {} };
    if (body !== undefined) {
      opts.method = "POST";
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return fetch(path, opts).then(function (r) {
      return r.json().then(function (d) { if (!r.ok) throw new Error(d.error || ("HTTP " + r.status)); return d; });
    });
  }
  function line(r) {
    var li = document.createElement("li");
    li.textContent = r.address + ": " + r.label;
    if (r.viewer) {
      var a = document.createElement("a");
      a.href = r.viewer;
      a.textContent = " open";
      li.appendChild(a);
    }
    return li;
  }
  function show(st) {
    list.textContent = "";
    var rows = [];
    if (st.current) rows.push(st.current);
    rows = rows.concat(st.preparing || [], st.queue || []);
    rows.forEach(function (r) { list.appendChild(line(r)); });
    var done = (st.recent || []).filter(function (r) { return r.state === "done" && !r.reused; }).length;
    if (seenDone === null) seenDone = done;
    if (done > seenDone && !watching && document.activeElement !== form.address) location.reload();
  }
  function poll() {
    api("/api/status").then(function (st) { show(st); }).catch(function () {});
  }
  function follow(id) {
    watching = id;
    api("/api/requests/" + encodeURIComponent(id)).then(function (r) {
      say((r.notice ? r.notice + " " : "") + r.label, r.state === "failed" || r.state === "rejected");
      if (r.state === "rejected") suggestions(r);
      if (r.viewer && r.state !== "rejected") { location.href = r.viewer; return; }
      if (["done", "failed", "canceled", "rejected"].indexOf(r.state) >= 0) { watching = null; enable(true); return; }
      setTimeout(function () { follow(id); }, 1500);
    }).catch(function (e) { watching = null; enable(true); say(e.message, true); });
  }
  function send() {
    var address = A.tidy(form.address.value);
    clearSuggestions();
    if (!address) { say("Type an address first: the house number and street, e.g. " + form.address.placeholder + ".", true); return; }
    var r = lint();
    if (r.block || !A.ready(address)) {
      say(r.warning || "Type the house number and street, e.g. " + form.address.placeholder + ".", true);
      return;
    }
    try { if (window.localStorage) localStorage.setItem(CITY_KEY, form.city.value); } catch (e) { /* ignore */ }
    enable(false);
    say("Sending…");
    api("/api/generate", { address: address, city: form.city.value })
      .then(function (r) { say(r.label); follow(r.id); })
      .catch(function (e) { enable(true); say(e.message, true); });
  }
  form.addEventListener("submit", function (ev) { ev.preventDefault(); send(); });
  api("/api/status").then(function (st) {
    enable(true);
    say(st.renderer === "ready" ? "Pick the city, type the house number and street; the plan appears in about a minute, the sun maps and renders later."
                            : "This server can't find Blender; only the plan will be built.");
    show(st);
    setInterval(poll, 5000);
  }).catch(function () {
    enable(false);
    say("To add an address, start the local server: python -m s2s.serve, then open http://127.0.0.1:8010/");
  });
})();
"""

def _live() -> str:
    """The address bar."""
    from s2s import address as addr

    names = {"seattle": "Seattle", "austin": "Austin", "vancouver": "Vancouver BC"}
    opts = "".join(
        f'<option value="{c}" data-example="{_e(ex)}"{" selected" if c == "seattle" else ""}>{names[c]}</option>'
        for c, ex in addr.EXAMPLES.items())
    opts += ('<option value="auto" data-example="219 2nd Ave S, Seattle" title="Uses the city typed in the '
             'address; without one, tries Seattle, Austin, then Vancouver BC">Any of the three</option>')
    help_items = "".join(f"<li>{_e(x)}</li>" for x in addr.HELP)
    examples = "".join(f"<li>{names[c]}: <code>{_e(ex)}</code></li>" for c, ex in addr.EXAMPLES.items())
    return f"""<section class="live" aria-label="Add a site">
<form id="address-form" autocomplete="off" novalidate>
<input type="text" name="address" maxlength="120" placeholder="{_e(addr.EXAMPLES["seattle"])}"
 aria-label="House number and street" aria-describedby="address-hint address-warn" disabled>
<select name="city" aria-label="City" required disabled>{opts}</select>
<button type="submit" disabled>Generate</button>
</form>
<div class="hint-row"><p id="address-hint" class="hint">{_e(addr.HINT)}</p>
<button type="button" id="address-help-btn" class="help-btn" aria-expanded="false" aria-controls="address-help">Address format</button></div>
<div id="address-help" class="help" role="region" aria-label="Address format" tabindex="-1" hidden>
<p><b>Address format:</b> <code>{_e(addr.PATTERN)}</code></p>
<ul>{help_items}</ul>
<p>Examples:</p><ul>{examples}<li>A townhouse with a letter: <code>{_e(addr.LETTER_EXAMPLE)}</code></li></ul>
</div>
<p id="address-warn" class="warn-line" aria-live="polite" hidden></p>
<p id="live-msg" class="msg" aria-live="polite">To add an address, start the local server: python -m s2s.serve</p>
<ul id="live-suggest" class="suggest" aria-label="Addresses you can pick" hidden></ul>
<ol id="live-queue" aria-label="Sites being built"></ol>
</section>"""


def _address_js() -> str:
    return (Path(__file__).resolve().parent / "address_bar.js").read_text()


def _e(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def _pct(v) -> str:
    return f"{round(100 * (v or 0))}%"


def _img(src, alt, cls="thumb") -> str:
    if not src:
        return '<span class="none">not yet</span>'
    return f'<img class="{cls}" src="{_e(src)}" alt="{_e(alt)}">'


def _title(r: dict) -> tuple[str, str]:
    """The site's title and place line: index.json's, or from its name and
    address for an index written before the batch."""
    from s2s import labels

    lab = labels.label(r.get("address") or "", r.get("cityName") or "", r.get("name"), r.get("neighbourhood"))
    return r.get("title") or lab["title"], r.get("place") or lab["place"]


def _small(r: dict, title: str) -> str:
    """Small print: the street when the title is a place name, the note, the PIN and the area."""
    from s2s import labels

    bits = []
    st = labels.street(r.get("address") or "", r.get("cityName") or "")
    if st and st != title:
        bits.append(st)
    if r.get("note"):
        bits.append(r["note"])
    if r.get("pin"):
        bits.append(f"parcel {r['pin']}")
    if r.get("areaM2"):
        bits.append(f"{round(r['areaM2']):,} m²")
    return " · ".join(_e(b) for b in bits)


def _badge(r: dict) -> str:
    """The lot verdict's badge ("Tight lot", "Small garden") with its reason as the tooltip."""
    lot = r.get("lot") or {}
    if not lot.get("badge") or lot.get("verdict") == "mostly_building":  # that one has its own note
        return ""
    return f' <span class="lot {_e(lot.get("verdict"))}" title="{_e(lot.get("reason"))}">{_e(lot["badge"])}</span>'


def _row(r: dict) -> str:
    sun = r.get("parcelSun") or {}
    sh = sun.get("shares") or {}
    v = r.get("verdict")
    vcls = {"Full sun": "full", "Part sun": "part", "Shade": "shade"}.get(v, "")
    bar = (f'<div class="bar" title="full {_pct(sh.get("fullSun"))}, part {_pct(sh.get("partSun"))}, '
           f'shade {_pct(sh.get("shade"))}"><i class="f" style="width:{_pct(sh.get("fullSun"))}"></i>'
           f'<i class="p" style="width:{_pct(sh.get("partSun"))}"></i><i class="s" style="width:{_pct(sh.get("shade"))}"></i></div>'
           f'<div class="shares">full {_pct(sh.get("fullSun"))} · part {_pct(sh.get("partSun"))} · '
           f'shade {_pct(sh.get("shade"))}</div>') if sh else '<span class="none">not yet</span>'
    run = r.get("run") or {}
    med = sun.get("medianGrowing")
    viewer = f'<a href="{_e(r["viewer"])}">open viewer</a>' if r.get("viewer") else '<span class="none">no viewer</span>'
    title, place = _title(r)
    if r.get("garden") is False:
        render_cell = f'<span class="nogarden">{_e(r.get("gardenNote") or "Mostly building")}</span>'
    else:
        render_cell = _img(r.get("summerY10"), "summer, year 10", "thumb render")
    near = r.get("nearWall") or {}
    if near.get("check") == "fail":
        render_cell += (f'<div class="warn" title="near-wall share from the {_e(near.get("source"))}">'
                        f'{_pct(near.get("share"))} of the view is a wall within 8 m</div>')
    blank = r.get("blankRenders") or []
    if blank:
        render_cell += (f'<div class="warn" title="{_e(", ".join(b["file"] for b in blank))}">'
                        f'{len(blank)} blank render{"s" if len(blank) != 1 else ""}</div>')
    return (
        f'<tr data-city="{_e(r["city"])}">'
        f'<td class="num">{_e(r.get("rank") or "–")}</td>'
        f'<td><b>{_e(title)}</b>{_badge(r)}<div class="place">{_e(place)}</div>'
        f'<div class="small">{_small(r, title)}</div></td>'
        f'<td><span class="verdict {vcls}">{_e(v or "–")}</span></td>'
        f'<td class="num">{_e("–" if med is None else f"{med:.1f} h")}</td>'
        f"<td>{bar}</td>"
        f'<td>{_e(r.get("style"))}</td>'
        f'<td>{_img(r.get("annualPng"), "annual sun hours")}</td>'
        f'<td>{render_cell}</td>'
        f'<td><span class="state {_e(run.get("state"))}">{_e(run.get("state") or "–")}</span>'
        f'<div class="city">{_e(sum((run.get("tasks") or {}).values()))} tasks</div></td>'
        f"<td>{viewer}</td>"
        "</tr>"
    )


_THEME_BUTTON = '<button type="button" id="theme-toggle" data-s2s-theme-toggle>Light</button>'  # theme.js wires it
RANKING = "ranking/index.html"  # under output/sites; <base href="../"> keeps every link relative to output/sites
DECK_JS = "vendor/deck.gl-9.4.2.min.js"  # s2s.viewer.DECK_JS, copied next to the page by write_page
PAGE_ASSETS = ("demo_lib.js", "flyover.js")


def parcel_centre(sites_dir: Path | None, rel: str | None) -> tuple[float, float] | None:
    """(lon, lat) of a staged viewer's parcel.geojson (already lon/lat): the vertex mean of its outer ring."""
    if not (sites_dir and rel):
        return None
    try:
        g = json.loads((Path(sites_dir) / rel / "parcel.geojson").read_text())["features"][0]["geometry"]
    except (OSError, ValueError, KeyError, IndexError):
        return None
    ring = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"][0][0]
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def flyover_sites(sites: list[dict], sites_dir: Path | None = None) -> list[dict]:
    """The fly-over's data: one entry per site with a position, no IDs.
    A fixed site has no lat/lon in index.json; its staged parcel gives one."""
    out = []
    for r in sites:
        if r.get("lat") is None or r.get("lon") is None:
            c = parcel_centre(sites_dir, r.get("dir"))
            if not c:
                continue
            r = {**r, "lon": c[0], "lat": c[1]}
        title, place = _title(r)
        sun = (r.get("parcelSun") or {}).get("medianGrowing")
        out.append({"dir": r.get("dir"), "city": r.get("city"), "cityName": r.get("cityName"), "title": title,
                    "place": place, "lon": round(float(r["lon"]), 6), "lat": round(float(r["lat"]), 6),
                    "sun": None if sun is None else round(float(sun), 2), "verdict": r.get("verdict"),
                    "rank": r.get("rank"), "viewer": r.get("viewer")})
    return out


def _hours(h) -> str:
    return "–" if h is None else f"{h:.1f} h"


def _flyover(sites: list[dict], sites_dir: Path | None = None) -> str:
    data = flyover_sites(sites, sites_dir)
    if not data:
        return ""
    lo = min((s["sun"] for s in data if s["sun"] is not None), default=0)
    hi = max((s["sun"] for s in data if s["sun"] is not None), default=12)
    items = "".join(
        f'<li><a href="{_e(s["viewer"])}" data-fly="{_e(s["dir"])}"><span class="n">{_e(s["rank"] or "–")}</span>'
        f'<span class="t">{_e(s["title"])}<small>{_e(s["place"])}</small></span>'
        f'<span class="h">{_e(_hours(s["sun"]))}</span></a></li>'
        for s in data if s.get("viewer"))
    n = len({s["city"] for s in data})
    splits = "".join(f'<i class="fly-split" style="left:{100 * i / n:.3f}%"></i>' for i in range(1, n))
    blob = json.dumps({"sites": data}).replace("</", "<\\/")
    return f"""<section class="flyover" id="flyover" aria-label="Sites on the map">
<div class="fly-map"><div id="flyover-map" role="img" aria-label="Each site as a column: height and colour are its growing-season sun hours"></div>
<div class="fly-labels" id="flyover-labels"></div>{splits}
<div class="fly-legend"><b>Growing-season sun</b><div class="ramp"></div><div class="ends"><span>{lo:.1f} h</span><span>{hi:.1f} h a day</span></div></div>
<p class="fly-note" id="flyover-note">Drag to turn · click a column to fly in</p></div>
<nav class="fly-list" aria-label="Ranked by sun"><h2>Ranked by sun</h2><ol>{items}</ol></nav>
</section>
<script type="application/json" id="flyover-data">{blob}</script>"""


def page(index: dict, pages: list[dict] | None = None, sites_dir: Path | None = None,
         address_bar: bool = True) -> str:
    """The ranking page. ``pages`` (s2s.pages) adds the nav bar and
    the \"What's here\" strip."""
    from s2s import pages as sub

    pages = pages or []
    t = index.get("totals") or {}
    sites = index.get("sites") or []
    cities = []
    for r in sites:
        if (r["city"], r["cityName"]) not in cities:
            cities.append((r["city"], r["cityName"]))
    buttons = ['<button data-city="all" aria-pressed="true">All cities</button>'] + [
        f'<button data-city="{_e(c)}" aria-pressed="false">{_e(n)}</button>' for c, n in cities]
    dropped = index.get("dropped") or []
    drop_html = ""
    if dropped:
        items = "".join(f"<li>{_e(_title(d)[0])} ({_e(_title(d)[1])}): {_e(d.get('reason'))}</li>" for d in dropped)
        drop_html = f'<section class="dropped"><h2 style="font-size:15px">Not run ({len(dropped)})</h2><ul>{items}</ul></section>'
    head = ("<tr><th>#</th><th>Site</th><th>Verdict</th><th>Median sun</th><th>Shares</th><th>Style</th>"
            "<th>Annual sun</th><th>Summer, year 10</th><th>Run</th><th></th></tr>")
    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<base href="../">
<title>Site to Seasons: sites ranked by sun</title>
<link rel="stylesheet" href="theme.css">
<script src="theme.js"></script>
<style>{CSS}</style>
</head>
<body class="s2s-scheme">
{sub.nav_html(pages, "ranking")}
<header>
<div>
<p class="tagline">{"" if pages else "Site to Seasons: "}from a street address, a sun-led planting plan, rendered through the year.</p>
<h1>{"" if pages else "Site to Seasons: "}{t.get("sites", 0)} sites ranked by sun</h1>
<p class="sub">Median hours of direct sun a day over the growing season (April to September) on each parcel,
with the neighbours' trees and buildings. Full sun is 6 h or more, part sun 3 to 6 h, shade under 3 h.
{_e(", ".join(t.get("cityNames") or []))}.</p>
</div>
<div class="top-actions">{"" if pages else _THEME_BUTTON}</div>
</header>
{_live() if address_bar else ""}
{_flyover(sites, sites_dir)}
<div class="filters" role="group" aria-label="Filter by city">{"".join(buttons)}</div>
<table>
<thead>{head}</thead>
<tbody>
{chr(10).join(_row(r) for r in sites)}
</tbody>
</table>
{drop_html}
{f"<script>{_address_js()}</script>" if address_bar else ""}
<script>{SCRIPT}</script>
<script src="{DECK_JS}"></script>
<script src="demo_lib.js"></script>
<script src="flyover.js"></script>
</body>
</html>
"""


def write_page(index: dict, out_dir: str | Path, address_bar: bool = True, frame_ext: str = "png") -> Path:
    """index.html, with the shared theme, the fly-over's scripts and the vendored deck.gl beside it."""
    import shutil

    from s2s import pages as sub

    from s2s import home

    out_dir = Path(out_dir)
    out = out_dir / RANKING
    out.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "vendor").mkdir(parents=True, exist_ok=True)
    sub.copy_theme(out_dir)
    viewer_dir = REPO / "viewer"
    for rel in PAGE_ASSETS:
        shutil.copyfile(viewer_dir / rel, out_dir / rel)
    for rel in (DECK_JS, "vendor/deck.gl-LICENSE"):
        shutil.copyfile(viewer_dir / rel, out_dir / rel)
    nav = sub.load(out_dir)
    out.write_text(page(index, nav, sites_dir=out_dir, address_bar=address_bar))
    home.write(out_dir, index, nav, frame_ext)  # index.html is the Home page
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build output/sites/index.html from index.json.")
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    a = ap.parse_args(argv)
    print(write_page(json.loads(a.index.read_text()), a.index.parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
