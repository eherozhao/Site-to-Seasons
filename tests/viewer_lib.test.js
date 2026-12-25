// Viewer/lib.js, the page logic without the DOM or deck.gl.
// Run by tests/test_viewer.py (node --test), with S2S_PARCEL pointing at the
// staged parcel.geojson (the real Spheres parcel).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const S2S = require(path.join(__dirname, "..", "viewer", "lib.js"));
// The real Spheres parcel, as s2s.viewer stages it (EPSG:4326).
const parcel = JSON.parse(fs.readFileSync(process.env.S2S_PARCEL, "utf8"));

const META = {
  corners_lonlat: [[-122.3402, 47.6153], [-122.3402, 47.6164], [-122.3386, 47.6164], [-122.3386, 47.6153]],
  vmin: 0,
  vmax: 15,
  units: "hours/day",
  colour_stops: [[0, [33, 30, 92]], [0.5, [33, 145, 140]], [1, [253, 231, 37]]],
  images: { annual: "sun_hours_annual.png", "1": "sun_hours_m01.png", "12": "sun_hours_m12.png" },
};

test("render file names match the render step's render_<season>_y<years>.png", () => {
  assert.equal(S2S.renderPath("summer", 10), "render/render_summer_y10.png");
  assert.equal(S2S.renderPath("winter", "0"), "render/render_winter_y0.png");
});

test("the sun-hours image follows the month selector, annual by default", () => {
  assert.equal(S2S.sunHoursImage(META, "annual"), "sun_hours/sun_hours_annual.png");
  assert.equal(S2S.sunHoursImage(META, ""), "sun_hours/sun_hours_annual.png");
  assert.equal(S2S.sunHoursImage(META, 1), "sun_hours/sun_hours_m01.png");
  assert.equal(S2S.sunHoursImage(META, "12"), "sun_hours/sun_hours_m12.png");
  assert.equal(S2S.sunHoursImage(META, 7), null); // not listed in META
});

test("the raster is placed on the lon/lat corners summarize wrote", () => {
  assert.deepEqual(S2S.bitmapBounds(META), META.corners_lonlat);
});

test("the legend is a CSS gradient of the summarize colour stops", () => {
  assert.equal(
    S2S.legendGradient(META),
    "linear-gradient(to right, rgb(33,30,92) 0%, rgb(33,145,140) 50%, rgb(253,231,37) 100%)",
  );
});

test("hasWebGL asks a canvas for a webgl2 context", () => {
  const doc = (ctx) => ({ createElement: () => ({ getContext: (k) => (k === "webgl2" ? ctx : null) }) });
  assert.equal(S2S.hasWebGL(doc({})), true);
  assert.equal(S2S.hasWebGL(doc(null)), false);
  assert.equal(S2S.hasWebGL({ createElement: () => { throw new Error("no"); } }), false);
});

// ---------------------------------------------------------------- Alignment

const W = 720;
const H = 480;
const MARGIN = 32;
const ring = () => S2S.parcelRing(parcel);
const view = () => S2S.fitView(S2S.parcelFrame(ring()), W, H, MARGIN);

// The angle of a screen segment from the horizontal, folded into [0, 90).
function screenAngle(a, b) {
  const deg = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI;
  return ((deg % 90) + 90) % 90;
}

test("the parcel ring is the outer ring of the staged polygon", () => {
  const r = ring();
  assert.equal(r.length, 9);
  assert.deepEqual(r[0], r[r.length - 1]);
});

test("the bearing comes from the parcel: about 41-44 degrees for the Spheres block", () => {
  const b = S2S.parcelBearing(ring());
  assert.ok(b > -90 && b <= 90, String(b));
  assert.ok(b > 40 && b < 45, String(b)); // street grid rotation plus the 2926 grid's 1.1 degrees
});

test("the bearing follows the geometry, not a constant", () => {
  // The same parcel turned 20 degrees about its first vertex turns the bearing by 20 degrees.
  const r = ring();
  const [lon0, lat0] = r[0];
  const k = Math.cos((lat0 * Math.PI) / 180);
  const t = (20 * Math.PI) / 180;
  const turned = r.map(([lon, lat]) => {
    const x = (lon - lon0) * k;
    const y = lat - lat0;
    // clockwise by t: azimuths grow by 20 degrees
    return [lon0 + (x * Math.cos(t) + y * Math.sin(t)) / k, lat0 - x * Math.sin(t) + y * Math.cos(t)];
  });
  const d = S2S.parcelBearing(turned) - S2S.parcelBearing(r);
  assert.ok(Math.abs(d - 20) < 0.5, String(d));
});

test("at the fitted bearing every parcel edge is horizontal or vertical on screen", () => {
  const v = view();
  const project = S2S.projector(v, W, H);
  const pts = ring().map(project);
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = screenAngle(pts[i], pts[i + 1]);
    assert.ok(a < 0.5 || a > 89.5, "edge " + i + " is " + a + " degrees off the screen axes");
  }
});

test("the long axis of the parcel lies across the screen", () => {
  const f = S2S.parcelFrame(ring());
  assert.ok(f.width > f.height, JSON.stringify(f));
  assert.ok(f.width > 50 && f.width < 60, String(f.width)); // ~55 m by ~33 m
  assert.ok(f.height > 30 && f.height < 36, String(f.height));
});

test("the view fits the parcel with the margin, not the raster box", () => {
  const v = view();
  const project = S2S.projector(v, W, H);
  const xs = ring().map((p) => project(p)[0]);
  const ys = ring().map((p) => project(p)[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  assert.ok(x0 >= MARGIN - 1 && x1 <= W - MARGIN + 1, [x0, x1].join());
  assert.ok(y0 >= MARGIN - 1 && y1 <= H - MARGIN + 1, [y0, y1].join());
  // tight: the parcel touches the margin on one axis
  const slackX = x0 - MARGIN + (W - MARGIN - x1);
  const slackY = y0 - MARGIN + (H - MARGIN - y1);
  assert.ok(Math.min(slackX, slackY) < 2, [slackX, slackY].join());
  // centred on the parcel
  assert.ok(Math.abs((x0 + x1) / 2 - W / 2) < 1 && Math.abs((y0 + y1) / 2 - H / 2) < 1);
  assert.equal(v.pitch, 0);
  assert.equal(v.bearing, S2S.parcelBearing(ring()));
  // the raster box (META) does not fit at this zoom: the view is the parcel's, not the raster's
  const rx = META.corners_lonlat.map((p) => project(p)[0]);
  assert.ok(Math.max(...rx) - Math.min(...rx) > W - 2 * MARGIN);
});

test("the projector agrees with Web Mercator at the view zoom (512 px tiles)", () => {
  const v = view();
  const project = S2S.projector(v, W, H);
  const c = project([v.longitude, v.latitude]);
  assert.ok(Math.abs(c[0] - W / 2) < 1e-6 && Math.abs(c[1] - H / 2) < 1e-6);
  // 1 m east at bearing 0 is 2^zoom * 512 / (2 pi R cos lat) pixels to the right
  const flat = S2S.projector({ ...v, bearing: 0 }, W, H);
  const dLon = 1 / (6378137 * Math.cos((v.latitude * Math.PI) / 180)) * (180 / Math.PI);
  const px = flat([v.longitude + dLon, v.latitude])[0] - W / 2;
  const want = (512 * 2 ** v.zoom) / (2 * Math.PI * 6378137 * Math.cos((v.latitude * Math.PI) / 180));
  assert.ok(Math.abs(px / want - 1) < 1e-3, px + " vs " + want);
});

test("the north arrow turns against the map bearing", () => {
  assert.equal(S2S.northArrowAngle(42), -42);
  assert.equal(S2S.northArrowAngle(0), 0);
});

test("the dimming mask covers the raster with the parcel cut out", () => {
  const poly = S2S.dimPolygon(META, ring());
  assert.equal(poly.length, 2);
  assert.deepEqual(poly[0].slice(0, 4), META.corners_lonlat);
  assert.deepEqual(poly[1], ring());
});

test("the fallback canvas places the raster image on its projected corners", () => {
  const v = view();
  const project = S2S.projector(v, W, H);
  const [a, b, c, d, e, f] = S2S.imageTransform(META, project, 247, 244);
  const apply = (x, y) => [a * x + c * y + e, b * x + d * y + f];
  const near = (p, q) => Math.abs(p[0] - q[0]) < 1e-6 && Math.abs(p[1] - q[1]) < 1e-6;
  assert.ok(near(apply(0, 244), project(META.corners_lonlat[0]))); // bottom-left
  assert.ok(near(apply(0, 0), project(META.corners_lonlat[1]))); // top-left
  assert.ok(near(apply(247, 0), project(META.corners_lonlat[2]))); // top-right
});

// ---------------------------------------------------------------- The shade answer

const SUN = {
  pixels: 7235,
  medianAnnual: 2.5,
  medianGrowing: 4.67,
  growingMonths: [4, 5, 6, 7, 8, 9],
  thresholds: { partSun: 3, fullSun: 6 },
  shares: { fullSun: 0.251, partSun: 0.39, shade: 0.359 },
};

test("the shade answer names the class of the parcel's median growing-season sun", () => {
  const a = S2S.shadeAnswer(SUN);
  assert.equal(a.verdict, "Part sun");
  assert.match(a.line, /4\.7 h/);
  assert.match(a.line, /Apr.Sep/);
  assert.deepEqual(a.tiles.map((t) => t.value), ["2.5 h", "25%", "39%", "36%"]);
  assert.equal(S2S.shadeAnswer({ ...SUN, medianGrowing: 7 }).verdict, "Full sun");
  assert.equal(S2S.shadeAnswer({ ...SUN, medianGrowing: 1.5 }).verdict, "Shade");
});

test("the shares on the tiles add up to 100%", () => {
  const a = S2S.shadeAnswer({ ...SUN, shares: { fullSun: 0.335, partSun: 0.335, shade: 0.33 } });
  const sum = a.tiles.slice(1).reduce((s, t) => s + parseInt(t.value, 10), 0);
  assert.equal(sum, 100);
});

test("without a sun summary the answer says not yet", () => {
  const a = S2S.shadeAnswer(null);
  assert.equal(a.verdict, null);
  assert.match(a.line, /not yet/i);
  assert.deepEqual(a.tiles, []);
});

// ---------------------------------------------------------------- North up by default, Align to parcel

const extentPx = (v) => {
  const project = S2S.projector(v, W, H);
  const xs = ring().map((p) => project(p)[0]);
  const ys = ring().map((p) => project(p)[1]);
  return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
};

test("the map opens north up", () => {
  assert.equal(S2S.DEFAULT_ALIGN, "north");
  assert.equal(S2S.alignBearing(ring(), S2S.DEFAULT_ALIGN), 0);
  const v = S2S.alignedView(ring(), S2S.DEFAULT_ALIGN, W, H, MARGIN);
  assert.equal(v.bearing, 0);
  assert.equal(v.pitch, 0);
});

test("the north-up view fits the parcel's north-up box with the margin", () => {
  const v = S2S.alignedView(ring(), S2S.DEFAULT_ALIGN, W, H, MARGIN);
  const [x0, x1, y0, y1] = extentPx(v);
  assert.ok(x0 >= MARGIN - 1 && x1 <= W - MARGIN + 1, [x0, x1].join());
  assert.ok(y0 >= MARGIN - 1 && y1 <= H - MARGIN + 1, [y0, y1].join());
  // tight on one axis, so the parcel fills the frame
  const slackX = x0 - MARGIN + (W - MARGIN - x1);
  const slackY = y0 - MARGIN + (H - MARGIN - y1);
  assert.ok(Math.min(slackX, slackY) < 2, [slackX, slackY].join());
  assert.ok(Math.abs((x0 + x1) / 2 - W / 2) < 1 && Math.abs((y0 + y1) / 2 - H / 2) < 1);
  // the frame is the north-up bounding box, which is larger than the turned one
  const north = S2S.parcelFrame(ring(), 0);
  const turned = S2S.parcelFrame(ring());
  assert.equal(north.bearing, 0);
  assert.ok(north.width * north.height > turned.width * turned.height);
});

test("the raster's square sits square in the north-up frame", () => {
  // META's corners are a lon/lat box: at bearing 0 its left and top edges are screen-vertical and -horizontal.
  const project = S2S.projector(S2S.alignedView(ring(), "north", W, H, MARGIN), W, H);
  const p = META.corners_lonlat.map(project);
  assert.ok(Math.abs(p[0][0] - p[1][0]) < 1e-6 && Math.abs(p[1][1] - p[2][1]) < 1e-6);
});

test("Align to parcel toggles to the parcel bearing and back to north up", () => {
  const on = S2S.toggleAlign(S2S.DEFAULT_ALIGN);
  assert.equal(on, "parcel");
  assert.equal(S2S.alignBearing(ring(), on), S2S.parcelBearing(ring()));
  const v = S2S.alignedView(ring(), on, W, H, MARGIN);
  assert.equal(v.bearing, S2S.parcelBearing(ring()));
  assert.deepEqual(v, view()); // the same fit The viewer opened with
  const off = S2S.toggleAlign(on);
  assert.equal(off, "north");
  assert.equal(S2S.alignedView(ring(), off, W, H, MARGIN).bearing, 0);
});

test("the button label says which way the map is turned", () => {
  const n = S2S.alignButton("north");
  const p = S2S.alignButton("parcel");
  assert.equal(n.pressed, false);
  assert.equal(p.pressed, true);
  assert.match(n.label, /align to parcel/i);
  assert.match(n.label, /off|north up/i);
  assert.match(p.label, /align to parcel/i);
  assert.match(p.label, /on/i);
  assert.notEqual(n.label, p.label);
});

test("the north arrow points true north in both modes", () => {
  assert.equal(S2S.northArrowAngle(S2S.alignBearing(ring(), "north")), 0);
  const b = S2S.alignBearing(ring(), "parcel");
  assert.equal(S2S.northArrowAngle(b), -b);
});

test("the map caption is right in both modes", () => {
  const n = S2S.orientationNote(0);
  assert.match(n, /north is up/i);
  assert.doesNotMatch(n, /left of up|right of up/);
  const b = S2S.parcelBearing(ring());
  const p = S2S.orientationNote(b);
  assert.match(p, new RegExp("North is " + Math.round(b) + "\u00b0 left of up"));
  assert.match(S2S.orientationNote(-30), /30\u00b0 right of up/);
});

// ---------------------------------------------------------------- Full colour, optional dim toggle

test("the map opens in full colour: no dim layer, the outline on top", () => {
  assert.equal(S2S.DEFAULT_DIM, false);
  const ids = S2S.mapLayerIds({ raster: true, parcel: true, dim: S2S.DEFAULT_DIM });
  assert.deepEqual(ids, ["sun-hours", "parcel-halo", "parcel"]);
  assert.equal(S2S.dimColour(S2S.DEFAULT_DIM)[3], 0);
});

test("Dim outside parcel on restores the wash under the outline", () => {
  const on = S2S.toggleDim(S2S.DEFAULT_DIM);
  assert.equal(on, true);
  const ids = S2S.mapLayerIds({ raster: true, parcel: true, dim: on });
  assert.deepEqual(ids, ["sun-hours", "dim", "parcel-halo", "parcel"]);
  assert.deepEqual(S2S.dimColour(on), [246, 247, 244, 205]);
  assert.equal(S2S.toggleDim(on), false);
});

test("without a raster or a parcel there is nothing to dim", () => {
  assert.deepEqual(S2S.mapLayerIds({ raster: false, parcel: true, dim: true }), ["parcel-halo", "parcel"]);
  assert.deepEqual(S2S.mapLayerIds({ raster: true, parcel: false, dim: true }), ["sun-hours"]);
});

test("the dim button label and pressed state say whether it is on", () => {
  const off = S2S.dimButton(false);
  const on = S2S.dimButton(true);
  assert.equal(off.pressed, false);
  assert.equal(on.pressed, true);
  assert.match(off.label, /dim outside parcel: off/i);
  assert.match(on.label, /dim outside parcel: on/i);
});

test("the caption mentions dimming only when the toggle is on", () => {
  const off = S2S.mapNote(S2S.orientationNote(0), false);
  assert.match(off, /north is up/i);
  assert.doesNotMatch(off, /dimmed/);
  const on = S2S.mapNote(S2S.orientationNote(0), true);
  assert.match(on, /north is up\. Sun outside the parcel is dimmed\./i);
  assert.match(S2S.mapNote(S2S.orientationNote(S2S.parcelBearing(ring())), false), /left of up/);
});

// ------------------------------------------------------------ Region map

// ------------------------------------------------------------ Titles and the back link

test("a batch site is titled by its place name, then neighbourhood and city, PIN as small print", () => {
  const h = S2S.siteHeader({ name: "King County parcel 1249700185", address: "2101 N NORTHLAKE WAY, Seattle, WA, 98103",
    pin: "1249700185", title: "Gas Works Park", place: "Wallingford, Seattle", street: "2101 N Northlake Way",
    named: true, back: "../../index.html" });
  assert.deepEqual(h, { title: "Gas Works Park", place: "Wallingford, Seattle", address: "2101 N Northlake Way",
    pin: "Parcel 1249700185", back: "../../index.html" });
});

test("a batch site without a name is titled by its street, with no address line repeating it", () => {
  const h = S2S.siteHeader({ name: "TCAD parcel 0219160515", address: "4612 BERKMAN DR, AUSTIN, TX, 78723",
    pin: "0219160515", title: "4612 Berkman Dr", place: "Mueller, Austin", street: "4612 Berkman Dr",
    named: false, back: "../../index.html" });
  assert.equal(h.title, "4612 Berkman Dr");
  assert.equal(h.place, "Mueller, Austin");
  assert.equal(h.address, "");
  assert.equal(h.pin, "Parcel 0219160515");
});

test("the single-site demo keeps its name and address and has no back link", () => {
  const h = S2S.siteHeader({ name: "Amazon Spheres block", address: "2111 7TH AVE, Seattle, WA, 98121",
    pin: "0660000220", back: null });
  assert.deepEqual(h, { title: "Amazon Spheres block", place: "", address: "2111 7TH AVE, Seattle, WA, 98121",
    pin: "Parcel 0660000220", back: null });
  assert.equal(S2S.siteHeader({ name: "Denny Park", address: "100 DEXTER AVE N", pin: "1" }).back, null);
});

test("a mostly-building site has no planting to show; older viewer.json files are designed", () => {
  assert.deepEqual(S2S.gardenState({ garden: { designed: false, note: "Mostly building — no garden to design" } }),
    { designed: false, note: "Mostly building — no garden to design" });
  assert.deepEqual(S2S.gardenState({ garden: { designed: true, note: null } }), { designed: true, note: "" });
  assert.deepEqual(S2S.gardenState({}), { designed: true, note: "" });
});

// ---------------------------------------------------------------- The address bar

test("the plan layer sits under the parcel outline", () => {
  assert.deepEqual(S2S.mapLayerIds({ raster: true, parcel: true, dim: false, plan: true }),
    ["sun-hours", "plan", "parcel-halo", "parcel"]);
  assert.deepEqual(S2S.mapLayerIds({ raster: false, parcel: true, dim: true, plan: true }), ["plan", "parcel-halo", "parcel"]);
});

test("While the scrubber plays the colour map stays under the moving shadows", () => {
  assert.deepEqual(S2S.mapLayerIds({ raster: true, shadows: true, parcel: true, dim: true, plan: true }),
    ["sun-hours", "shadow-a", "shadow-b", "dim", "plan", "parcel-halo", "parcel"]);
  assert.deepEqual(S2S.mapLayerIds({ raster: false, shadows: true, parcel: true, dim: true, plan: false }),
    ["shadow-a", "shadow-b", "dim", "parcel-halo", "parcel"]);
  assert.deepEqual(S2S.mapLayerIds({ raster: true, shadows: false, parcel: false }), ["sun-hours"]);
});

test("plan colours: one per category, hardscape grey, the viewpoint hidden", () => {
  const c = (p) => S2S.planColour({ properties: p });
  assert.notDeepEqual(c({ kind: "planting", category: "perennial" }), c({ kind: "planting", category: "groundcover" }));
  assert.equal(c({ kind: "planting", category: "canopy_tree" }).length, 4);
  assert.deepEqual(c({ kind: "hardscape" }).slice(0, 3), [150, 140, 125]);
  assert.equal(c({ kind: "viewpoint" })[3], 0);
  assert.equal(c({ kind: "planting", category: "mystery" }).length, 4);
});

test("the live banner shows the phase, step progress and Cancel while it runs", () => {
  const live = {
    state: "rendering", label: "Plan ready; making the sun maps and renders… shade 90/180", cancelable: true,
    progress: { shade: { done: 90, total: 180 }, summarize: { done: 0, total: 1 }, render: { done: 3, total: 12 } },
    timings: { fast: 41.2 }, outputs: 0,
  };
  const b = S2S.liveBanner(live);
  assert.equal(b.show, true);
  assert.equal(b.busy, true);
  assert.equal(b.cancel, true);
  assert.match(b.text, /making the sun maps/);
  assert.deepEqual(b.rows.map((r) => [r.label, r.text, r.pct]),
    [["Shade", "90/180", 50], ["Summarize", "0/1", 0], ["Render", "3/12", 25]]);
  assert.match(b.note, /41 s/);
});

test("the live banner before the renders, when done, and with no live.json", () => {
  const fast = S2S.liveBanner({ state: "scene", label: "Plan ready; building the Blender scene…", cancelable: true,
    progress: { shade: { done: 0, total: 180 } }, timings: {} });
  assert.equal(fast.busy, true);
  assert.match(fast.text, /Then the sun maps and renders/);
  const done = S2S.liveBanner({ state: "done", label: "Done", cancelable: false, progress: {}, timings: { fast: 40, render: 400, total: 470 } });
  assert.equal(done.busy, false);
  assert.equal(done.cancel, false);
  assert.match(done.note, /7 min 50 s/);
  assert.equal(S2S.liveBanner(null).show, false);
  const gathering = S2S.liveBanner({ state: "gathering", label: "Downloading the results…", progress: {}, timings: {} });
  assert.equal(gathering.text, "Downloading the results…");
  const failed = S2S.liveBanner({ state: "failed", label: "Failed: the job ended FAILED", progress: {}, timings: {} });
  assert.equal(failed.tone, "error");
});

test("The live banner adds prepare, and stylize only when the job has it", () => {
  const base = { state: "rendering", label: "x", cancelable: true, timings: {} };
  const off = S2S.liveBanner({ ...base, progress: { prepare: { done: 1, total: 1 }, shade: { done: 9, total: 180 },
    summarize: { done: 0, total: 1 }, render: { done: 0, total: 12 }, stylize: { done: 0, total: 0 } } });
  assert.deepEqual(off.rows.map((r) => r.label), ["Prepare", "Shade", "Summarize", "Render"]);
  const on = S2S.liveBanner({ ...base, progress: { prepare: { done: 1, total: 1 }, shade: { done: 180, total: 180 },
    summarize: { done: 1, total: 1 }, render: { done: 12, total: 12 }, stylize: { done: 6, total: 12 } } });
  assert.deepEqual(on.rows.map((r) => [r.label, r.text]).slice(-1), [["AI stylize", "6/12"]]);
});

test("the stylized image of a frame", () => {
  const index = { stylized: { summer: { 10: "stylize/stylized_summer_y10.png", 0: null } } };
  assert.equal(S2S.stylizedFor(index, "summer", 10), "stylize/stylized_summer_y10.png");
  assert.equal(S2S.stylizedFor(index, "summer", 0), null);
  assert.equal(S2S.stylizedFor({}, "summer", 10), null); // a viewer.json from before the pipeline
});

test("the live banner names the address form the lookup used", () => {
  const b = S2S.liveBanner({ state: "plan", label: "Drawing the planting plan…", notice: "Found it as 123 C NW EXAMPLE ST.",
    progress: {}, timings: { fast: 41 } });
  assert.equal(b.note, "Found it as 123 C NW EXAMPLE ST. · plan 41 s");
  assert.equal(S2S.liveBanner({ state: "plan", label: "x", progress: {}, timings: {} }).note, "");
});

test("the live banner carries the lot notice, but not for an open or mostly-building lot", () => {
  const reason = "This lot is tightly enclosed by buildings, so we'll show your garden from above instead of at eye level.";
  const b = S2S.liveBanner({ state: "scene", label: "Plan ready", progress: {}, timings: {},
    lot: { verdict: "tight", badge: "Tight lot", reason: reason } });
  assert.deepEqual(b.lot, { verdict: "tight", badge: "Tight lot", text: reason });
  const small = S2S.lotNotice({ verdict: "little_garden", badge: "Small garden",
    reason: "Only 54 m² is open ground: expect a small courtyard planting." });
  assert.match(small.text, /54 m²/);
  assert.equal(S2S.lotNotice({ verdict: "ok", reason: "open" }), null);
  assert.equal(S2S.lotNotice({ verdict: "mostly_building", reason: "Mostly building" }), null);
  assert.equal(S2S.liveBanner({ state: "rendering", label: "x", progress: {}, timings: {} }).lot, null);
});

// ------------------------------------------------------------ The render pop-out

const LB_INDEX = {
  site: { title: "Kerry Park", place: "Queen Anne, Seattle", pin: "1234567890" },
  seasons: ["spring", "summer", "fall", "winter"],
  years: ["0", "3", "10"],
  renders: {
    spring: { "0": "render/render_spring_y0.png", "3": "render/render_spring_y3.png", "10": "render/render_spring_y10.png" },
    summer: { "0": "render/render_summer_y0.png", "3": null, "10": "render/render_summer_y10.png" },
    fall: { "0": null, "3": null, "10": null },
    winter: { "0": "render/render_winter_y0.png", "3": null, "10": null },
  },
  garden: { designed: true, note: null },
};

test("the pop-out button shows only when the shown render exists", () => {
  assert.equal(S2S.canPopOut(LB_INDEX, "summer", "10"), true);
  assert.equal(S2S.canPopOut(LB_INDEX, "summer", "3"), false); // "not yet"
  assert.equal(S2S.canPopOut(LB_INDEX, "fall", "0"), false);
  const building = Object.assign({}, LB_INDEX, { garden: { designed: false, note: "Mostly building" } });
  assert.equal(S2S.canPopOut(building, "summer", "10"), false); // mostly building: no render, no button
  assert.equal(S2S.canPopOut(null, "summer", "10"), false);
  assert.equal(S2S.canPopOut({ renders: {} }, "summer", "10"), false);
});

test("the lightbox opens on the page's frame, at the full-size source, and closes", () => {
  const lb = S2S.lightboxOpen(LB_INDEX, { season: "summer", years: "10" });
  assert.equal(lb.open, true);
  assert.equal(lb.src, "render/render_summer_y10.png"); // the same 1920x1080 PNG, not a thumbnail
  assert.equal(lb.kind, "blender");
  assert.equal(lb.season, "summer");
  assert.equal(lb.years, "10");
  assert.equal(S2S.lightboxOpen(LB_INDEX, { season: "summer", years: "3" }), null);
  const closed = S2S.lightboxReduce(lb, { type: "close" }, LB_INDEX);
  assert.equal(closed.open, false);
  assert.equal(S2S.lightboxReduce(closed, { type: "season", value: "spring" }, LB_INDEX).open, false);
});

test("the lightbox caption names the site, season, year and the kind of frame", () => {
  const lb = S2S.lightboxOpen(LB_INDEX, { season: "summer", years: "10" });
  assert.equal(S2S.lightboxCaption(LB_INDEX, lb), "Kerry Park · Summer (Jun 21) · Year 10 · Blender render");
  const y0 = S2S.lightboxOpen(LB_INDEX, { season: "spring", years: "0" });
  assert.equal(S2S.lightboxCaption(LB_INDEX, y0), "Kerry Park · Spring (Mar 20) · Year 0, planting · Blender render");
  // The single-site demo has a name, not a title; names come before the PIN, which is never in the caption.
  const demo = Object.assign({}, LB_INDEX, { site: { name: "Amazon Spheres", address: "2111 7th Ave", pin: "0659000005" } });
  assert.match(S2S.lightboxCaption(demo, lb), /^Amazon Spheres · /);
  assert.doesNotMatch(S2S.lightboxCaption(demo, lb), /0659000005/);
});

test("AI-stylized frames are offered only when viewer.json lists them", () => {
  assert.equal(S2S.hasStylized(LB_INDEX), false);
  const lb = S2S.lightboxOpen(LB_INDEX, { season: "summer", years: "10" });
  assert.equal(S2S.lightboxReduce(lb, { type: "kind", value: "stylized" }, LB_INDEX).kind, "blender");
  const st = Object.assign({}, LB_INDEX, { stylized: { summer: { "10": "stylize/stylized_summer_y10.png" } } });
  assert.equal(S2S.hasStylized(st), true);
  const s = S2S.lightboxReduce(lb, { type: "kind", value: "stylized" }, st);
  assert.equal(s.kind, "stylized");
  assert.equal(s.src, "stylize/stylized_summer_y10.png");
  assert.match(S2S.lightboxCaption(st, s), / · AI-stylized$/);
  // Stepping to a frame with no stylized version falls back to the Blender render and says so.
  const back = S2S.lightboxReduce(s, { type: "years", value: "0" }, st);
  assert.equal(back.src, "render/render_summer_y0.png");
  assert.equal(back.kind, "blender");
  assert.match(S2S.lightboxCaption(st, back), / · Blender render$/);
});

test("lightbox keys: arrows step season and year like the page selectors, F full screen, Esc close", () => {
  const at = { season: "summer", years: "3" };
  assert.deepEqual(S2S.lightboxKey("ArrowRight", at, LB_INDEX), { type: "season", value: "fall" });
  assert.deepEqual(S2S.lightboxKey("ArrowLeft", at, LB_INDEX), { type: "season", value: "spring" });
  assert.deepEqual(S2S.lightboxKey("ArrowLeft", { season: "spring", years: "3" }, LB_INDEX), { type: "season", value: "winter" });
  assert.deepEqual(S2S.lightboxKey("ArrowRight", { season: "winter", years: "3" }, LB_INDEX), { type: "season", value: "spring" });
  assert.deepEqual(S2S.lightboxKey("ArrowUp", at, LB_INDEX), { type: "years", value: "10" });
  assert.deepEqual(S2S.lightboxKey("ArrowDown", at, LB_INDEX), { type: "years", value: "0" });
  assert.equal(S2S.lightboxKey("ArrowUp", { season: "summer", years: "10" }, LB_INDEX), null); // the last year stays
  assert.equal(S2S.lightboxKey("ArrowDown", { season: "summer", years: "0" }, LB_INDEX), null);
  assert.deepEqual(S2S.lightboxKey("f", at, LB_INDEX), { type: "fullscreen" });
  assert.deepEqual(S2S.lightboxKey("F", at, LB_INDEX), { type: "fullscreen" });
  assert.deepEqual(S2S.lightboxKey("Escape", at, LB_INDEX), { type: "close" });
  assert.equal(S2S.lightboxKey("x", at, LB_INDEX), null);
});

test("stepping inside the lightbox to a frame not yet rendered says so instead of showing nothing", () => {
  const lb = S2S.lightboxOpen(LB_INDEX, { season: "summer", years: "10" });
  const fall = S2S.lightboxReduce(lb, { type: "season", value: "fall" }, LB_INDEX);
  assert.equal(fall.open, true);
  assert.equal(fall.src, null);
  assert.equal(S2S.lightboxCaption(LB_INDEX, fall), "Kerry Park · Fall (Sep 22) · Year 10 · not rendered yet");
  assert.equal(S2S.lightboxReduce(fall, { type: "season", value: "nope" }, LB_INDEX).season, "fall");
});

test("frameVisibility: render and stylized frames never show under the 3D canvas", () => {
  const S = require("../viewer/lib.js");
  const cases = [
    [{ tab: "render", designed: true, stylized: true }, { render: true, stylized: true, view3d: false, video: false }],
    [{ tab: "render", designed: true, stylized: false }, { render: true, stylized: false, view3d: false, video: false }],
    [{ tab: "3d", designed: true, stylized: true }, { render: false, stylized: false, view3d: true, video: false }],
    [{ tab: "3d", designed: true, stylized: true, failed3d: true }, { render: true, stylized: true, view3d: true, video: false }],
    [{ tab: "video", designed: true, stylized: true }, { render: false, stylized: false, view3d: false, video: true }],
    [{ tab: "render", designed: false, stylized: true }, { render: false, stylized: false, view3d: false, video: false }],
    [{ designed: true, stylized: true }, { render: true, stylized: true, view3d: false, video: false }],
  ];
  for (const [opts, want] of cases) assert.deepEqual(S.frameVisibility(opts), want, JSON.stringify(opts));
});
