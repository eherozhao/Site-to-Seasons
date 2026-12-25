// The demo page logic (viewer/demo_lib.js), run by tests/test_demo.py with node --test.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const D = require("../viewer/demo_lib.js");

const scrub = {
  months: [6, 12], hours: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], width: 4, height: 3, frames: 15,
  images: { 6: "shade_m06.png", 12: "shade_m12.png" }, day: 15,
  sun: { 6: Array.from({ length: 15 }, (_, i) => [60 + 15 * i, i < 14 ? 5 + 4 * i : -1]), 12: Array.from({ length: 15 }, (_, i) => [100 + 10 * i, i > 1 && i < 11 ? 10 : -5]) },
};

test("scrubber frames: index, sprite row, cross-fade and clamping", () => {
  const f = D.scrubFrame(scrub, 6, 6);
  assert.equal(f.index, 0); assert.equal(f.y, 0); assert.equal(f.clock, "06:00"); assert.equal(f.image, "shade_m06.png");
  const g = D.scrubFrame(scrub, 6, 12.5);
  assert.equal(g.index, 6); assert.equal(g.next, 7); assert.equal(g.y, 18); assert.ok(Math.abs(g.mix - 0.5) < 1e-9);
  assert.equal(g.clock, "12:30"); assert.ok(Math.abs(g.azimuth - 157.5) < 1e-9);
  const last = D.scrubFrame(scrub, 6, 23);
  assert.equal(last.index, 14); assert.equal(last.mix, 0); assert.equal(last.y, 42);
  assert.equal(D.scrubFrame(scrub, 6, 3).index, 0);
  assert.equal(D.scrubFrame(scrub, 3, 12), null); // no sprite for March
  assert.equal(D.scrubFrame(null, 6, 12), null);
  assert.equal(D.hasScrub({ months: [] }), false);
});

test("scrubber readout, play head and month choice", () => {
  assert.equal(D.sunReadout(D.scrubFrame(scrub, 6, 9)), "09:00 · sun az 105°, alt 17°");
  assert.equal(D.sunReadout(D.scrubFrame(scrub, 6, 20)), "20:00 · sun below the horizon");
  assert.equal(D.scrubAdvance(scrub, 10, 1, 2), 12);
  assert.equal(D.scrubAdvance(scrub, 19.5, 1, 2), 6); // wraps to the morning
  assert.equal(D.scrubMonth(scrub, 6), 6);
  assert.equal(D.scrubMonth(scrub, 11), 12);
  assert.equal(D.scrubMonth(null, 6), null);
});

test("hover card: species, category, sun, size at the year and the reason", () => {
  const f = { properties: { kind: "planting", category: "canopy_tree", categoryLabel: "Canopy tree", habit: "conifer",
    species: "Pseudotsuga menziesii (Douglas fir)", sun_hours: 3.5, reason: "a dark evergreen backdrop",
    size: { 0: [2.4, 0.72], 3: [4.95, 1.49], 10: [12, 3.6] } } };
  const c = D.hoverCard(f, 10);
  assert.equal(c.title, "Pseudotsuga menziesii (Douglas fir)");
  assert.deepEqual(c.lines, ["Canopy tree · conifer", "3.5 h of sun a day, April to September",
    "Year 10: 12 m tall, 3.6 m across", "a dark evergreen backdrop"]);
  assert.equal(D.hoverCard(f, 0).lines[2], "Year 0: 2.4 m tall, 0.7 m across");
  assert.equal(D.hoverCard({ properties: { kind: "viewpoint" } }, 10), null);
  const esc = (s) => s.replace(/</g, "&lt;");
  const bad = { properties: { kind: "planting", category: "shrub", species: "<script>" } };
  assert.ok(D.hoverHtml(D.hoverCard(bad, 3), esc).startsWith("<b>&lt;script>"));
});

test("before/after slider: modes from the frames that exist, keys move the divider", () => {
  const r = (s, y) => "render/render_" + s + "_y" + y + ".png";
  const index = { renders: { summer: { 0: r("summer", 0), 10: r("summer", 10) }, winter: { 10: r("winter", 10) } },
    stylized: { summer: { 10: "stylize/stylized_summer_y10.png" } } };
  assert.deepEqual(D.compareModes(index, "summer", 10).map((m) => m.id), ["season", "years", "stylized"]);
  assert.deepEqual(D.compareModes(index, "summer", 0).map((m) => m.id), ["years"]);
  assert.deepEqual(D.compareModes({ renders: {} }, "summer", 10), []);
  const m = D.compareModes(index, "summer", 10)[2];
  assert.equal(m.left.label, "Blender render"); assert.equal(m.right.label, "AI-stylized");
  assert.equal(D.sliderKey(50, "ArrowRight"), 55);
  assert.equal(D.sliderKey(2, "ArrowLeft"), 0);
  assert.equal(D.sliderKey(90, "PageUp"), 100);
  assert.equal(D.sliderKey(40, "Home"), 0);
  assert.equal(D.sliderKey(40, "End"), 100);
  assert.equal(D.sliderKey(40, "a"), null);
});

test("fly-over: warm palette, columns by sun, one view per city", () => {
  assert.deepEqual(D.sunColour(3, 3, 10), [90, 24, 70]);
  assert.deepEqual(D.sunColour(10, 3, 10), [255, 195, 0]);
  assert.ok(D.columnHeight(10) > D.columnHeight(4));
  const sites = [{ city: "seattle", cityName: "Seattle", lon: -122.36, lat: 47.63, sun: 9.5 },
    { city: "seattle", cityName: "Seattle", lon: -122.30, lat: 47.60, sun: 4.3 },
    { city: "austin", cityName: "Austin", lon: -97.7, lat: 30.3, sun: 10.3 }];
  assert.deepEqual(D.sunRange(sites), [4, 11]);
  const v = D.cityViews(sites, 400, 600);
  assert.deepEqual(v.map((c) => c.id), ["seattle", "austin"]);
  assert.ok(v[0].view.longitude > -122.36 && v[0].view.longitude < -122.30);
  assert.ok(v[0].view.zoom >= 9 && v[0].view.zoom <= 14);
});

test("map panel height follows the raster's aspect within limits", () => {
  assert.equal(D.mapHeight(846, 312, 1920, 600, 973), 708); // Gas Works Park: shorter than the screen
  assert.equal(D.mapHeight(846, 312, 1280, 600, 613), 600); // clamped to the minimum
  assert.equal(D.mapHeight(281, 277, 1920, 600, 973), 973); // Kerry Park, square: the full height
  assert.equal(D.mapHeight(0, 0, 1280, 600, 900), 900);
});

test("fly-over still chart without WebGL2: a linked bar per site, escaped, one panel per city", () => {
  const sites = [{ city: "seattle", cityName: "Seattle", sun: 9.5, title: "Kerry <Park>", viewer: "seattle/1/index.html" },
    { city: "austin", cityName: "Austin", sun: 4.0, title: "B", viewer: "austin/2/index.html" }];
  const svg = D.columnChartSvg(sites, 900, 420);
  assert.equal((svg.match(/<rect /g) || []).length, 2);
  assert.ok(svg.includes('href="seattle/1/index.html"') && svg.includes("Kerry &#60;Park&#62;"));
  assert.ok(svg.includes(">Seattle</text>") && svg.includes(">Austin</text>"));
});
