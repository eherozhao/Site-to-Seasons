// Viewer/view3d_lib.js, the 3D and Video tabs' logic without the DOM
// or deck.gl. Run by tests/test_export3d.py (node --test).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const L = require(path.join(__dirname, "..", "viewer", "view3d_lib.js"));

// A tiny 3D view: two form slots, three plants, years 0/3/10.
function fixture() {
  const view = {
    origin: { lon: -122.36, lat: 47.629 },
    parcel: [[[-20, -10, 1], [20, -10, 1], [20, 10, 3], [-20, 10, 3], [-20, -10, 1]]],
    sun: { summer: { azimuth: 225, elevation: 50 } },
    plants: {
      count: 3, years: [0, 3, 10], bark: [90, 80, 70],
      looks: [
        { color: [[10, 20, 30], [40, 120, 50], [200, 100, 20], [0, 0, 0]], accent: [[1, 2, 3], [250, 200, 0], [4, 5, 6], [7, 8, 9]],
          foliage: [1, 1, 0.6, 0], heightFactor: [1, 1, 1, 1] },
        { color: [[10, 20, 30], [40, 120, 50], [200, 100, 20], [0, 0, 0]], accent: [[1, 2, 3], [250, 200, 0], [4, 5, 6], [7, 8, 9]],
          foliage: [1, 1, 1, 0], heightFactor: [1, 1, 1, 0] },
      ],
      slots: [
        { slot: 0, form: "tree", start: 0, count: 2,
          pieces: { wood: { file: "forms/t_wood.glb", faces: 10 }, leaf0: { file: "forms/t_leaf0.glb", faces: 20 },
            leaf3: { file: "forms/t_leaf3.glb", faces: 20 }, accent: { file: "forms/t_accent.glb", faces: 5 } } },
        { slot: 4, form: "tuft", start: 2, count: 1, pieces: { leaf1: { file: "forms/g_leaf1.glb", faces: 4 } } },
      ],
    },
  };
  const data = {
    position: new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
    yaw: new Float32Array([10, 20, 30]),
    spread: new Float32Array([1, 2, 4, 1, 2, 4, 0.1, 0.3, 0.5]),
    height: new Float32Array([2, 4, 8, 2, 4, 8, 0.2, 0.4, 0.6]),
    look: new Uint16Array([0, 0, 1]),
    tint: new Uint8Array([0, 255, 0]),
  };
  return { view, data };
}

test("only a site with a 3D view or a video gets tabs", () => {
  assert.deepEqual(L.tabs({ view3d: null, video: null }), []);
  assert.deepEqual(L.tabs({}), []);
  assert.deepEqual(L.tabs({ view3d: "3d/view3d.json" }), ["render", "3d"]);
  assert.deepEqual(L.tabs({ view3d: "3d/view3d.json", video: "video/turntable.mp4" }), ["render", "3d", "video"]);
  assert.deepEqual(L.tabs({ video: "video/turntable.mp4" }), ["render", "video"]);
  assert.equal(L.tabLabel("3d"), "3D");
  assert.equal(L.baseDir("3d/view3d.json"), "3d/");
  assert.equal(L.baseDir("view3d.json"), "");
});

test("the summer layers draw every piece with the season's colours", () => {
  const { view, data } = fixture();
  const layers = L.plantLayers(view, data, "summer", 10);
  assert.deepEqual(layers.map((l) => l.id), ["plant-0-accent", "plant-0-leaf0", "plant-0-leaf3", "plant-0-wood", "plant-4-leaf1"]);
  const wood = layers.find((l) => l.piece === "wood");
  assert.equal(wood.length, 2);
  assert.deepEqual(Array.from(wood.position), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(Array.from(wood.scale), [4, 4, 8, 4, 4, 8]);
  assert.deepEqual(Array.from(wood.orientation), [0, 10, 0, 0, 20, 0]);
  assert.deepEqual(Array.from(wood.color.slice(0, 4)), [90, 80, 70, 255]);
  const leaf = layers.find((l) => l.id === "plant-0-leaf0");
  assert.deepEqual(Array.from(leaf.color.slice(0, 4)), [40, 120, 50, 255]); // tint 0: the look's colour
  assert.ok(leaf.color[4] < 40); // tint 255 darkens the second plant
  assert.deepEqual(Array.from(layers.find((l) => l.piece === "accent").color.slice(0, 3)), [250, 200, 0]);
  assert.equal(L.triangles(view, layers), 2 * (5 * 2 + 20 * 2 + 20 * 2 + 10 * 2 + 4 * 1));
});

test("leaf cover drops leaf quarters and a cut-back perennial is not drawn", () => {
  const { view, data } = fixture();
  const fall = L.plantLayers(view, data, "fall", 3).map((l) => l.id); // cover 0.6: quarters 0 and 1 stay
  assert.ok(fall.includes("plant-0-leaf0") && !fall.includes("plant-0-leaf3") && fall.includes("plant-0-accent"));
  const winter = L.plantLayers(view, data, "winter", 0).map((l) => l.id);
  assert.deepEqual(winter, ["plant-0-wood"]); // bare trees; the tuft's height factor is 0
  assert.equal(L.pieceShown("wood", 0), true);
  assert.equal(L.pieceShown("leaf2", 0.6), false);
  assert.equal(L.pieceShown("leaf1", 0.6), true);
  assert.throws(() => L.plantLayers(view, data, "summer", 5), /growth year 5/);
  assert.throws(() => L.plantLayers(view, data, "monsoon", 0), /season/);
  const y0 = L.plantLayers(view, data, "summer", 0).find((l) => l.piece === "wood");
  assert.deepEqual(Array.from(y0.scale.slice(0, 3)), [1, 1, 2]);
});

test("the opening view is north up, tilted 45 degrees, on the parcel", () => {
  const { view } = fixture();
  const v = L.homeView(view, 800, 450);
  assert.equal(v.bearing, 0);
  assert.equal(v.pitch, 45);
  assert.ok(Math.abs(v.longitude - -122.36) < 1e-6 && Math.abs(v.latitude - 47.629) < 1e-6);
  assert.ok(Math.abs(v.position[2] - 1.8) < 1e-9); // the mean height of the outline's points
  // 40 m parcel x 2.2 over 450 px: about 0.196 m a pixel
  const mpp = (40075016.686 * Math.cos((47.629 * Math.PI) / 180)) / (512 * 2 ** v.zoom);
  assert.ok(Math.abs(mpp - 88 / 450) < 0.002, String(mpp));
  const ll = L.offsetToLonLat(view.origin, 1000, 1000);
  assert.ok(Math.abs((ll[1] - 47.629) * 111180 - 1000) < 5);
});

test("auto-orbit turns slowly and wraps; the controls say their state", () => {
  assert.equal(L.orbitBearing(0, 1), 6);
  assert.equal(L.orbitBearing(178, 1), -176);
  assert.equal(L.orbitBearing(-179, 0.5, -6), 178);
  assert.deepEqual(L.orbitButton(true), { label: "Auto-orbit: on", pressed: true });
  assert.equal(L.sunButton(false).label, "Sun hours on the ground: off");
});

test("the sun light comes from the season's sun", () => {
  const d = L.sunDirection({ azimuth: 180, elevation: 30 }); // sun due south: light travels north and down
  assert.ok(Math.abs(d[0]) < 1e-9 && d[1] > 0.8 && d[2] < -0.49);
});

test("loading, frame rate, fallback and size lines", () => {
  assert.equal(L.loadingText(3, 10), "Loading the 3D model… 3 of 10");
  assert.equal(L.loadingText(10, 10), "");
  assert.equal(L.fps([0, 100, 200, 300]), 10);
  assert.equal(L.fps([5]), null);
  assert.match(L.fallbackNote("nowebgl", false), /no WebGL2.*render/);
  assert.match(L.fallbackNote("error", true), /Video tab/);
  assert.equal(L.sizeLine({ totalBytes: 4790000, plants: { count: 27057 } }), "4.8 MB, 27,057 plants");
});

test("binary arrays and the ground mesh are views of one buffer", () => {
  const buf = new ArrayBuffer(64);
  const a = L.arrays(buf, { p: { offset: 0, type: "f32", size: 3 }, t: { offset: 24, type: "u8", size: 1 } }, 2);
  assert.equal(a.p.length, 6);
  assert.equal(a.t.length, 2);
  const g = L.groundMesh(new ArrayBuffer(4 * (3 * 3 + 3 * 3 + 3 * 2 + 3)), { vertices: 3, triangles: 1,
    arrays: { position: { offset: 0, type: "f32", size: 3 }, normal: { offset: 36, type: "f32", size: 3 },
      texCoord: { offset: 72, type: "f32", size: 2 }, indices: { offset: 96, type: "u32", size: 1 } } });
  assert.equal(g.attributes.POSITION.value.length, 9);
  assert.equal(g.attributes.TEXCOORD_0.size, 2);
  assert.equal(g.indices.value.length, 3);
});
