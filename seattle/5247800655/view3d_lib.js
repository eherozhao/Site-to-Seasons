// Site to Seasons viewer: the logic of the 3D and Video tabs, with no
// DOM and no deck.gl, so node can test it. In the browser it is window.S2S3D;
// in node, require("viewer/view3d_lib.js").
//
// The 3D view reads 3d/view3d.json (s2s.export3d): one glb of the
// neighbourhood, one small glb per plant form piece, plants.bin (every plant,
// sorted by form) and ground.bin (the DEM ground with sun-hours texture
// coordinates). Positions are metres east, north and up of view.origin.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.S2S3D = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const SEASONS = ["spring", "summer", "fall", "winter"];
  const PITCH = 45; // degrees: tilted so it reads as 3D
  const ORBIT_DEG_PER_S = 6; // a slow orbit: a turn a minute
  const FIT_MARGIN = 2.2; // the parcel's longest side, times this, fills the frame's short side
  const MIN_SIZE_M = 0.02; // a plant below this (a perennial cut back in winter) is not drawn
  const TINT_SPREAD = 0.18; // a plant's tint darkens its leaves by up to this share

  // Which tabs the planting card shows. Only a site with a 3D view (or a
  // video) gets tabs; every other page gets none, not a lone "Render" tab.
  function tabs(index) {
    const out = ["render"];
    if (index && index.view3d) out.push("3d");
    if (index && index.video) out.push("video");
    return out.length > 1 ? out : [];
  }

  function tabLabel(tab) {
    return { render: "Render", "3d": "3D", video: "Video" }[tab] || tab;
  }

  // The folder of view3d.json, so its file names resolve beside it.
  function baseDir(rel) {
    const i = String(rel || "").lastIndexOf("/");
    return i < 0 ? "" : String(rel).slice(0, i + 1);
  }

  // Metres east/north of the origin -> [lon, lat] (a local tangent plane;
  // under a millimetre off over the few hundred metres of a site).
  function offsetToLonLat(origin, dx, dy) {
    const lat0 = (origin.lat * Math.PI) / 180;
    const mPerDegLat = 111132.92 - 559.82 * Math.cos(2 * lat0) + 1.175 * Math.cos(4 * lat0);
    const mPerDegLon = 111412.84 * Math.cos(lat0) - 93.5 * Math.cos(3 * lat0);
    return [origin.lon + dx / mPerDegLon, origin.lat + dy / mPerDegLat];
  }

  // The parcel's centre and size in the view frame (metres).
  function parcelExtent(view) {
    const pts = [].concat.apply([], view.parcel || []);
    if (!pts.length) return { cx: 0, cy: 0, cz: 0, size: 100 };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z = 0;
    pts.forEach(function (p) {
      x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
      y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
      z += p[2];
    });
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, cz: z / pts.length, size: Math.max(x1 - x0, y1 - y0, 10) };
  }

  // The opening view: north up like the 2D map, tilted PITCH degrees,
  // centred on the parcel and zoomed so it fills the frame.
  function homeView(view, width, height) {
    const e = parcelExtent(view);
    const ll = offsetToLonLat(view.origin, e.cx, e.cy);
    const span = e.size * FIT_MARGIN;
    const px = Math.max(1, Math.min(width, height));
    // deck.gl's Web Mercator: 512 px tiles, metres per pixel = C cos(lat) / (512 * 2^zoom)
    const mpp = span / px;
    const zoom = Math.log2((40075016.686 * Math.cos((view.origin.lat * Math.PI) / 180)) / (512 * mpp));
    return { longitude: ll[0], latitude: ll[1], zoom: Math.round(zoom * 100) / 100, pitch: PITCH, bearing: 0,
      position: [0, 0, e.cz], maxPitch: 85, minZoom: 14, maxZoom: 22 };
  }

  // One step of the auto-orbit: the bearing after dt seconds.
  function orbitBearing(bearing, dt, degPerSec) {
    const b = bearing + (degPerSec === undefined ? ORBIT_DEG_PER_S : degPerSec) * dt;
    return ((b + 180) % 360 + 360) % 360 - 180;
  }

  function sunButton(on) {
    return { label: "Sun hours on the ground: " + (on ? "on" : "off"), pressed: !!on };
  }

  function orbitButton(on) {
    return { label: "Auto-orbit: " + (on ? "on" : "off"), pressed: !!on };
  }

  // The light travels from the sun: the renders' sun (14:00 local on the
  // season date) as a direction in east, north, up.
  function sunDirection(sun) {
    const az = (sun.azimuth * Math.PI) / 180, el = (Math.max(sun.elevation, 5) * Math.PI) / 180;
    return [-Math.sin(az) * Math.cos(el), -Math.cos(az) * Math.cos(el), -Math.sin(el)];
  }

  // Typed views of a binary file laid out as {name: {offset, type, size}}.
  function arrays(buffer, layout, count) {
    const T = { f32: Float32Array, u16: Uint16Array, u8: Uint8Array, u32: Uint32Array };
    const out = {};
    Object.keys(layout).forEach(function (name) {
      const a = layout[name];
      out[name] = new T[a.type](buffer, a.offset, count * a.size);
    });
    return out;
  }

  // The ground mesh for deck.gl's SimpleMeshLayer.
  function groundMesh(buffer, ground) {
    const A = ground.arrays;
    const n = ground.vertices;
    const T = { f32: Float32Array, u32: Uint32Array };
    const v = function (name, count) { return new T[A[name].type](buffer, A[name].offset, count); };
    return {
      attributes: {
        POSITION: { value: v("position", n * 3), size: 3 },
        NORMAL: { value: v("normal", n * 3), size: 3 },
        TEXCOORD_0: { value: v("texCoord", n * 2), size: 2 },
      },
      indices: { value: v("indices", ground.triangles * 3), size: 1 },
    };
  }

  // Whether a piece shows in a season: the wood always; leaf quarter b
  // (cards whose s2s_rand is in [b/4, (b+1)/4)) while the leaf cover is past
  // the quarter's middle, as the render's material drops a card whose rand is
  // over the cover; the accent (flowers, berries) while the cover is over a half.
  function pieceShown(piece, cover) {
    if (piece === "wood") return true;
    if (piece === "accent") return cover > 0.5;
    const b = Number(String(piece).replace("leaf", ""));
    return cover > (b + 0.5) / 4;
  }

  function yearsIndex(plants, years) {
    const i = (plants.years || []).map(String).indexOf(String(years));
    if (i < 0) throw new Error("no growth year " + years + " in the 3D view (has " + plants.years + ")");
    return i;
  }

  // The instances of every form piece in one season and growth year:
  // [{id, slot, piece, file, length, position, scale, orientation, color}],
  // flat typed arrays, ready for ScenegraphLayer accessors.
  function plantLayers(view, data, season, years) {
    const plants = view.plants;
    const s = SEASONS.indexOf(season);
    if (s < 0) throw new Error("unknown season " + season);
    const y = yearsIndex(plants, years);
    const ny = plants.years.length;
    const out = [];
    (plants.slots || []).forEach(function (slot) {
      Object.keys(slot.pieces).sort().forEach(function (piece) {
        const idx = [];
        for (let i = slot.start; i < slot.start + slot.count; i++) {
          const look = plants.looks[data.look[i]];
          const h = data.height[i * ny + y] * look.heightFactor[s];
          if (h < MIN_SIZE_M || data.spread[i * ny + y] < MIN_SIZE_M) continue;
          if (!pieceShown(piece, look.foliage[s])) continue;
          idx.push(i);
        }
        if (!idx.length) return;
        const n = idx.length;
        const position = new Float32Array(n * 3), scale = new Float32Array(n * 3);
        const orientation = new Float32Array(n * 3), color = new Uint8ClampedArray(n * 4);
        idx.forEach(function (i, k) {
          const look = plants.looks[data.look[i]];
          position.set([data.position[i * 3], data.position[i * 3 + 1], data.position[i * 3 + 2]], k * 3);
          const w = data.spread[i * ny + y];
          scale.set([w, w, data.height[i * ny + y] * look.heightFactor[s]], k * 3);
          orientation.set([0, data.yaw[i], 0], k * 3);
          let c = piece === "wood" ? plants.bark : piece === "accent" ? look.accent[s] : look.color[s];
          if (piece !== "wood") {
            const f = 1 - TINT_SPREAD * (data.tint[i] / 255);
            c = [c[0] * f, c[1] * f, c[2] * f];
          }
          color.set([c[0], c[1], c[2], 255], k * 4);
        });
        out.push({ id: "plant-" + slot.slot + "-" + piece, slot: slot.slot, piece: piece,
          file: slot.pieces[piece].file, length: n, position: position, scale: scale,
          orientation: orientation, color: color });
      });
    });
    return out;
  }

  // Triangles drawn per frame by a set of plant layers (each quad is two).
  function triangles(view, layers) {
    const faces = {};
    (view.plants.slots || []).forEach(function (s) {
      Object.keys(s.pieces).forEach(function (p) { faces[s.slot + "/" + p] = s.pieces[p].faces; });
    });
    return layers.reduce(function (sum, l) { return sum + 2 * (faces[l.slot + "/" + l.piece] || 0) * l.length; }, 0);
  }

  // Frames per second over a window of frame timestamps (ms).
  function fps(times) {
    if (!times || times.length < 2) return null;
    const dt = (times[times.length - 1] - times[0]) / 1000;
    return dt > 0 ? (times.length - 1) / dt : null;
  }

  // "Loading the 3D model… 12 of 40" until every layer has drawn once.
  function loadingText(done, total) {
    if (total && done >= total) return "";
    return "Loading the 3D model… " + (total ? done + " of " + total : "");
  }

  // What the 3D tab says instead when it cannot draw.
  function fallbackNote(reason, hasVideo) {
    const why = reason === "nowebgl" ? "This browser has no WebGL2, so the 3D view is off."
      : "The 3D view could not start in this browser.";
    return why + (hasVideo ? " The Video tab shows the same garden turning." : " Here is the render of the same garden instead.");
  }

  function sizeLine(view) {
    if (!view || !view.totalBytes) return "";
    return (view.totalBytes / 1e6).toFixed(1) + " MB, " + (view.plants ? view.plants.count.toLocaleString("en-US") : 0) +
      " plants";
  }

  return {
    SEASONS: SEASONS,
    PITCH: PITCH,
    ORBIT_DEG_PER_S: ORBIT_DEG_PER_S,
    tabs: tabs,
    tabLabel: tabLabel,
    baseDir: baseDir,
    offsetToLonLat: offsetToLonLat,
    parcelExtent: parcelExtent,
    homeView: homeView,
    orbitBearing: orbitBearing,
    orbitButton: orbitButton,
    sunButton: sunButton,
    sunDirection: sunDirection,
    arrays: arrays,
    groundMesh: groundMesh,
    pieceShown: pieceShown,
    plantLayers: plantLayers,
    triangles: triangles,
    fps: fps,
    loadingText: loadingText,
    fallbackNote: fallbackNote,
    sizeLine: sizeLine,
  };
});
