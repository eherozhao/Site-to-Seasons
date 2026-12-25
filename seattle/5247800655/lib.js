// Site to Seasons viewer: page logic with no DOM and no deck.gl, so node can test it.
// In the browser it is window.S2S; in node, require("viewer/lib.js").
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.S2S = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";


  // The render step's render_task.py writes render_<season>_y<years>.png.
  function renderPath(season, years) {
    return "render/render_" + season + "_y" + parseInt(years, 10) + ".png";
  }

  // The sun-hours PNG for a month (1-12) or the annual mean ("annual" or "").
  function sunHoursImage(meta, month) {
    const key = month === "" || month === undefined || month === null ? "annual" : String(month);
    const name = meta && meta.images ? meta.images[key] : undefined;
    return name ? "sun_hours/" + name : null;
  }

  // deck.gl BitmapLayer bounds: [[lon, lat] x 4] bottom-left, top-left, top-right,
  // bottom-right, which is the order s2s.summarize writes corners_lonlat in.
  function bitmapBounds(meta) {
    return meta.corners_lonlat.map(function (c) {
      return [c[0], c[1]];
    });
  }

  function legendGradient(meta) {
    const stops = meta.colour_stops.map(function (s) {
      const c = s[1];
      return "rgb(" + c[0] + "," + c[1] + "," + c[2] + ") " + Math.round(s[0] * 100) + "%";
    });
    return "linear-gradient(to right, " + stops.join(", ") + ")";
  }

  // ------------------------------------------------------------ alignment
  //
  // The map opens turned so the parcel's edges are horizontal and vertical on
  // screen, long axis across, and zoomed to the parcel. Distances use a local
  // tangent plane (metres east, north); over a city block it matches deck.gl's
  // Web Mercator to well under a pixel.

  const R = 6378137; // Web Mercator sphere, metres
  const RAD = Math.PI / 180;
  const TILE = 512; // deck.gl's world is 512 px wide at zoom 0

  // The outer ring of the first polygon in a GeoJSON FeatureCollection, [[lon, lat], ...].
  function parcelRing(geojson) {
    const g = geojson.features[0].geometry;
    const rings = g.type === "MultiPolygon" ? g.coordinates[0] : g.coordinates;
    return rings[0].map(function (c) { return [c[0], c[1]]; });
  }

  function toLocal(origin) {
    const k = Math.cos(origin[1] * RAD);
    return function (p) { return [(p[0] - origin[0]) * RAD * R * k, (p[1] - origin[1]) * RAD * R]; };
  }

  function fromLocal(origin) {
    const k = Math.cos(origin[1] * RAD);
    return function (q) { return [origin[0] + q[0] / (R * k) / RAD, origin[1] + q[1] / R / RAD]; };
  }

  // Ground (east, north) to screen axes (right, up) for a map bearing in degrees.
  function rotate(q, bearing) {
    const c = Math.cos(bearing * RAD);
    const s = Math.sin(bearing * RAD);
    return [q[0] * c - q[1] * s, q[0] * s + q[1] * c];
  }

  function unrotate(q, bearing) {
    return rotate(q, -bearing);
  }

  function extent(pts) {
    const xs = pts.map(function (p) { return p[0]; });
    const ys = pts.map(function (p) { return p[1]; });
    return [Math.min.apply(null, xs), Math.max.apply(null, xs), Math.min.apply(null, ys), Math.max.apply(null, ys)];
  }

  // The map bearing (degrees clockwise from north, in (-90, 90]) that puts the
  // parcel's edges on the screen axes with its long axis horizontal. The edge
  // direction is the length-weighted mean of the edge angles modulo 90 degrees.
  function parcelBearing(ring) {
    const local = ring.map(toLocal(ring[0]));
    let sx = 0;
    let sy = 0;
    for (let i = 0; i + 1 < local.length; i++) {
      const dx = local[i + 1][0] - local[i][0];
      const dy = local[i + 1][1] - local[i][1];
      const len = Math.hypot(dx, dy);
      const a = 4 * Math.atan2(dy, dx);
      sx += len * Math.cos(a);
      sy += len * Math.sin(a);
    }
    const phi = Math.atan2(sy, sx) / 4 / RAD; // edge direction from east, (-45, 45]
    // In a frame turned by phi, which axis is longer?
    const e = extent(local.map(function (q) { return rotate(q, -phi); }));
    const longAxis = e[1] - e[0] >= e[3] - e[2] ? phi : phi + 90;
    let b = -longAxis; // bearing that lays the long axis along screen x
    while (b <= -90) b += 180;
    while (b > 90) b -= 180;
    return b;
  }

  // Bearing, centre (lon, lat) and size (metres across and up the screen) of the
  // parcel's bounding box at a map bearing: the parcel's own bearing when none is
  // given, 0 for the north-up box.
  function parcelFrame(ring, at) {
    const bearing = at === undefined || at === null ? parcelBearing(ring) : at;
    const local = ring.map(toLocal(ring[0]));
    const e = extent(local.map(function (q) { return rotate(q, bearing); }));
    const centre = fromLocal(ring[0])(unrotate([(e[0] + e[1]) / 2, (e[2] + e[3]) / 2], bearing));
    return { bearing: bearing, center: centre, width: e[1] - e[0], height: e[3] - e[2] };
  }

  function pixelsPerMetre(zoom, lat) {
    return (TILE * Math.pow(2, zoom)) / (2 * Math.PI * R * Math.cos(lat * RAD));
  }

  // A deck.gl view state that shows the frame inside a width x height viewport
  // with `margin` pixels to spare on the tighter axis.
  function fitView(frame, width, height, margin) {
    const m = margin || 0;
    const s = Math.min((width - 2 * m) / Math.max(frame.width, 1e-6), (height - 2 * m) / Math.max(frame.height, 1e-6));
    const zoom = Math.log2((s * 2 * Math.PI * R * Math.cos(frame.center[1] * RAD)) / TILE);
    return { longitude: frame.center[0], latitude: frame.center[1], zoom: Math.min(22, zoom), pitch: 0, bearing: frame.bearing };
  }

  // ------------------------------------------------------------ orientation
  //
  // The map opens north up, so the sun-hours raster (north-up in EPSG:2926, about
  // 1.1 degrees off true north) sits square in the frame. "Align to parcel"
  // turns it to the parcel's bearing and back; each switch refits the parcel.

  const DEFAULT_ALIGN = "north";

  function alignBearing(ring, mode) {
    return mode === "parcel" ? parcelBearing(ring) : 0;
  }

  function toggleAlign(mode) {
    return mode === "parcel" ? "north" : "parcel";
  }

  // The fitted view state for an align mode ("north" or "parcel").
  function alignedView(ring, mode, width, height, margin) {
    return fitView(parcelFrame(ring, alignBearing(ring, mode)), width, height, margin);
  }

  // Text and pressed state of the toggle button: it says which mode is on.
  function alignButton(mode) {
    const on = mode === "parcel";
    return { pressed: on, label: on ? "Align to parcel: on" : "Align to parcel: off (north up)" };
  }

  // The map caption's first sentence for a map bearing (degrees clockwise from north).
  function orientationNote(bearing) {
    const deg = Math.round(Math.abs(bearing || 0));
    if (!deg) return "North is up.";
    return "North is " + deg + "\u00b0 " + (bearing > 0 ? "left" : "right") + " of up, so the parcel's edges run square.";
  }

  // ------------------------------------------------------------ dimming
  //
  // The map shows sun hours in full colour everywhere. "Dim outside parcel"
  // lays a page-coloured wash over the raster outside the parcel; it is off by
  // default. The header numbers are parcel-only either way.

  const DEFAULT_DIM = false;
  const DIM_RGB = [246, 247, 244]; // the page background
  const DIM_ALPHA = 205; // about 80% opaque

  function toggleDim(on) {
    return !on;
  }

  // RGBA of the wash: zero alpha when the toggle is off.
  // rgb: the page background to dim toward (The viewer's dark theme); default the light page's.
  function dimColour(on, rgb) {
    return (rgb || DIM_RGB).concat([on ? DIM_ALPHA : 0]);
  }

  function dimButton(on) {
    return { pressed: !!on, label: on ? "Dim outside parcel: on" : "Dim outside parcel: off" };
  }

  // Map layer ids, bottom to top. The parcel outline (halo, then ink) is always last.
  function mapLayerIds(opts) {
    const ids = [];
    if (opts.raster) ids.push("sun-hours");
    if (opts.shadows) ids.push("shadow-a", "shadow-b"); // The hour's shadow over the month's colour map
    if ((opts.raster || opts.shadows) && opts.parcel && opts.dim) ids.push("dim");
    if (opts.plan) ids.push("plan");
    if (opts.parcel) ids.push("parcel-halo", "parcel");
    return ids;
  }

  // The map caption: the orientation sentence, plus the dimming sentence when it is on.
  function mapNote(orientation, dim) {
    return orientation + (dim ? " Sun outside the parcel is dimmed." : "");
  }

  // [lon, lat] -> [x, y] viewport pixels (y down) for a view state.
  function projector(view, width, height) {
    const origin = [view.longitude, view.latitude];
    const local = toLocal(origin);
    const s = pixelsPerMetre(view.zoom, view.latitude);
    const b = view.bearing || 0;
    return function (p) {
      const q = rotate(local(p), b);
      return [width / 2 + s * q[0], height / 2 - s * q[1]];
    };
  }

  // CSS rotation (degrees clockwise) of an arrow that points to north on the map.
  function northArrowAngle(bearing) {
    return bearing ? -bearing : 0;
  }

  // The raster's footprint with the parcel cut out: [outer ring, hole], lon/lat.
  function dimPolygon(meta, ring) {
    const outer = bitmapBounds(meta);
    outer.push(outer[0].slice());
    return [outer, ring];
  }

  // Canvas setTransform(a, b, c, d, e, f) that draws a w x h image of the raster
  // on its projected corners (bottom-left, top-left, top-right, bottom-right).
  function imageTransform(meta, project, w, h) {
    const p = meta.corners_lonlat.map(project);
    return [(p[2][0] - p[1][0]) / w, (p[2][1] - p[1][1]) / w, (p[0][0] - p[1][0]) / h, (p[0][1] - p[1][1]) / h, p[1][0], p[1][1]];
  }

  // ------------------------------------------------------------ the shade answer

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function hours(v) {
    return (Math.round(v * 10) / 10).toFixed(1) + " h";
  }

  // Whole percentages that add up to 100 (largest remainder).
  function percents(fracs) {
    const raw = fracs.map(function (f) { return f * 100; });
    const out = raw.map(Math.floor);
    let left = 100 - out.reduce(function (a, b) { return a + b; }, 0);
    raw.map(function (r, i) { return [r - Math.floor(r), i]; })
      .sort(function (a, b) { return b[0] - a[0]; })
      .forEach(function (x) { if (left > 0) { out[x[1]] += 1; left -= 1; } });
    return out;
  }

  // "Will it be too shady?" for viewer.json parcelSun: a verdict, one line, and stat tiles.
  function shadeAnswer(sun) {
    if (!sun || !sun.shares) {
      return { verdict: null, line: "Not yet: there are no sun-hours rasters in this output folder (run the summarize step).", tiles: [] };
    }
    const t = sun.thresholds;
    const g = sun.growingMonths;
    const season = MONTHS[g[0] - 1] + "\u2013" + MONTHS[g[g.length - 1] - 1];
    const verdict = sun.medianGrowing >= t.fullSun ? "Full sun" : sun.medianGrowing >= t.partSun ? "Part sun" : "Shade";
    const pct = percents([sun.shares.fullSun, sun.shares.partSun, sun.shares.shade]);
    const line = "Half the parcel gets " + hours(sun.medianGrowing) + " or more of direct sun a day in the growing season (" +
      season + "); " + pct[2] + "% of it gets under " + t.partSun + " h.";
    return {
      verdict: verdict,
      line: line,
      tiles: [
        { key: "median", label: "Median sun, whole year", value: sun.medianAnnual === null ? "\u2013" : hours(sun.medianAnnual) },
        { key: "full", label: "Full sun, " + t.fullSun + " h+", value: pct[0] + "%" },
        { key: "part", label: "Part sun, " + t.partSun + "\u2013" + t.fullSun + " h", value: pct[1] + "%" },
        { key: "shade", label: "Shade, under " + t.partSun + " h", value: pct[2] + "%" },
      ],
    };
  }

  // Which of the planting card's frames show: the
  // Blender render and the AI-stylized frame only on the Render tab, or on the
  // 3D tab when the 3D view fell back to the render; never under the 3D canvas.
  function frameVisibility(opts) {
    const tab = opts.tab || "render";
    const showRender = !!opts.designed && (tab === "render" || (tab === "3d" && !!opts.failed3d));
    return { render: showRender, stylized: showRender && !!opts.stylized, view3d: tab === "3d", video: tab === "video" };
  }

  // The stylize step's image for a frame, or null: viewer.json
  // "stylized" is absent on a site staged before the pipeline.
  function stylizedFor(index, season, years) {
    const s = index && index.stylized && index.stylized[season];
    return (s && s[String(years)]) || null;
  }

  // deck.gl 9 needs WebGL2; without it the page shows the raster as a plain image.
  function hasWebGL(doc) {
    try {
      return !!doc.createElement("canvas").getContext("webgl2");
    } catch (e) {
      return false;
    }
  }

  // ------------------------------------------------------------ no garden
  //
  // viewer.json `garden` {designed: false, note} marks a parcel that is
  // mostly building: no plan and no render, only its sun. Older viewer.json
  // files have no `garden`, and their site is designed.
  function gardenState(index) {
    const g = (index && index.garden) || {};
    const designed = g.designed !== false;
    return { designed: designed, note: designed ? "" : g.note || "Mostly building, no garden to design" };
  }

  // ------------------------------------------------------------ header
  //
  // viewer.json `site` -> the header lines. A batch site (s2s.batch) carries
  // title (its place name, else its street), place ("Mueller, Austin"),
  // street, named and back (the link to the ranking page). The single-site
  // demo has only name, address and pin, and no back link.
  function siteHeader(site) {
    const s = site || {};
    const batch = typeof s.title === "string" && s.title !== "";
    return {
      title: batch ? s.title : s.name || s.address || "",
      place: batch ? s.place || "" : "",
      address: batch ? (s.named ? s.street || "" : "") : s.address || "",
      pin: s.pin ? "Parcel " + s.pin : "",
      back: typeof s.back === "string" && s.back !== "" ? s.back : null,
    };
  }

  // ------------------------------------------------------------ the nav bar
  //
  // viewer.json nav (s2s.pages.nav_items): {label, href, current}. Only
  // relative links are kept, so the bar never points off the site.

  function navLinks(nav) {
    return (Array.isArray(nav) ? nav : []).filter(function (i) {
      return i && typeof i.label === "string" && typeof i.href === "string" &&
        !/^[a-z][a-z0-9+.-]*:|^\/|\\/i.test(i.href) && i.href.indexOf("..//") < 0;
    }).map(function (i) { return { label: i.label, href: i.href, current: !!i.current }; });
  }

  // ------------------------------------------------------------ the render pop-out
  //
  // A lightbox over the page shows the current render at the largest size
  // that fits, from the same full-size PNG. Its season and year controls
  // mirror the page's. viewer.json may carry `stylized` (the same shape as
  // `renders`); when it lists frames, the lightbox offers them as
  // "AI-stylized" and says "Blender render" otherwise.
  const SEASON_LABEL = { spring: "Spring", summer: "Summer", fall: "Fall", winter: "Winter" };
  const SEASON_DAY = { spring: "Mar 20", summer: "Jun 21", fall: "Sep 22", winter: "Dec 21" };
  const KIND_LABEL = { blender: "Blender render", stylized: "AI-stylized" };

  function frameOf(map, season, years) {
    const s = map && map[season];
    const rel = s ? s[String(years)] : null;
    return typeof rel === "string" && rel !== "" ? rel : null;
  }

  function hasStylized(index) {
    const st = index && index.stylized;
    if (!st) return false;
    return Object.keys(st).some(function (s) {
      return Object.keys(st[s] || {}).some(function (y) { return !!frameOf(st, s, y); });
    });
  }

  function canPopOut(index, season, years) {
    if (!index || !gardenState(index).designed) return false;
    return !!frameOf(index.renders, season, years);
  }

  // The frame to show: the stylized one when asked for and present, else the render.
  function resolveFrame(index, lb) {
    const st = lb.want === "stylized" ? frameOf(index.stylized, lb.season, lb.years) : null;
    const src = st || frameOf(index.renders, lb.season, lb.years);
    return Object.assign({}, lb, { src: src, kind: st ? "stylized" : "blender" });
  }

  function lightboxOpen(index, view) {
    if (!canPopOut(index, view.season, view.years)) return null;
    return resolveFrame(index, { open: true, season: String(view.season), years: String(view.years), want: "blender" });
  }

  function lightboxReduce(lb, action, index) {
    if (!lb || !lb.open) return Object.assign({}, lb, { open: false });
    const a = action || {};
    if (a.type === "close") return Object.assign({}, lb, { open: false });
    const next = Object.assign({}, lb);
    if (a.type === "season" && (index.seasons || []).indexOf(a.value) >= 0) next.season = a.value;
    else if (a.type === "years" && (index.years || []).map(String).indexOf(String(a.value)) >= 0) next.years = String(a.value);
    else if (a.type === "kind" && (a.value === "blender" || (a.value === "stylized" && hasStylized(index)))) next.want = a.value;
    else return lb;
    return resolveFrame(index, next);
  }

  function lightboxCaption(index, lb) {
    const site = siteHeader(index && index.site);
    const y = Number(lb.years) === 0 ? "Year 0, planting" : "Year " + lb.years;
    const season = (SEASON_LABEL[lb.season] || lb.season) + (SEASON_DAY[lb.season] ? " (" + SEASON_DAY[lb.season] + ")" : "");
    const kind = lb.src ? KIND_LABEL[lb.kind] : "not rendered yet";
    return [site.title, season, y, kind].filter(Boolean).join(" · ");
  }

  // Keys inside the lightbox. Seasons wrap round (←/→); years stop at the ends (↑ older garden, ↓ younger).
  function lightboxKey(key, at, index) {
    if (key === "Escape") return { type: "close" };
    if (key === "f" || key === "F") return { type: "fullscreen" };
    const seasons = index.seasons || [];
    const years = (index.years || []).map(String);
    if (key === "ArrowLeft" || key === "ArrowRight") {
      const i = seasons.indexOf(at.season);
      if (i < 0 || !seasons.length) return null;
      const n = seasons.length;
      return { type: "season", value: seasons[(i + (key === "ArrowRight" ? 1 : n - 1)) % n] };
    }
    if (key === "ArrowUp" || key === "ArrowDown") {
      const j = years.indexOf(String(at.years)) + (key === "ArrowUp" ? 1 : -1);
      return j >= 0 && j < years.length ? { type: "years", value: years[j] } : null;
    }
    return null;
  }

  // ------------------------------------------------------------ the plan and the live banner
  //
  // plan.geojson (s2s.viewer.plan_lonlat) carries kind (planting, hardscape,
  // viewpoint) and category. One fill colour per plant category; hardscape
  // grey; the camera line is not drawn.
  const PLAN_COLOURS = {
    canopy_tree: [38, 88, 52, 210],
    understory_tree: [74, 128, 70, 200],
    large_shrub: [104, 140, 64, 190],
    small_shrub: [150, 172, 88, 180],
    perennial: [176, 120, 168, 175],
    groundcover: [190, 206, 140, 170],
  };
  function planColour(feature) {
    const p = (feature && feature.properties) || {};
    if (p.kind === "viewpoint") return [0, 0, 0, 0];
    if (p.kind === "hardscape") return [150, 140, 125, 200];
    return PLAN_COLOURS[p.category] || [120, 150, 110, 170];
  }

  const LIVE_STEPS = [["prepare", "Prepare"], ["shade", "Shade"], ["summarize", "Summarize"], ["render", "Render"],
    ["stylize", "AI stylize"]];
  const LIVE_BEFORE_RENDER = ["waiting", "lookup", "terrain", "context", "sun", "plan", "scene", "render_queue"];
  const LIVE_BUSY = ["waiting", "lookup", "terrain", "context", "sun", "plan", "scene", "render_queue",
    "submitting", "rendering", "gathering", "canceling"];

  function duration(s) {
    s = Math.round(Number(s) || 0);
    return s >= 60 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : s + " s";
  }

  // The lot verdict (s2s.viewpoint.assess) -> a friendly notice, or
  // null for an open lot and for "mostly building", which keeps its own message.
  function lotNotice(lot) {
    if (!lot || !lot.verdict || lot.verdict === "ok" || lot.verdict === "mostly_building" || !lot.reason) return null;
    return { verdict: lot.verdict, badge: lot.badge || "", text: String(lot.reason) };
  }

  // live.json (s2s.serve) -> the banner: its text, one progress row per
  // step, whether Cancel is offered, and the phase timings so far.
  function liveBanner(live) {
    if (!live || !live.state) return { show: false, busy: false, cancel: false, text: "", rows: [], note: "", tone: "" };
    const busy = LIVE_BUSY.indexOf(live.state) >= 0;
    let text = live.label || live.state;
    if (LIVE_BEFORE_RENDER.indexOf(live.state) >= 0 && !/render/i.test(text)) {
      text += " Then the sun maps and renders…";
    }
    const prog = live.progress || {};
    // Prepare and stylize show only when the job has them (stylize is
    // off for the address bar, so its total is 0).
    const rows = LIVE_STEPS.filter(function (s) {
      return ["prepare", "stylize"].indexOf(s[0]) < 0 || (prog[s[0]] && Number(prog[s[0]].total) > 0);
    }).map(function (s) {
      const p = prog[s[0]] || { done: 0, total: 0 };
      const total = Number(p.total) || 0;
      const done = Number(p.done) || 0;
      return { key: s[0], label: s[1], text: done + "/" + total, pct: total ? Math.round((100 * done) / total) : 0 };
    });
    const t = live.timings || {};
    const bits = [];
    if (t.fast !== undefined) bits.push("plan " + duration(t.fast));
    if (t.scene !== undefined) bits.push("scene " + duration(t.scene));
    if (t.render !== undefined) bits.push("render " + duration(t.render));
    if (t.total !== undefined) bits.push("total " + duration(t.total));
    const tone = live.state === "failed" || live.state === "rejected" ? "error" : busy ? "busy" : "ok";
    if (live.notice) bits.unshift(live.notice); // "Found it as 123 C NW EXAMPLE ST."
    return {
      show: true, busy: busy, cancel: !!live.cancelable && busy, text: text, lot: lotNotice(live.lot),
      rows: live.state === "rendering" || live.state === "gathering" || live.state === "canceling" ? rows : [],
      note: bits.join(" · "), tone: tone,
    };
  }

  return {
    planColour: planColour,
    liveBanner: liveBanner,
    lotNotice: lotNotice,
    hasWebGL: hasWebGL,
    siteHeader: siteHeader,
    navLinks: navLinks,
    gardenState: gardenState,
    canPopOut: canPopOut,
    hasStylized: hasStylized,
    lightboxOpen: lightboxOpen,
    lightboxReduce: lightboxReduce,
    lightboxCaption: lightboxCaption,
    lightboxKey: lightboxKey,
    renderPath: renderPath,
    sunHoursImage: sunHoursImage,
    bitmapBounds: bitmapBounds,
    legendGradient: legendGradient,
    parcelRing: parcelRing,
    parcelBearing: parcelBearing,
    parcelFrame: parcelFrame,
    fitView: fitView,
    DEFAULT_ALIGN: DEFAULT_ALIGN,
    alignBearing: alignBearing,
    toggleAlign: toggleAlign,
    alignedView: alignedView,
    alignButton: alignButton,
    orientationNote: orientationNote,
    DEFAULT_DIM: DEFAULT_DIM,
    toggleDim: toggleDim,
    dimColour: dimColour,
    dimButton: dimButton,
    mapLayerIds: mapLayerIds,
    mapNote: mapNote,
    projector: projector,
    northArrowAngle: northArrowAngle,
    dimPolygon: dimPolygon,
    imageTransform: imageTransform,
    shadeAnswer: shadeAnswer,
    stylizedFor: stylizedFor,
    frameVisibility: frameVisibility,
  };
});
