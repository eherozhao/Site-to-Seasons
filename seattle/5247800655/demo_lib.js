// Site to Seasons demo logic: the sun scrubber, plant
// hover cards, the before/after slider and the ranking fly-over. Pure functions only (no DOM), so node
// tests them (tests/demo_lib.test.js). Loaded as window.S2SDemo.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.S2SDemo = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function pad2(n) { return (n < 10 ? "0" : "") + n; }

  // ------------------------------------------------------------ sun scrubber
  //
  // scrub.json (s2s.scrub.pack_shade): one sprite per month, `frames` hourly
  // masks of `height` rows stacked top to bottom, `hours[0]` first; sun[month]
  // is [[azimuth, altitude], ...] per frame.

  function hasScrub(meta) {
    return !!(meta && meta.months && meta.months.length && meta.hours && meta.hours.length);
  }

  // The frame for a month and an hour; hour may be fractional (between frames).
  function scrubFrame(meta, month, hour) {
    if (!hasScrub(meta)) return null;
    const m = String(month);
    if (!meta.images[m]) return null;
    const h0 = meta.hours[0];
    const h1 = meta.hours[meta.hours.length - 1];
    const h = Math.max(h0, Math.min(h1, Number(hour)));
    const i = Math.floor(h - h0 + 1e-9);
    const j = Math.min(i + 1, meta.hours.length - 1);
    const mix = j === i ? 0 : h - h0 - i;
    const sun = (meta.sun && meta.sun[m]) || [];
    const at = function (k) { return sun[k] || [null, null]; };
    const az = at(i)[0], alt = at(i)[1];
    const minutes = Math.round((h - Math.floor(h)) * 60);
    return {
      image: meta.images[m],
      index: i,
      next: j,
      mix: mix,
      y: i * meta.height, // the frame's first row in the sprite
      width: meta.width,
      height: meta.height,
      hour: meta.hours[i],
      clock: pad2(Math.floor(h)) + ":" + pad2(minutes === 60 ? 0 : minutes),
      azimuth: az == null ? null : az + mix * (((at(j)[0] - az + 540) % 360) - 180),
      altitude: alt == null ? null : alt + mix * (at(j)[1] - alt),
    };
  }

  // The clock and the sun's position; the date is in the panel's subtitle.
  function sunReadout(f) {
    if (!f) return "";
    if (f.altitude == null) return f.clock;
    if (f.altitude <= 0) return f.clock + " · sun below the horizon";
    return f.clock + " · sun az " + Math.round(f.azimuth) + "°, alt " + Math.round(f.altitude) + "°";
  }

  // Advance the play head by dt seconds at `hoursPerSecond`; wraps from the last hour to the first.
  function scrubAdvance(meta, hour, dt, hoursPerSecond) {
    const h0 = meta.hours[0], h1 = meta.hours[meta.hours.length - 1];
    let h = Number(hour) + dt * (hoursPerSecond || 2);
    return h > h1 ? h0 : h;
  }

  // Months with a sprite, nearest to `want` first (June for summer, December for winter).
  function scrubMonth(meta, want) {
    if (!hasScrub(meta)) return null;
    const ms = meta.months.slice().sort(function (a, b) { return Math.abs(a - want) - Math.abs(b - want) || a - b; });
    return ms[0];
  }

  // ------------------------------------------------------------ plant hover cards
  //
  // plan.geojson (s2s.viewer.plan_lonlat) keeps name, category, categoryLabel,
  // habit, species, sun_hours, reason and size {"0": [h, w], "3": ..., "10": ...}.

  function metres(v) { return v >= 10 ? Math.round(v) + " m" : (Math.round(v * 10) / 10).toFixed(1) + " m"; }

  function hoverCard(feature, years) {
    const p = (feature && feature.properties) || {};
    if (p.kind !== "planting") {
      if (p.kind === "hardscape" && (p.name || p.element)) return { title: p.name || p.element, lines: p.reason ? [p.reason] : [] };
      return null;
    }
    const lines = [];
    const cat = p.categoryLabel || (p.category || "").replace(/_/g, " ");
    lines.push(cat + (p.habit ? " · " + p.habit.replace(/_/g, " ") : ""));
    if (p.sun_hours != null) lines.push(Number(p.sun_hours).toFixed(1) + " h of sun a day, April to September");
    const sz = p.size && p.size[String(years)];
    if (sz) lines.push("Year " + years + ": " + metres(sz[0]) + " tall, " + metres(sz[1]) + " across");
    if (p.reason) lines.push(p.reason);
    return { title: p.species || p.name || cat, lines: lines };
  }

  function hoverHtml(card, esc) {
    if (!card) return null;
    return "<b>" + esc(card.title) + "</b>" + card.lines.map(function (l) { return "<div>" + esc(l) + "</div>"; }).join("");
  }

  // ------------------------------------------------------------ before/after slider

  const SEASON_LABEL = { spring: "Spring", summer: "Summer", fall: "Fall", winter: "Winter" };

  function frame(map, season, years) {
    const s = map && map[season];
    const r = s ? s[String(years)] : null;
    return typeof r === "string" && r ? r : null;
  }

  // The slider's modes for the current season and year: each a left and a right frame.
  function compareModes(index, season, years) {
    const r = (index && index.renders) || {};
    const out = [];
    const add = function (id, label, a, b) { if (a.src && b.src) out.push({ id: id, label: label, left: a, right: b }); };
    add("season", "Summer ↔ Winter",
      { src: frame(r, "summer", years), label: "Summer, year " + years },
      { src: frame(r, "winter", years), label: "Winter, year " + years });
    add("years", "Year 0 ↔ 10",
      { src: frame(r, season, 0), label: (SEASON_LABEL[season] || season) + ", year 0" },
      { src: frame(r, season, 10), label: (SEASON_LABEL[season] || season) + ", year 10" });
    add("stylized", "Blender ↔ AI",
      { src: frame(r, season, years), label: "Blender render" },
      { src: frame(index && index.stylized, season, years), label: "AI-stylized" });
    return out;
  }

  // Divider position 0-100 after a key; null when the key is not the slider's.
  function sliderKey(value, key) {
    const step = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5, PageDown: -20, PageUp: 20 }[key];
    if (key === "Home") return 0;
    if (key === "End") return 100;
    if (step == null) return null;
    return Math.max(0, Math.min(100, value + step));
  }

  // ------------------------------------------------------------ ranking fly-over
  //
  // kepler.gl's warm sequential palette, low sun to high.
  const WARM = [[90, 24, 70], [144, 12, 63], [199, 0, 57], [227, 97, 28], [241, 146, 14], [255, 195, 0]];

  function sunColour(h, lo, hi) {
    const x = Math.max(0, Math.min(1, (h - lo) / ((hi - lo) || 1))) * (WARM.length - 1);
    const i = Math.min(WARM.length - 2, Math.floor(x));
    const f = x - i;
    return WARM[i].map(function (v, k) { return Math.round(v + f * (WARM[i + 1][k] - v)); });
  }

  function sunRange(sites) {
    const hs = sites.map(function (s) { return s.sun; }).filter(function (h) { return h != null; });
    return hs.length ? [Math.floor(Math.min.apply(null, hs)), Math.ceil(Math.max.apply(null, hs))] : [0, 12];
  }

  // One view per city: centre on its sites, zoomed so they all fit a panel.
  function cityViews(sites, width, height) {
    const by = {};
    sites.forEach(function (s) { (by[s.city] = by[s.city] || { city: s.city, name: s.cityName, sites: [] }).sites.push(s); });
    return Object.keys(by).map(function (c) {
      const g = by[c];
      const lons = g.sites.map(function (s) { return s.lon; }), lats = g.sites.map(function (s) { return s.lat; });
      const lon0 = Math.min.apply(null, lons), lon1 = Math.max.apply(null, lons);
      const lat0 = Math.min.apply(null, lats), lat1 = Math.max.apply(null, lats);
      const lat = (lat0 + lat1) / 2;
      const spanX = Math.max(0.01, lon1 - lon0) * 1.6, spanY = Math.max(0.01, lat1 - lat0) * 1.8;
      const zx = Math.log2((width || 400) * 360 / (512 * spanX));
      const zy = Math.log2((height || 400) * 360 / (512 * spanY * Math.cos(lat * Math.PI / 180) * 1.0));
      return {
        id: c, name: g.name, sites: g.sites.length,
        view: { longitude: (lon0 + lon1) / 2, latitude: lat, zoom: Math.max(9, Math.min(14, Math.min(zx, zy) - 0.3)), pitch: 50, bearing: -15 },
      };
    }).sort(function (a, b) { return b.sites - a.sites || (a.id < b.id ? -1 : 1); });
  }

  // The map panel's height for a raster of rw x rh pixels in a panel panelW wide:
  // the raster's own aspect, so a wide thin parcel fills the panel, within [minH, maxH].
  function mapHeight(rw, rh, panelW, minH, maxH) {
    if (!(rw > 0 && rh > 0 && panelW > 0)) return maxH;
    return Math.round(Math.max(minH, Math.min(maxH, panelW * rh / rw)));
  }

  function escXml(v) { return String(v == null ? "" : v).replace(/[&<>"]/g, function (c) { return "&#" + c.charCodeAt(0) + ";"; }); }

  // The fly-over without WebGL2: one panel per city, a bar per site, height and colour = sun hours.
  function columnChartSvg(sites, width, height, range) {
    const lo = range ? range[0] : sunRange(sites)[0], hi = range ? range[1] : sunRange(sites)[1];
    const cities = [];
    sites.forEach(function (s) { if (cities.indexOf(s.city) < 0) cities.push(s.city); });
    const pw = width / Math.max(1, cities.length), top = 40, base = height - 40;
    const out = ['<svg class="fly-still" viewBox="0 0 ' + width + " " + height + '" role="img" aria-label="Sun hours by site, a bar per site">'];
    cities.forEach(function (c, ci) {
      const mine = sites.filter(function (s) { return s.city === c; }).sort(function (a, b) { return (b.sun || 0) - (a.sun || 0); });
      const bw = Math.min(36, (pw - 40) / Math.max(1, mine.length) - 6);
      out.push('<text class="city" x="' + (ci * pw + pw / 2) + '" y="24" text-anchor="middle">' + escXml(mine[0] && mine[0].cityName || c) + "</text>");
      mine.forEach(function (s, i) {
        const v = s.sun == null ? lo : s.sun;
        const bh = Math.max(4, (base - top) * (v - lo + 0.5) / (hi - lo + 0.5));
        const x = ci * pw + 20 + i * (bw + 6), y = base - bh;
        const col = sunColour(v, lo, hi);
        out.push('<a href="' + escXml(s.viewer) + '"><rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) +
          '" height="' + bh.toFixed(1) + '" rx="3" fill="rgb(' + col.join(",") + ')"><title>' + escXml(s.title) + ": " +
          (s.sun == null ? "no sun yet" : s.sun.toFixed(1) + " h") + "</title></rect></a>");
      });
    });
    out.push("</svg>");
    return out.join("");
  }

  function columnHeight(h) { return 120 + 140 * Math.max(0, h || 0); }

  return {
    MONTHS: MONTHS,
    hasScrub: hasScrub, scrubFrame: scrubFrame, sunReadout: sunReadout, scrubAdvance: scrubAdvance, scrubMonth: scrubMonth,
    hoverCard: hoverCard, hoverHtml: hoverHtml,
    compareModes: compareModes, sliderKey: sliderKey,
    mapHeight: mapHeight, columnChartSvg: columnChartSvg, sunColour: sunColour, sunRange: sunRange, cityViews: cityViews, columnHeight: columnHeight,
  };
});
