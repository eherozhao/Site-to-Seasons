// Site to Seasons viewer: wires viewer.json, the sun-hours raster, the renders and
// output/ to the page. Pure logic lives in lib.js (window.S2S).
// Every file is read relative to this page; nothing is fetched from the network.
(function () {
  "use strict";

  const S2S = window.S2S;
  const D = window.S2SDemo; // Scrubber, hover cards, before/after slider
  const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const SEASON_NAME = { spring: "Spring", summer: "Summer", fall: "Fall", winter: "Winter" };
  const SEASON_DATE = { spring: "Mar 20", summer: "Jun 21", fall: "Sep 22", winter: "Dec 21" };
  const MAP_MARGIN = 36; // pixels between the parcel and the map edge
  const INK = [23, 32, 28, 255];

  const state = { month: "annual", season: "summer", years: "10", align: S2S.DEFAULT_ALIGN, dim: S2S.DEFAULT_DIM,
    hour: null, compare: "off" }; // hour: null shows the day's sun hours, a number the shadows at that time
  let scrub = null; // Scrub/scrub.json
  const frames = {}; // month -> Promise of its ImageBitmaps
  let playing = null; // the scrubber's animation
  let compareBox = null;
  let index = null;
  let meta = null;
  let parcel = null;
  let plan = null; // Plan.geojson, the beds and plants on the map
  let liveSeen = null; // live.json's state and output count when the page loaded
  let ring = null;
  let home = null; // the fitted view state
  let view = null; // the current deck.gl view state; the page owns it so Re-centre always works
  let deckgl = null;
  let webgl = true;
  const images = {};

  function $(id) { return document.getElementById(id); }

  function el(tag, text, attrs) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = String(text);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    return node;
  }

  async function getJSON(rel) {
    if (!rel) return null;
    const r = await fetch(rel, { cache: "no-store" });
    if (!r.ok) throw new Error(rel + ": HTTP " + r.status);
    return r.json();
  }

  function loadImage(rel) {
    if (!images[rel]) {
      images[rel] = new Promise(function (resolve, reject) {
        const img = new Image();
        img.onload = function () { resolve(img); };
        img.onerror = function () { reject(new Error("cannot load " + rel)); };
        img.src = rel;
      });
    }
    return images[rel];
  }

  // A segmented control: one radio button per value, equal widths.
  function segmented(box, values, label, onPick, attr) {
    values.forEach(function (v) {
      const b = el("button", null, { type: "button", role: "radio", "aria-checked": "false" });
      b.setAttribute(attr || "data-value", String(v));
      const l = label(v);
      if (Array.isArray(l)) {
        b.appendChild(document.createTextNode(l[0]));
        b.appendChild(el("small", l[1]));
      } else {
        b.textContent = l;
      }
      b.addEventListener("click", function () { onPick(String(v)); });
      box.appendChild(b);
    });
  }

  function check(box, attr, value) {
    box.querySelectorAll("button").forEach(function (b) {
      b.setAttribute("aria-checked", String(b.getAttribute(attr) === value));
    });
  }

  // ------------------------------------------------------------ header

  function drawNav() {
    const bar = $("s2s-nav");
    const links = S2S.navLinks(index.nav);
    bar.textContent = "";
    if (!links.length) { bar.hidden = true; return; }
    // The brand links to the ranking page; site pages sit two levels under it.
    bar.appendChild(el("a", null, { class: "s2s-brand", href: (sitesRoot() || "../../") + "index.html" })).textContent = "Site to Seasons";
    links.forEach(function (l) {
      const a = el("a", null, l.current ? { href: l.href, "aria-current": "page" } : { href: l.href });
      a.textContent = l.label;
      bar.appendChild(a);
    });
    bar.appendChild(el("span", null, { class: "s2s-spacer" }));
    const t = el("button", null, { type: "button", class: "s2s-theme", "data-s2s-theme-toggle": "" });
    bar.appendChild(t);
    if (window.S2STheme) {
      t.textContent = S2STheme.label(document.documentElement.getAttribute("data-theme"));
      t.addEventListener("click", function () {
        const next = S2STheme.other(document.documentElement.getAttribute("data-theme"));
        document.documentElement.setAttribute("data-theme", next);
        try { localStorage.setItem(S2STheme.KEY, next); } catch (e) { /* storage off */ }
        t.textContent = S2STheme.label(next);
      });
    }
    bar.hidden = false;
  }

  function drawHeader() {
    const h = S2S.siteHeader(index.site);
    $("site-name").textContent = h.title;
    document.title = h.title ? h.title + " · Site to Seasons" : "Site to Seasons";
    $("site-place").textContent = h.place;
    $("site-place").hidden = !h.place;
    $("site").textContent = h.address;
    $("site").hidden = !h.address;
    $("site-pin").textContent = h.pin;
    $("site-pin").hidden = !h.pin;
    drawNav();
    if (h.back) $("back").setAttribute("href", h.back);
    $("back").hidden = !h.back;
    const a = S2S.shadeAnswer(index.parcelSun);
    $("verdict").hidden = !a.verdict;
    $("verdict").textContent = a.verdict || "";
    $("answer-line").textContent = a.line;
    const tiles = $("answer-tiles");
    tiles.textContent = "";
    const colour = meta ? stopColour(meta) : function () { return "#ccc"; };
    const sun = index.parcelSun;
    a.tiles.forEach(function (t) {
      const box = el("div", null, { class: "tile" });
      box.appendChild(el("dt", t.label));
      box.appendChild(el("dd", t.value));
      if (sun && t.key !== "median") {
        const th = sun.thresholds;
        const h = t.key === "full" ? (th.fullSun + (meta ? meta.vmax : 15)) / 2 : t.key === "part" ? (th.partSun + th.fullSun) / 2 : th.partSun / 2;
        const bar = el("div", null, { class: "bar" });
        bar.appendChild(el("span", null, { style: "width:" + t.value + ";background:" + colour(h) }));
        box.appendChild(bar);
      }
      tiles.appendChild(box);
    });
  }

  // The legend colour for an hours value, as a CSS colour.
  function stopColour(m) {
    return function (h) {
      const x = Math.max(0, Math.min(1, (h - m.vmin) / (m.vmax - m.vmin)));
      const s = m.colour_stops;
      for (let i = 1; i < s.length; i++) {
        if (x <= s[i][0]) {
          const t = (x - s[i - 1][0]) / (s[i][0] - s[i - 1][0] || 1);
          const c = s[i - 1][1].map(function (v, k) { return Math.round(v + t * (s[i][1][k] - v)); });
          return "rgb(" + c.join(",") + ")";
        }
      }
      return "rgb(" + s[s.length - 1][1].join(",") + ")";
    };
  }

  // ------------------------------------------------------------ map

  function mapSize() {
    const r = $("map").parentNode.getBoundingClientRect();
    return [Math.max(1, r.width), Math.max(1, r.height)];
  }

  // A wide, thin raster (Gas Works Park, 846 x 312) gets a shorter panel, so the
  // parcel fills it instead of a strip between two empty bands (desktop layout only).
  function sizeMap() {
    const box = $("sun");
    if (!meta || !meta.width || !meta.height || window.innerWidth <= 1100) { box.style.height = ""; return; }
    const top = box.getBoundingClientRect().top + window.scrollY;
    const maxH = Math.max(600, window.innerHeight - top);
    box.style.height = D.mapHeight(meta.width, meta.height, box.clientWidth, 600, maxH) + "px";
  }

  function fittedView() {
    if (!ring) return { longitude: -122.3394, latitude: 47.6159, zoom: 18, pitch: 0, bearing: 0 };
    const size = mapSize();
    return S2S.alignedView(ring, state.align, size[0], size[1], MAP_MARGIN);
  }

  function drawAlignButton() {
    const b = S2S.alignButton(state.align);
    $("align-view").textContent = b.label;
    $("align-view").setAttribute("aria-pressed", String(b.pressed));
  }

  function drawDimButton() {
    const b = S2S.dimButton(state.dim);
    $("dim-view").textContent = b.label;
    $("dim-view").setAttribute("aria-pressed", String(b.pressed));
  }

  // Refit the map to the parcel in the current align mode.
  function refit() {
    home = fittedView();
    setNorth(home.bearing);
    $("sun-note").textContent = sunNote();
    if (webgl) {
      view = Object.assign({}, home, { transitionDuration: 400 });
      deckgl.setProps({ viewState: view });
      return Promise.resolve();
    }
    return drawMap();
  }

  function initControls() {
    drawAlignButton();
    $("align-view").addEventListener("click", function () {
      state.align = S2S.toggleAlign(state.align);
      drawAlignButton();
      refit().catch(showError);
    });
    drawDimButton();
    $("dim-view").addEventListener("click", function () {
      state.dim = S2S.toggleDim(state.dim);
      drawDimButton();
      drawMap().catch(showError);
    });
    $("reset-view").addEventListener("click", function () { refit().catch(showError); });
  }

  function setNorth(bearing) {
    $("north").querySelector("svg").style.transform = "rotate(" + S2S.northArrowAngle(bearing) + "deg)";
  }

  function initMap() {
    home = fittedView();
    view = home;
    deckgl = new deck.Deck({
      parent: $("map"),
      views: new deck.MapView({ repeat: false }),
      viewState: view,
      controller: { dragRotate: true, touchRotate: true },
      onViewStateChange: function (e) {
        view = e.viewState;
        deckgl.setProps({ viewState: view });
        setNorth(view.bearing);
      },
      getTooltip: function (info) {
        return info.layer && info.layer.id === "parcel" && index
          ? { text: index.site.name + "\n" + index.site.address }
          : null;
      },
      onHover: function (info) {
        if (info.layer && info.layer.id === "plan" && info.object) showCard(info.object, info.x, info.y);
        else hideCard();
      },
      layers: [],
    });
    setNorth(home.bearing);
  }

  async function drawMap() {
    const shadows = shadowMode();
    const rel = meta ? S2S.sunHoursImage(meta, state.month) : null; // Kept under the shadows
    $("sun-note").textContent = sunNote();
    $("sun-sub").textContent = sunSub();
    drawScrub();
    const shade = shadows ? await shadowFrames(state.month, state.hour) : null;
    if (!webgl) return drawFallback(rel, shade);
    const image = rel ? await loadImage(rel) : null;
    const make = {
      "sun-hours": function () {
        return new deck.BitmapLayer({
          id: "sun-hours",
          image: image,
          bounds: S2S.bitmapBounds(meta),
          textureParameters: { minFilter: "nearest", magFilter: "nearest" },
        });
      },
      dim: function () {
        return new deck.PolygonLayer({
          id: "dim",
          data: [{ polygon: S2S.dimPolygon(meta, ring) }],
          getPolygon: function (d) { return d.polygon; },
          getFillColor: S2S.dimColour(state.dim, dimRgb()),
          stroked: false,
        });
      },
      "parcel-halo": function () {
        return new deck.GeoJsonLayer({
          id: "parcel-halo",
          data: parcel,
          stroked: true,
          filled: false,
          getLineColor: [255, 255, 255, 255],
          getLineWidth: 6,
          lineWidthUnits: "pixels",
          lineJointRounded: true,
        });
      },
      plan: function () {
        return new deck.GeoJsonLayer({
          id: "plan",
          data: plan,
          stroked: true,
          filled: true,
          pointType: "circle",
          getFillColor: S2S.planColour,
          getLineColor: function (f) { const c = S2S.planColour(f); return [c[0] * 0.7, c[1] * 0.7, c[2] * 0.7, c[3]]; },
          getLineWidth: 1,
          lineWidthUnits: "pixels",
          getPointRadius: function (f) { return /tree/.test((f.properties || {}).category || "") ? 2.5 : 1; },
          pointRadiusUnits: "meters",
          opacity: shadows ? 0.3 : 1, // The shadows read through the beds
          pickable: true,
          autoHighlight: true,
          highlightColor: [255, 255, 255, 90],
        });
      },
      parcel: function () {
        return new deck.GeoJsonLayer({
          id: "parcel",
          data: parcel,
          stroked: true,
          filled: true,
          getFillColor: [255, 255, 255, 0],
          getLineColor: INK,
          getLineWidth: 2,
          lineWidthUnits: "pixels",
          lineJointRounded: true,
          pickable: true,
        });
      },
    };
    // Bottom to top, from lib.js: the dim wash only when the toggle is on, the outline last.
    make["shadow-a"] = function () {
      return new deck.BitmapLayer({ id: "shadow-a", image: shade.a, bounds: S2S.bitmapBounds(scrub),
        textureParameters: { minFilter: "nearest", magFilter: "nearest" } });
    };
    make["shadow-b"] = function () {
      return new deck.BitmapLayer({ id: "shadow-b", image: shade.b, bounds: S2S.bitmapBounds(scrub), opacity: shade.mix,
        textureParameters: { minFilter: "nearest", magFilter: "nearest" } });
    };
    const ids = S2S.mapLayerIds({ raster: !!image, shadows: !!shade, parcel: !!parcel, dim: state.dim && !!ring && !!meta, plan: !!plan });
    const layers = ids.map(function (id) { return make[id](); });
    deckgl.setProps({ layers: layers });
  }

  // Without WebGL2: the same picture, oriented and fitted the same way, on a 2D canvas.
  async function drawFallback(rel, shade) {
    const canvas = $("map-fallback");
    const size = mapSize();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(size[0] * dpr);
    canvas.height = Math.round(size[1] * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    home = fittedView();
    setNorth(home.bearing);
    const project = S2S.projector(home, size[0], size[1]);
    const path = function (pts) {
      pts.map(project).forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
      ctx.closePath();
    };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (rel) {
      const image = await loadImage(rel);
      const t = S2S.imageTransform(meta, project, image.naturalWidth, image.naturalHeight);
      ctx.save();
      ctx.transform(t[0], t[1], t[2], t[3], t[4], t[5]);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(image, 0, 0);
      ctx.restore();
    }
    if (shade) { // The hour's shadow over the colour map, cross-faded like the WebGL layers
      const t = S2S.imageTransform(scrub, project, scrub.width, scrub.height);
      ctx.save();
      ctx.transform(t[0], t[1], t[2], t[3], t[4], t[5]);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(shade.a, 0, 0);
      ctx.globalAlpha = shade.mix;
      ctx.drawImage(shade.b, 0, 0);
      ctx.restore();
    }
    if (rel) {
      if (ring && state.dim) {
        const c = S2S.dimColour(state.dim, dimRgb());
        ctx.beginPath();
        path(S2S.dimPolygon(meta, ring)[0]);
        path(ring);
        ctx.fillStyle = "rgba(" + c.slice(0, 3).join(",") + "," + c[3] / 255 + ")";
        ctx.fill("evenodd");
      }
    }
    if (plan) {
      (plan.features || []).forEach(function (f) {
        const g = f.geometry || {};
        const c = S2S.planColour(f);
        if (!c[3]) return;
        ctx.fillStyle = ctx.strokeStyle = "rgba(" + c.slice(0, 3).join(",") + "," + c[3] / 255 + ")";
        if (g.type === "Polygon") { ctx.beginPath(); path(g.coordinates[0]); ctx.fill(); }
        else if (g.type === "LineString") {
          ctx.beginPath();
          g.coordinates.map(project).forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
          ctx.lineWidth = 2; ctx.stroke();
        } else if (g.type === "Point") {
          const p = project(g.coordinates); ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, 2 * Math.PI); ctx.fill();
        }
      });
    }
    if (ring) {
      ctx.lineJoin = "round";
      ctx.beginPath();
      path(ring);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.strokeStyle = "rgb(" + INK.slice(0, 3).join(",") + ")";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  function sunSub() {
    if (shadowMode()) return "Shadows at the hour, " + MONTH_NAMES[Number(state.month) - 1] + " 15" + (meta && meta.year ? ", " + meta.year : "");
    if (!meta) return "Hours of direct sun per day";
    return state.month === "annual"
      ? "Mean hours of direct sun per day, " + (meta.year || "") + " (15th of each month)"
      : "Hours of direct sun on " + MONTH_NAMES[Number(state.month) - 1] + " 15" + (meta.year ? ", " + meta.year : "");
  }

  function sunNote() {
    if (!meta) return "No sun-hours raster in this output folder yet (run the summarize step).";
    const turned = home ? S2S.mapNote(S2S.orientationNote(home.bearing), state.dim) + " " : "";
    const still = webgl ? "" : "This browser has no WebGL2, so the map is a still picture. ";
    return (still + turned).trim();
  }

  function drawLegend() {
    if (!meta) { $("legend").hidden = true; return; }
    const lg = $("legend");
    lg.querySelector(".ramp").style.background = S2S.legendGradient(meta);
    const span = meta.vmax - meta.vmin;
    const th = (index.parcelSun && index.parcelSun.thresholds) || { partSun: 3, fullSun: 6 };
    const pct = function (h) { return (100 * (h - meta.vmin)) / span + "%"; };
    lg.querySelector(".band.shade").style.width = pct(th.partSun);
    lg.querySelector(".band.part").style.width = (100 * (th.fullSun - th.partSun)) / span + "%";
    lg.querySelector(".band.full").style.width = (100 * (meta.vmax - th.fullSun)) / span + "%";
    const ticks = lg.querySelector(".ticks");
    ticks.textContent = "";
    for (let h = meta.vmin; h <= meta.vmax; h += 3) {
      if (h !== meta.vmax && meta.vmax - h <= 3) continue; // room for the last label, which has the unit
      ticks.appendChild(el("span", h === meta.vmax ? h + " h/day" : String(h), { style: "left:" + pct(h) }));
    }
  }

  function fillMonths() {
    const box = $("month");
    segmented(box, ["annual"].concat(index.months), function (m) {
      return m === "annual" ? "Year" : MONTH_NAMES[m - 1];
    }, function (v) {
      state.month = v;
      if (v === "annual") { state.hour = null; stopPlay(); }
      else if (state.hour !== null && !(scrub && scrub.images[v])) state.hour = null;
      check(box, "data-month", v);
      drawMap().catch(showError);
    }, "data-month");
    box.querySelectorAll("button").forEach(function (b) {
      const m = b.getAttribute("data-month");
      if (meta && !S2S.sunHoursImage(meta, m === "annual" ? "annual" : Number(m))) b.disabled = true;
      if (!meta) b.disabled = true;
    });
    check(box, "data-month", state.month);
  }

  // ------------------------------------------------------------ renders

  function drawRender() {
    const g = S2S.gardenState(index);
    // "View larger" only over a render that exists (never "not yet", never mostly building).
    $("render-pop").hidden = !S2S.canPopOut(index, state.season, state.years);
    $("render").classList.toggle("zoomable", !$("render-pop").hidden);
    $("render-controls").hidden = !g.designed;
    $("no-garden").hidden = g.designed;
    $("no-garden").textContent = g.note;
    const vis = function (sty) {
      return S2S.frameVisibility({ tab: document.body.dataset.tab, failed3d: document.body.dataset.view3d === "fallback",
        designed: g.designed, stylized: sty });
    };
    $("render").closest("figure").hidden = !vis(false).render;
    if (!g.designed) {
      $("stylized-frame").hidden = true;
      $("render").hidden = true;
      $("render-missing").hidden = true;
      $("render-caption").textContent = "The sun numbers above still hold for the parcel.";
      return;
    }
    check($("season"), "data-value", state.season);
    check($("years"), "data-value", state.years);
    const rel = (index.renders[state.season] || {})[state.years];
    const img = $("render");
    const missing = $("render-missing");
    const label = SEASON_NAME[state.season] + " (" + SEASON_DATE[state.season] + "), year " + state.years;
    if (rel) {
      missing.hidden = true;
      img.hidden = false;
      img.src = rel;
      img.alt = "Planting design, " + label;
    } else {
      img.hidden = true;
      img.removeAttribute("src");
      missing.hidden = false;
      missing.textContent = "No render for " + label + " in this output folder yet.";
    }
    const sty = S2S.stylizedFor(index, state.season, state.years);
    $("stylized-frame").hidden = !vis(!!sty).stylized;
    if (sty) {
      $("stylized").src = sty;
      $("stylized").alt = "AI-stylized impression of the planting, " + label;
    } else {
      $("stylized").removeAttribute("src");
    }
    $("render-caption").textContent = label + ".";
    if (compareBox) drawCompare();
  }

  function fillRenders() {
    segmented($("season"), index.seasons, function (v) { return [SEASON_NAME[v] || v, SEASON_DATE[v] || ""]; },
      function (v) { state.season = v; drawRender(); });
    segmented($("years"), index.years, function (v) { return ["Year " + v, Number(v) === 0 ? "planting" : "+" + v + " yr"]; },
      function (v) { state.years = v; drawRender(); });
    $("season").querySelectorAll("button").forEach(function (b) { b.classList.add("accent"); });
    $("years").querySelectorAll("button").forEach(function (b) { b.classList.add("accent"); });
  }

  // ------------------------------------------------------------ the render, large
  //
  // A lightbox over the page with the same season and year controls. State
  // changes go through S2S.lightboxReduce; a season or year picked here is
  // also picked on the page, so closing leaves the page on the same frame.

  let lb = null; // the lightbox state from lib.js, or null when closed

  function fullscreenElement() { return document.fullscreenElement || document.webkitFullscreenElement || null; }
  function canFullscreen() {
    const box = $("lightbox");
    return !!(box.requestFullscreen || box.webkitRequestFullscreen) && document.fullscreenEnabled !== false;
  }

  function toggleFullscreen() {
    const box = $("lightbox");
    if (fullscreenElement()) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    } else if (canFullscreen()) {
      const p = (box.requestFullscreen || box.webkitRequestFullscreen).call(box);
      if (p && p.catch) p.catch(function (e) { console.error(e); });
    }
  }

  function drawFullButton() {
    const on = !!fullscreenElement();
    $("lb-full").textContent = on ? "Exit full screen" : "Full screen";
    $("lb-full").setAttribute("aria-pressed", String(on));
  }

  function fillLightbox() {
    segmented($("lb-season"), index.seasons, function (v) { return [SEASON_NAME[v] || v, SEASON_DATE[v] || ""]; },
      function (v) { lightbox({ type: "season", value: v }); });
    segmented($("lb-years"), index.years, function (v) { return ["Year " + v, Number(v) === 0 ? "planting" : "+" + v + " yr"]; },
      function (v) { lightbox({ type: "years", value: v }); });
    if (S2S.hasStylized(index)) {
      $("lb-kind").hidden = false;
      segmented($("lb-kind"), ["blender", "stylized"], function (v) { return v === "blender" ? "Blender" : "AI-stylized"; },
        function (v) { lightbox({ type: "kind", value: v }); }, "data-kind");
    }
    ["lb-season", "lb-years", "lb-kind"].forEach(function (id) {
      $(id).querySelectorAll("button").forEach(function (b) { b.classList.add("accent"); });
    });
    $("render-pop").addEventListener("click", openLightbox);
    $("render").addEventListener("click", function () { if (!$("render-pop").hidden) openLightbox(); });
    $("lb-close").addEventListener("click", closeLightbox);
    $("lb-full").hidden = !canFullscreen();
    $("lb-full").addEventListener("click", toggleFullscreen);
    document.addEventListener("fullscreenchange", drawFullButton);
    document.addEventListener("webkitfullscreenchange", drawFullButton);
    // A click on the dimmed backdrop (not the picture or a control) closes.
    $("lightbox").addEventListener("click", function (e) {
      if (e.target === $("lightbox") || e.target === $("lb-stage")) closeLightbox();
    });
    document.addEventListener("keydown", lightboxKeys, true);
  }

  function drawLightbox() {
    check($("lb-season"), "data-value", lb.season);
    check($("lb-years"), "data-value", lb.years);
    check($("lb-kind"), "data-kind", lb.kind);
    const img = $("lb-img");
    const caption = S2S.lightboxCaption(index, lb);
    $("lb-caption").textContent = caption;
    if (lb.src) {
      img.hidden = false;
      if (img.getAttribute("src") !== lb.src) img.src = lb.src;
      img.alt = "Planting design, " + caption;
      $("lb-missing").hidden = true;
    } else {
      img.hidden = true;
      img.removeAttribute("src");
      $("lb-missing").hidden = false;
      $("lb-missing").textContent = "No render for this season and year in this output folder yet.";
    }
    drawFullButton();
  }

  function lightbox(action) {
    if (!lb) return;
    if (action.type === "fullscreen") { toggleFullscreen(); return; }
    lb = S2S.lightboxReduce(lb, action, index);
    if (!lb.open) { closeLightbox(); return; }
    if (state.season !== lb.season || state.years !== lb.years) {
      state.season = lb.season;
      state.years = lb.years;
      drawRender();
    }
    drawLightbox();
  }

  function openLightbox() {
    const o = S2S.lightboxOpen(index, state);
    if (!o) return;
    lb = o;
    $("lightbox").hidden = false;
    document.body.classList.add("lb-open");
    drawLightbox();
    $("lb-close").focus();
  }

  function closeLightbox() {
    if (!lb) return;
    lb = null;
    if (fullscreenElement()) toggleFullscreen();
    $("lightbox").hidden = true;
    document.body.classList.remove("lb-open");
    // Back to the button; if the frame chosen inside has no render, to the page's season control.
    const back = !$("render-pop").hidden ? $("render-pop") : $("season").querySelector('[aria-checked="true"]');
    if (back) back.focus();
  }

  function focusables() {
    return Array.prototype.filter.call($("lightbox").querySelectorAll("button"), function (b) {
      return !b.disabled && b.offsetParent !== null;
    });
  }

  function lightboxKeys(e) {
    if (!lb) return;
    if (e.key === "Tab") { // keep focus inside the dialog
      const f = focusables();
      if (!f.length) return;
      const i = f.indexOf(document.activeElement);
      const next = e.shiftKey ? (i <= 0 ? f.length - 1 : i - 1) : (i < 0 || i === f.length - 1 ? 0 : i + 1);
      f[next].focus();
      e.preventDefault();
      return;
    }
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const action = S2S.lightboxKey(e.key, lb, index);
    if (!action) return;
    e.preventDefault();
    e.stopPropagation();
    lightbox(action);
  }

  // ------------------------------------------------------------ live banner
  //
  // s2s.serve writes live.json next to a site it is building. The page polls
  // it, shows the phase and per-step progress, and reloads when new outputs
  // (the sun maps, then the renders) have been staged.

  async function readLive() {
    try {
      const r = await fetch("live.json", { cache: "no-store" });
      return r.ok ? await r.json() : null;
    } catch (e) {
      return null;
    }
  }

  function drawLive(live) {
    const b = S2S.liveBanner(live);
    const box = $("live");
    box.hidden = !b.show;
    if (!b.show) return;
    box.dataset.tone = b.tone;
    $("live-text").textContent = b.text;
    $("live-note").textContent = b.note;
    const lot = $("live-lot");
    lot.hidden = !b.lot;
    if (b.lot) {
      lot.dataset.verdict = b.lot.verdict;
      $("live-lot-badge").textContent = b.lot.badge;
      $("live-lot-text").textContent = b.lot.text;
    }
    const rows = $("live-steps");
    rows.textContent = "";
    b.rows.forEach(function (r) {
      const row = el("div", null, { class: "live-step" });
      row.appendChild(el("span", r.label, { class: "k" }));
      const bar = el("span", null, { class: "bar" });
      bar.appendChild(el("i", null, { style: "width:" + r.pct + "%" }));
      row.appendChild(bar);
      row.appendChild(el("span", r.text, { class: "v" }));
      rows.appendChild(row);
    });
    const cancel = $("live-cancel");
    cancel.hidden = !b.cancel;
    cancel.onclick = function () {
      cancel.disabled = true;
      fetch(live.cancel, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
        .then(function () { return pollLive(); })
        .catch(function (e) { $("live-note").textContent = "Cancel failed: " + e.message; });
    };
  }

  async function pollLive() {
    const live = await readLive();
    if (live && liveSeen && (live.outputs !== liveSeen.outputs || (live.state === "done" && liveSeen.state !== "done"))) {
      location.reload();
      return live;
    }
    if (live && !liveSeen) liveSeen = { outputs: live.outputs, state: live.state };
    drawLive(live);
    return live;
  }

  async function watchLive() {
    const live = await pollLive();
    if (!live) return;
    const b = S2S.liveBanner(live);
    if (b.busy) setTimeout(watchLive, 3000);
  }

  // ------------------------------------------------------------ start

  // ------------------------------------------------------------ Sun scrubber
  //
  // scrub/scrub.json and one sprite a month (s2s.scrub.pack_shade): the shade
  // masks at 06:00-20:00 on the 15th. The map shows the shadows of the chosen
  // hour, cross-fading to the next one, with the clock and the sun's position.

  function shadowMode() {
    return state.hour !== null && !!scrub && state.month !== "annual" && !!scrub.images[state.month];
  }

  function monthFrames(month) {
    const m = String(month);
    if (!frames[m]) {
      frames[m] = loadImage("scrub/" + scrub.images[m]).then(function (img) {
        const out = [];
        for (let i = 0; i < scrub.frames; i++) out.push(createImageBitmap(img, 0, i * scrub.height, scrub.width, scrub.height));
        return Promise.all(out);
      });
    }
    return frames[m];
  }

  async function shadowFrames(month, hour) {
    const f = D.scrubFrame(scrub, month, hour);
    const all = await monthFrames(month);
    return { a: all[f.index], b: all[f.next], mix: f.mix };
  }

  function drawScrub() {
    if (!scrub) return;
    const on = shadowMode();
    $("scrub-off").setAttribute("aria-pressed", String(!on));
    $("legend").hidden = !meta; // The colour map stays, so its key does too
    $("shade-key").hidden = !on;
    const month = state.month === "annual" ? D.scrubMonth(scrub, 6) : Number(state.month);
    const hour = state.hour === null ? Number($("scrub-hour").value) : state.hour;
    if (state.hour !== null) $("scrub-hour").value = String(state.hour);
    const f = D.scrubFrame(scrub, month, hour);
    $("scrub-readout").textContent = on || state.hour !== null ? D.sunReadout(f)
      : "Press play for the shadows";
    $("scrub-play").setAttribute("aria-pressed", String(!!playing));
    $("scrub-play").setAttribute("aria-label", playing ? "Pause" : "Play the day");
  }

  let drawing = false;
  let again = false;
  function redraw() {
    if (drawing) { again = true; return; }
    drawing = true;
    drawMap().catch(showError).then(function () {
      drawing = false;
      if (again) { again = false; redraw(); }
    });
  }

  function pickMonth(want) {
    if (state.month === "annual" || !scrub.images[state.month]) {
      state.month = String(want || D.scrubMonth(scrub, 6));
      check($("month"), "data-month", state.month);
    }
  }

  function stopPlay() {
    if (playing) { cancelAnimationFrame(playing.raf); const done = playing.done; playing = null; if (done) done(); }
    if (scrub) drawScrub();
  }

  // Play from `from` to `to` hours over `seconds` (default: the whole day in 7 s, looping).
  function play(opts) {
    stopPlay();
    opts = opts || {};
    pickMonth(opts.month);
    if (opts.month) { state.month = String(opts.month); check($("month"), "data-month", state.month); }
    const h0 = opts.from != null ? opts.from : (state.hour !== null && state.hour < scrub.hours[scrub.hours.length - 1] ? state.hour : scrub.hours[0]);
    const h1 = opts.to != null ? opts.to : scrub.hours[scrub.hours.length - 1];
    const loop = opts.from == null;
    const rate = (h1 - h0) / (opts.seconds || 7 * (h1 - h0) / 14);
    state.hour = h0;
    let last = null;
    return new Promise(function (resolve) {
      playing = { raf: 0, done: resolve };
      const step = function (now) {
        if (!playing) return;
        if (last === null) last = now;
        const dt = (now - last) / 1000;
        last = now;
        state.hour = Math.min(h1, state.hour + dt * rate);
        redraw();
        if (state.hour >= h1) {
          if (loop) { state.hour = scrub.hours[0]; last = null; }
          else { const d = playing.done; playing = null; drawScrub(); d(); return; }
        }
        playing.raf = requestAnimationFrame(step);
      };
      playing.raf = requestAnimationFrame(step);
      drawScrub();
    });
  }

  function initScrub() {
    if (!D.hasScrub(scrub) || !webgl) return;
    $("scrub").hidden = false;
    $("scrub-hour").min = String(scrub.hours[0]);
    $("scrub-hour").max = String(scrub.hours[scrub.hours.length - 1]);
    $("scrub-hour").addEventListener("input", function () {
      stopPlay();
      pickMonth();
      state.hour = Number($("scrub-hour").value);
      redraw();
    });
    $("scrub-play").addEventListener("click", function () { if (playing) stopPlay(); else play(); });
    $("scrub-off").addEventListener("click", function () { stopPlay(); state.hour = null; redraw(); });
    document.addEventListener("keydown", function (e) {
      if ((e.key === "k" || e.key === "K") && !e.target.closest("input, textarea, select")) { if (playing) stopPlay(); else play(); }
    });
    drawScrub();
  }

  // ------------------------------------------------------------ Plant hover cards

  function escHtml(v) { return String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

  function showCard(feature, x, y) {
    const card = D.hoverCard(feature, state.years);
    const box = $("hover-card");
    if (!card) { box.hidden = true; return; }
    box.innerHTML = D.hoverHtml(card, escHtml);
    const w = $("map").getBoundingClientRect().width;
    box.style.left = Math.min(x, w - 320) + "px";
    box.style.top = y + "px";
    box.hidden = false;
  }

  function hideCard() { $("hover-card").hidden = true; }

  function featureCentre(f) {
    const g = f.geometry;
    if (g.type === "Point") return g.coordinates;
    const ring = g.type === "Polygon" ? g.coordinates[0] : g.type === "LineString" ? g.coordinates : null;
    if (!ring) return null;
    let x = 0, y = 0;
    ring.forEach(function (p) { x += p[0]; y += p[1]; });
    return [x / ring.length, y / ring.length];
  }

  // ------------------------------------------------------------ Before/after slider

  function drawCompare() {
    const modes = D.compareModes(index, state.season, state.years);
    const box = $("compare-mode");
    box.hidden = !modes.length || !S2S.gardenState(index).designed;
    const ids = ["off"].concat(modes.map(function (m) { return m.id; }));
    if (ids.indexOf(state.compare) < 0) state.compare = "off";
    if (box.childElementCount !== ids.length) {
      box.textContent = "";
      segmented(box, ids, function (id) {
        if (id === "off") return "One frame";
        return modes.filter(function (m) { return m.id === id; })[0].label;
      }, function (v) { state.compare = v; drawRender(); });
    }
    check(box, "data-value", state.compare);
    const mode = modes.filter(function (m) { return m.id === state.compare; })[0];
    $("compare").hidden = !mode;
    if (mode) {
      $("render").hidden = true;
      $("render-pop").hidden = true;
      compareBox.show(mode);
    }
  }

  function initCompare() {
    compareBox = window.S2SCompare.make($("compare"));
  }

  // ------------------------------------------------------------ Theme

  function dimRgb() {
    return document.documentElement.dataset.theme === "light" ? null : [11, 15, 20];
  }

  // theme.js owns the switch and the stored choice; the page only
  // redraws the map's dim wash when the theme changes, and hides its own
  // switch when the nav bar (which has one) is shown.
  function initTheme() {
    // With the nav bar (it has the brand and a switch) the page header keeps
    // only the tagline: one "Site to Seasons" on the page.
    // One Light/Dark switch per page: the nav bar's when there is a nav bar, else the page's own.
    const nav = S2S.navLinks(index.nav).length > 0;
    document.body.classList.toggle("has-nav", nav);
    $("theme-toggle").hidden = nav;
    new MutationObserver(function () { if (deckgl || !webgl) drawMap().catch(showError); })
      .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  // output/sites from this page: the "All sites" link points at ranking/index.html under it.
  function sitesRoot() {
    const back = index.site && index.site.back;
    return back ? back.replace(/(ranking\/)?index\.html$/, "") : null;
  }

  window.S2S_REDRAW = function () { if (index) drawRender(); };

  function showError(err) {
    console.error(err);
    $("answer-line").textContent = "Error: " + err.message;
  }

  async function main() {
    index = await getJSON("viewer.json");
    const loaded = await Promise.all([getJSON(index.sunHours), getJSON(index.parcel),
      getJSON(index.plan)]);
    meta = loaded[0];
    parcel = loaded[1];
    plan = loaded[2];
    scrub = index.scrub ? await getJSON(index.scrub).catch(function () { return null; }) : null;
    initTheme();
    watchLive().catch(function (e) { console.error(e); });
    ring = parcel ? S2S.parcelRing(parcel) : null;
    drawHeader();
    fillMonths();
    drawLegend();
    fillRenders();
    fillLightbox();
    initCompare();
    drawRender();
    sizeMap();
    webgl = S2S.hasWebGL(document);
    if (webgl) {
      initMap();
    } else {
      $("map").hidden = true;
      $("reset-view").hidden = true; // a still picture never moves off the parcel
      $("map-fallback").hidden = false;
      home = fittedView();
    }
    if (ring) initControls(); else $("map-controls").hidden = true;
    initScrub();
    await drawMap();
    document.body.dataset.ready = "true";
  }

  main().catch(showError);
})();
