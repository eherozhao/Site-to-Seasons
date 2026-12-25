// Site to Seasons viewer: the 3D and Video tabs of the planting card.
// Only a site whose viewer.json names a 3D view (view3d) or a video gets tabs.
// Logic lives in view3d_lib.js (window.S2S3D); the season, growth-year and
// month buttons are app.js's, read from the page so the two stay in step.
// Every file is read relative to this page; nothing comes from the network.
(function () {
  "use strict";

  const L = window.S2S3D;
  const S2S = window.S2S;
  const MODE = deck.COORDINATE_SYSTEM.METER_OFFSETS;
  const state = { tab: "render", season: "summer", years: "10", month: "annual", orbit: false, sun: true };
  let index = null, view = null, base = "", data = null, groundMesh = null, sunMeta = null;
  let deckgl = null, current = null, started = false, failed = false;
  let drawn = new Set(), ids = [], frames = [];

  function $(id) { return document.getElementById(id); }

  function el(tag, attrs, text) {
    const n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text !== undefined) n.textContent = text;
    return n;
  }

  async function getJSON(rel) {
    const r = await fetch(rel, { cache: "no-store" });
    if (!r.ok) throw new Error(rel + ": HTTP " + r.status);
    return r.json();
  }

  async function getBuffer(rel) {
    const r = await fetch(rel);
    if (!r.ok) throw new Error(rel + ": HTTP " + r.status);
    return r.arrayBuffer();
  }

  // ------------------------------------------------------------ the tabs

  function buildTabs(list) {
    const card = $("planting");
    const figure = card.querySelector(".render-frame");
    const bar = el("div", { id: "view-tabs", class: "seg view-tabs", role: "tablist", "aria-label": "View" });
    list.forEach(function (t) {
      const b = el("button", { type: "button", role: "tab", "data-tab": t, "aria-selected": String(t === "render") },
        L.tabLabel(t));
      b.addEventListener("click", function () { pick(t); });
      bar.appendChild(b);
    });
    card.querySelector(".card-head").after(bar);
    if (list.indexOf("3d") >= 0) {
      const cap = el("p", { id: "view-tabs-note", class: "view-tabs-note" }, "Season and year change the 3D model too.");
      bar.after(cap);
    }
    if (list.indexOf("3d") >= 0) figure.after(build3dFrame());
    if (list.indexOf("video") >= 0) figure.after(buildVideoFrame());
  }

  function build3dFrame() {
    const box = el("div", { id: "view3d", class: "view3d-frame", hidden: "" });
    box.appendChild(el("div", { id: "view3d-canvas", class: "view3d-canvas", role: "img",
      "aria-label": "Interactive 3D model of the planting and its neighbours over the sun-hours map" }));
    box.appendChild(el("p", { id: "view3d-loading", class: "view3d-loading", role: "status", "aria-live": "polite" },
      L.loadingText(0, 0)));
    const ctl = el("div", { class: "view3d-controls" });
    const reset = el("button", { id: "view3d-reset", type: "button", class: "btn small" }, "Reset view");
    reset.addEventListener("click", resetView);
    const orbit = el("button", { id: "view3d-orbit", type: "button", class: "btn small", "aria-pressed": "false" },
      L.orbitButton(false).label);
    orbit.addEventListener("click", function () { setOrbit(!state.orbit); });
    const sun = el("button", { id: "view3d-sun", type: "button", class: "btn small", "aria-pressed": "true" },
      L.sunButton(true).label);
    sun.addEventListener("click", function () {
      state.sun = !state.sun;
      const lab = L.sunButton(state.sun);
      sun.textContent = lab.label;
      sun.setAttribute("aria-pressed", String(lab.pressed));
      redraw();
    });
    const full = el("button", { id: "view3d-full", type: "button", class: "btn small" }, "Full screen");
    full.addEventListener("click", toggleFullscreen);
    ctl.appendChild(reset);
    ctl.appendChild(orbit);
    ctl.appendChild(sun);
    ctl.appendChild(full);
    box.appendChild(ctl);
    box.appendChild(el("p", { id: "view3d-help", class: "view3d-help" },
      "Drag to move, right-drag or Ctrl-drag to turn and tilt, scroll or pinch to zoom."));
    box.appendChild(el("p", { id: "view3d-note", class: "view3d-note", hidden: "" }));
    return box;
  }

  function buildVideoFrame() {
    const box = el("div", { id: "view-video", class: "video-frame", hidden: "" });
    const v = el("video", { id: "video", muted: "", loop: "", playsinline: "", controls: "", preload: "metadata" });
    v.muted = true;
    v.src = index.video;
    box.appendChild(v);
    return box;
  }

  function pick(tab) {
    state.tab = tab;
    document.querySelectorAll("#view-tabs button").forEach(function (b) {
      b.setAttribute("aria-selected", String(b.getAttribute("data-tab") === tab));
    });
    const show3d = tab === "3d" && !failed;
    document.body.dataset.tab = tab;
    const v = window.S2S.frameVisibility({ tab: tab, failed3d: failed, designed: true });
    $("planting").querySelector(".render-frame").hidden = !v.render;
    if ($("stylized-frame") && !v.render) $("stylized-frame").hidden = true;
    if ($("view3d")) $("view3d").hidden = !v.view3d;
    if (window.S2S_REDRAW) window.S2S_REDRAW(); // the render card re-applies the frames for this tab
    if ($("view-video")) {
      $("view-video").hidden = tab !== "video";
      if (tab === "video") $("video").play().catch(function () {});
      else $("video").pause();
    }
    if (show3d) start3d();
    else setOrbit(false);
  }

  // ------------------------------------------------------------ the 3D view

  function fail(reason, err) {
    if (err) console.error(err);
    failed = true;
    setOrbit(false);
    $("view3d-canvas").hidden = true;
    $("view3d-loading").hidden = true;
    $("view3d").querySelector(".view3d-controls").hidden = true;
    $("view3d-help").hidden = true;
    const note = $("view3d-note");
    note.hidden = false;
    note.textContent = L.fallbackNote(reason, !!index.video);
    $("view3d").dataset.fallback = reason;
    document.body.dataset.view3d = "fallback";
    if (state.tab === "3d") {
      if (index.video) pick("video");
      else $("planting").querySelector(".render-frame").hidden = false;
    }
  }

  function size() {
    const r = $("view3d-canvas").getBoundingClientRect();
    return [Math.max(1, r.width), Math.max(1, r.height)];
  }

  function resetView() {
    if (!deckgl) return;
    const s = size();
    current = Object.assign(L.homeView(view, s[0], s[1]), { transitionDuration: 600 });
    deckgl.setProps({ viewState: current });
  }

  function toggleFullscreen() {
    const box = $("view3d");
    if (document.fullscreenElement) document.exitFullscreen().catch(function () {});
    else if (box.requestFullscreen) box.requestFullscreen().catch(function () {});
  }

  document.addEventListener("fullscreenchange", function () {
    const b = $("view3d-full");
    if (b) b.textContent = document.fullscreenElement ? "Exit full screen" : "Full screen";
  });

  function setOrbit(on) {
    state.orbit = !!on;
    const b = $("view3d-orbit");
    if (b) {
      const lab = L.orbitButton(state.orbit);
      b.textContent = lab.label;
      b.setAttribute("aria-pressed", String(lab.pressed));
    }
    if (state.orbit) requestAnimationFrame(orbitTick);
  }

  let lastTick = null;
  function orbitTick(t) {
    if (!state.orbit || !deckgl) { lastTick = null; return; }
    if (lastTick !== null && current) {
      const dt = Math.min(0.1, (t - lastTick) / 1000);
      current = Object.assign({}, current, { bearing: L.orbitBearing(current.bearing, dt), transitionDuration: 0 });
      deckgl.setProps({ viewState: current });
    }
    lastTick = t;
    requestAnimationFrame(orbitTick);
  }

  function lighting() {
    const sun = view.sun[state.season] || view.sun.summer;
    return new deck.LightingEffect({
      ambient: new deck.AmbientLight({ color: [255, 255, 255], intensity: 1.0 }),
      sun: new deck.DirectionalLight({ color: [255, 247, 232], intensity: 1.6, direction: L.sunDirection(sun) }),
    });
  }

  function onFirstDraw(id) {
    return function () {
      drawn.add(id);
      showLoading();
    };
  }

  // Each layer draws once its glb has loaded; a glb loaded before draws at once.
  function showLoading() {
    const done = ids.filter(function (id) { return drawn.has(id); }).length;
    const text = L.loadingText(done, ids.length);
    $("view3d-loading").textContent = text;
    $("view3d-loading").hidden = !text;
    document.body.dataset.view3d = text ? "loading" : "ready";
  }

  function sunImage() {
    return sunMeta ? S2S.sunHoursImage(sunMeta, state.month) : null;
  }

  function layers() {
    const origin = [view.origin.lon, view.origin.lat, 0];
    const common = { coordinateSystem: MODE, coordinateOrigin: origin };
    const out = [];
    const tex = state.sun ? sunImage() : null;
    out.push(new deck.SimpleMeshLayer(Object.assign({
      id: tex ? "ground-sun" : "ground-plain", data: [0], mesh: groundMesh, getPosition: [0, 0, 0],
      getColor: tex ? [255, 255, 255, 255] : view.groundColour || [74, 79, 46, 255],
      texture: tex, textureParameters: { minFilter: "nearest", magFilter: "nearest" },
      material: { ambient: 0.85, diffuse: 0.2, shininess: 0, specularColor: [0, 0, 0] },
    }, common)));
    out.push(new deck.ScenegraphLayer(Object.assign({
      id: "scene", data: [0], scenegraph: base + view.scene, getPosition: [0, 0, 0], _lighting: "pbr",
      onFirstDraw: onFirstDraw("scene"),
    }, common)));
    out.push(new deck.PathLayer(Object.assign({
      id: "parcel-halo", data: view.parcel, getPath: function (d) { return d; }, getColor: [255, 255, 255, 255],
      getWidth: 6, widthUnits: "pixels", jointRounded: true,
    }, common)));
    out.push(new deck.PathLayer(Object.assign({
      id: "parcel", data: view.parcel, getPath: function (d) { return d; }, getColor: [23, 32, 28, 255],
      getWidth: 2.5, widthUnits: "pixels", jointRounded: true,
    }, common)));
    const plants = L.plantLayers(view, data, state.season, state.years);
    plants.forEach(function (p) {
      out.push(new deck.ScenegraphLayer(Object.assign({
        id: p.id, scenegraph: base + p.file, _lighting: "pbr",
        data: { length: p.length },
        getPosition: function (_, o) { const i = o.index * 3; return [p.position[i], p.position[i + 1], p.position[i + 2]]; },
        getScale: function (_, o) { const i = o.index * 3; return [p.scale[i], p.scale[i + 1], p.scale[i + 2]]; },
        getOrientation: function (_, o) { const i = o.index * 3; return [p.orientation[i], p.orientation[i + 1], p.orientation[i + 2]]; },
        getColor: function (_, o) { const i = o.index * 4; return [p.color[i], p.color[i + 1], p.color[i + 2], 255]; },
        onFirstDraw: onFirstDraw(p.id + "@" + p.file),
      }, common)));
    });
    ids = ["scene"].concat(plants.map(function (p) { return p.id + "@" + p.file; }));
    $("view3d").dataset.plantLayers = String(plants.length);
    $("view3d").dataset.triangles = String(L.triangles(view, plants));
    return out;
  }

  function redraw() {
    if (!deckgl) return;
    const ls = layers();
    showLoading();
    deckgl.setProps({ layers: ls, effects: [lighting()] });
  }

  async function start3d() {
    if (started) return;
    started = true;
    if (!S2S.hasWebGL(document)) { fail("nowebgl"); return; }
    try {
      document.body.dataset.view3d = "loading";
      $("view3d-loading").textContent = L.loadingText(0, 0);
      const bufs = await Promise.all([getBuffer(base + view.plants.file), getBuffer(base + view.ground.file),
        index.sunHours ? getJSON(index.sunHours) : Promise.resolve(null)]);
      data = L.arrays(bufs[0], view.plants.arrays, view.plants.count);
      groundMesh = L.groundMesh(bufs[1], view.ground);
      sunMeta = bufs[2];
      const s = size();
      current = L.homeView(view, s[0], s[1]);
      deckgl = new deck.Deck({
        parent: $("view3d-canvas"),
        views: new deck.MapView({ repeat: false, nearZMultiplier: 0.05, farZMultiplier: 4 }),
        viewState: current,
        controller: { dragRotate: true, touchRotate: true, inertia: true },
        onViewStateChange: function (e) {
          current = e.viewState;
          if (e.interactionState && (e.interactionState.isDragging || e.interactionState.isZooming) && state.orbit) setOrbit(false);
          deckgl.setProps({ viewState: current });
        },
        onAfterRender: function () {
          const t = performance.now();
          frames.push(t);
          while (frames.length > 2 && t - frames[0] > 2000) frames.shift();
          const f = L.fps(frames);
          if (f) $("view3d").dataset.fps = f.toFixed(1);
        },
        onError: function (err) { fail("error", err); },
        layers: [],
      });
      // For the console.
      window.S2S_VIEW3D = { deck: function () { return deckgl; }, state: state, resetView: resetView, setOrbit: setOrbit,
        set: function (v) { current = v; deckgl.setProps({ viewState: current }); } };
      redraw();
    } catch (err) {
      fail("error", err);
    }
  }

  // Follow app.js's season, growth-year and month buttons.
  function follow(boxId, attr, key) {
    const box = $(boxId);
    if (!box) return;
    box.addEventListener("click", function (e) {
      const b = e.target.closest("button");
      if (!b || b.disabled) return;
      const v = b.getAttribute(attr);
      if (v === null || v === state[key]) return;
      state[key] = v;
      if (deckgl) redraw();
    });
    const on = box.querySelector("button[aria-checked=true]");
    if (on) state[key] = on.getAttribute(attr);
  }

  async function main() {
    index = await getJSON("viewer.json");
    const list = L.tabs(index);
    if (!list.length) return; // no tabs on a site without a 3D view or video
    if (index.view3d) {
      view = await getJSON(index.view3d);
      base = L.baseDir(index.view3d);
    }
    buildTabs(list);
    // app.js fills the buttons; wait for its first draw, then read them.
    const ready = function () {
      follow("season", "data-value", "season");
      follow("years", "data-value", "years");
      follow("month", "data-month", "month");
    };
    if (document.body.dataset.ready === "true") ready();
    else new MutationObserver(function (m, obs) {
      if (document.body.dataset.ready === "true") { obs.disconnect(); ready(); }
    }).observe(document.body, { attributes: true, attributeFilter: ["data-ready"] });
    const hash = (location.hash || "").replace("#", "");
    if (hash === "3d" || hash === "video") pick(hash);
  }

  main().catch(function (err) { console.error(err); });
})();
