// The ranking page's opening fly-over: the three cities side by
// side, each parcel an extruded column whose height and colour are its
// growing-season sun hours (kepler.gl's warm palette, a soft glow on a dark
// ground). Hover names a site; a click flies to it and opens its viewer.
// The data is embedded in the page (#flyover-data); nothing is fetched.
(function () {
  "use strict";
  const D = window.S2SDemo;
  const box = document.getElementById("flyover");
  const dataEl = document.getElementById("flyover-data");
  if (!box || !dataEl || typeof deck === "undefined") return;
  const sites = JSON.parse(dataEl.textContent).sites.filter(function (s) { return s.lon != null && s.lat != null; });
  if (!sites.length) { box.hidden = true; return; }
  const t0 = performance.now();
  const range = D.sunRange(sites);
  const canvasBox = document.getElementById("flyover-map");
  let hovered = null;
  let tour = null;
  let paused = false;

  function hasGL() {
    try { return !!document.createElement("canvas").getContext("webgl2"); } catch (e) { return false; }
  }
  if (!hasGL()) {
    // No WebGL2: the same columns as a still chart, one panel per city, each bar a link to its site.
    document.getElementById("flyover-note").textContent = "This browser has no WebGL2, so the map is a still chart.";
    const w = canvasBox.getBoundingClientRect().width || 900, h = canvasBox.getBoundingClientRect().height || 420;
    canvasBox.innerHTML = D.columnChartSvg(sites, w, h, range);
    document.getElementById("flyover-labels").innerHTML = "";
    document.body.dataset.flyover = "fallback";
    document.body.dataset.ready = "true";
    return;
  }

  const rect = canvasBox.getBoundingClientRect();
  const cities = D.cityViews(sites, rect.width / 3, rect.height);
  const views = cities.map(function (c, i) {
    return new deck.MapView({ id: c.id, x: (i * 100 / cities.length) + "%", width: (100 / cities.length) + "%", controller: true, repeat: false });
  });
  const home = {};
  const viewState = {};
  cities.forEach(function (c) { home[c.id] = c.view; viewState[c.id] = Object.assign({}, c.view); });
  document.getElementById("flyover-labels").innerHTML = cities.map(function (c) {
    return '<span style="width:' + (100 / cities.length) + '%">' + c.name.replace(/[<&>]/g, "") + " · " + c.sites + " sites</span>";
  }).join("");

  function colour(s, a) { return D.sunColour(s.sun == null ? range[0] : s.sun, range[0], range[1]).concat([a == null ? 255 : a]); }

  const GLOW = { blendColorOperation: "add", blendColorSrcFactor: "src-alpha", blendColorDstFactor: "one",
    blendAlphaOperation: "add", blendAlphaSrcFactor: "one", blendAlphaDstFactor: "one", depthWriteEnabled: false };

  function layers() {
    const out = [];
    [900, 520, 260].forEach(function (r, i) {
      out.push(new deck.ScatterplotLayer({
        id: "glow-" + i, data: sites, getPosition: function (s) { return [s.lon, s.lat]; },
        getRadius: r, radiusUnits: "meters", getFillColor: function (s) { return colour(s, 26 + i * 18); },
        parameters: GLOW, updateTriggers: { getFillColor: hovered },
      }));
    });
    out.push(new deck.ColumnLayer({
      id: "columns", data: sites, diskResolution: 24, radius: 140, extruded: true, pickable: true, autoHighlight: true,
      highlightColor: [255, 255, 255, 120],
      getPosition: function (s) { return [s.lon, s.lat]; },
      getElevation: function (s) { return D.columnHeight(s.sun); },
      getFillColor: function (s) { return colour(s, 235); },
      material: { ambient: 0.55, diffuse: 0.6, shininess: 40, specularColor: [255, 230, 200] },
    }));
    return out;
  }

  const deckgl = new deck.Deck({
    parent: canvasBox, views: views, viewState: viewState, layers: layers(),
    onViewStateChange: function (e) {
      viewState[e.viewId] = e.viewState;
      deckgl.setProps({ viewState: Object.assign({}, viewState) });
    },
    getTooltip: function (info) {
      const s = info.object;
      if (!s) return null;
      const esc = function (v) { return String(v == null ? "" : v).replace(/[&<>"]/g, function (c) { return "&#" + c.charCodeAt(0) + ";"; }); };
      return {
        html: "<b>" + esc(s.title) + "</b><div>" + esc(s.place) + "</div><div>" +
          (s.sun == null ? "no sun yet" : esc(s.sun.toFixed(1)) + " h of sun a day, Apr–Sep") + (s.verdict ? " · " + esc(s.verdict) : "") +
          "</div><div class='rank'>#" + esc(s.rank || "–") + " of " + sites.length + "</div>",
        style: { background: "rgba(14,19,26,0.92)", color: "#e8edf2", borderRadius: "8px", padding: "8px 10px",
          fontSize: "13px", border: "1px solid rgba(255,255,255,0.12)", maxWidth: "260px" },
      };
    },
    onClick: function (info) { if (info.object) fly(info.object.dir); },
    onAfterRender: function () {
      if (!document.body.dataset.flyoverFirstFrame) {
        document.body.dataset.flyoverFirstFrame = String(Math.round(performance.now() - t0));
        document.body.dataset.flyoverPageMs = String(Math.round(performance.now()));
      }
    },
  });

  function cityOf(dir) { const s = sites.filter(function (x) { return x.dir === dir; })[0]; return s || null; }

  function setView(city, v, ms) {
    viewState[city] = Object.assign({}, v, ms ? { transitionDuration: ms, transitionInterpolator: new deck.FlyToInterpolator({ speed: 1.4 }) } : {});
    deckgl.setProps({ viewState: Object.assign({}, viewState) });
  }

  function stopTour() { if (tour) { cancelAnimationFrame(tour); tour = null; } }

  // Turn every panel slowly for `seconds`.
  function startTour(seconds) {
    stopTour();
    const start = performance.now();
    let last = start;
    const dur = (seconds || 18) * 1000;
    return new Promise(function (resolve) {
      const step = function (now) {
        const dt = now - last;
        last = now;
        if (!paused) {
          cities.forEach(function (c) {
            const v = viewState[c.id];
            viewState[c.id] = Object.assign({}, v, { bearing: v.bearing + dt * 0.004, transitionDuration: 0 });
          });
          deckgl.setProps({ viewState: Object.assign({}, viewState) });
        }
        if (now - start < dur) tour = requestAnimationFrame(step);
        else { tour = null; resolve(); }
      };
      tour = requestAnimationFrame(step);
    });
  }

  function focus(city) {
    stopTour();
    const c = cities.filter(function (x) { return x.id === city; })[0];
    if (!c) return null;
    setView(city, Object.assign({}, home[city], { zoom: home[city].zoom + 0.8, pitch: 55 }), 1500);
    canvasBox.querySelectorAll(".focus").forEach(function (n) { n.remove(); });
    return null;
  }

  // Fly a site's panel down onto it, then open its viewer.
  function fly(dir, open) {
    stopTour();
    const s = cityOf(dir);
    if (!s) return null;
    setView(s.city, { longitude: s.lon, latitude: s.lat, zoom: 16.2, pitch: 60, bearing: 20 }, 2200);
    return new Promise(function (resolve) {
      setTimeout(function () {
        if (open !== false) location.href = s.viewer;
        resolve();
      }, 2400);
    });
  }

  document.querySelectorAll("[data-fly]").forEach(function (a) {
    a.addEventListener("mouseenter", function () { hovered = a.getAttribute("data-fly"); });
  });

  document.body.dataset.ready = "true";
})();
