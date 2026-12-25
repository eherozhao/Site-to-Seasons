// The before/after slider: two frames in one box, the right one
// clipped at a draggable divider. Keyboard: ←/→ 5%, PageUp/PageDown 20%,
// Home/End. Used by the site page (app.js).
(function () {
  "use strict";
  const D = window.S2SDemo;

  function make(box) {
    box.classList.add("compare");
    box.innerHTML = "";
    const a = document.createElement("img");
    const b = document.createElement("img");
    a.className = "cmp-a";
    b.className = "cmp-b";
    a.alt = b.alt = "";
    const la = document.createElement("span");
    const lb = document.createElement("span");
    la.className = "cmp-label left";
    lb.className = "cmp-label right";
    const bar = document.createElement("div");
    bar.className = "cmp-bar";
    bar.setAttribute("role", "slider");
    bar.setAttribute("tabindex", "0");
    bar.setAttribute("aria-valuemin", "0");
    bar.setAttribute("aria-valuemax", "100");
    bar.setAttribute("aria-label", "Before and after divider");
    bar.innerHTML = '<span class="cmp-knob" aria-hidden="true">⟷</span>';
    [a, b, la, lb, bar].forEach(function (n) { box.appendChild(n); });
    let value = 50;
    let anim = null;

    function set(v) {
      value = Math.max(0, Math.min(100, v));
      b.style.clipPath = "inset(0 0 0 " + value + "%)";
      bar.style.left = value + "%";
      bar.setAttribute("aria-valuenow", String(Math.round(value)));
      bar.setAttribute("aria-valuetext", Math.round(value) + "%: " + la.textContent + " on the left, " + lb.textContent + " on the right");
    }

    function fromEvent(e) {
      const r = box.getBoundingClientRect();
      set(100 * (e.clientX - r.left) / r.width);
    }

    let drag = false;
    box.addEventListener("pointerdown", function (e) { drag = true; stop(); box.setPointerCapture(e.pointerId); fromEvent(e); e.preventDefault(); });
    box.addEventListener("pointermove", function (e) { if (drag) fromEvent(e); });
    box.addEventListener("pointerup", function () { drag = false; });
    box.addEventListener("pointercancel", function () { drag = false; });
    bar.addEventListener("keydown", function (e) {
      const v = D.sliderKey(value, e.key);
      if (v === null) return;
      e.preventDefault();
      e.stopPropagation();
      stop();
      set(v);
    });

    function stop() { if (anim) { cancelAnimationFrame(anim); anim = null; } }

    // Sweep the divider right to left and back over `seconds`.
    function sweep(seconds) {
      stop();
      const t0 = performance.now();
      const dur = (seconds || 4) * 1000;
      return new Promise(function (resolve) {
        const step = function (now) {
          const x = Math.min(1, (now - t0) / dur);
          set(50 + 42 * Math.sin(x * 2 * Math.PI));
          if (x < 1) anim = requestAnimationFrame(step);
          else { anim = null; set(50); resolve(); }
        };
        anim = requestAnimationFrame(step);
      });
    }

    function show(mode) {
      a.src = mode.left.src;
      b.src = mode.right.src;
      a.alt = mode.left.label;
      b.alt = mode.right.label;
      la.textContent = mode.left.label;
      lb.textContent = mode.right.label;
      set(value);
    }

    set(50);
    return { show: show, set: set, sweep: sweep, value: function () { return value; } };
  }

  window.S2SCompare = { make: make };
})();
