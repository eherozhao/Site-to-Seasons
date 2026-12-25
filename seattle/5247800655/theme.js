// Site to Seasons shared theme switch.
// Dark by default; the choice is kept in localStorage "s2s.theme". Load it in
// <head> so the theme is set before the first paint. Any button with
// data-s2s-theme-toggle flips it.
(function (factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else window.S2STheme = factory();
})(function () {
  var KEY = "s2s.theme";
  var DEFAULT = "dark";

  function valid(t) { return t === "light" || t === "dark" ? t : DEFAULT; }
  function other(t) { return valid(t) === "dark" ? "light" : "dark"; }
  function label(t) { return valid(t) === "dark" ? "Light" : "Dark"; }

  function stored() {
    try { return valid(window.localStorage && localStorage.getItem(KEY)); } catch (e) { return DEFAULT; }
  }
  function apply(t) {
    t = valid(t);
    document.documentElement.setAttribute("data-theme", t);
    var bs = document.querySelectorAll("[data-s2s-theme-toggle]");
    for (var i = 0; i < bs.length; i++) {
      bs[i].textContent = label(t);
      bs[i].setAttribute("aria-label", "Switch to the " + other(t) + " theme");
    }
    return t;
  }
  function wire() {
    var bs = document.querySelectorAll("[data-s2s-theme-toggle]");
    for (var i = 0; i < bs.length; i++) {
      bs[i].addEventListener("click", function () {
        var t = apply(other(document.documentElement.getAttribute("data-theme")));
        try { if (window.localStorage) localStorage.setItem(KEY, t); } catch (e) { /* storage off */ }
      });
    }
    apply(stored());
  }

  if (typeof document !== "undefined") {
    apply(stored());
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
    else wire();
  }
  return { KEY: KEY, DEFAULT: DEFAULT, valid: valid, other: other, label: label };
});
