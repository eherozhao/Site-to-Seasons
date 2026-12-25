// The address bar's checks while typing, with no network. Pure
// functions; s2s/ranking.py inlines this file into the ranking page, where it
// is window.S2SAddress, and tests/address_bar.test.js runs it under node.
// The server repeats every check (s2s.serve.normalise, s2s/address.py).
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.S2SAddress = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var ALLOWED_CHAR = /[0-9A-Za-z .,'#&\/-]/;
  var HOUSE = /^\d+[A-Za-z]?(-\d+[A-Za-z]?)?\s+\S/;
  var UNIT_WORDS = "(?:unit|apt|apartment|suite|ste)\\.?";
  var UNIT_PART = new RegExp("^(?:" + UNIT_WORDS + "\\s*#?\\s*|#\\s*)([0-9a-z][0-9a-z-]*)$", "i");
  var UNIT_TAIL = new RegExp("^(.*?\\S)\\s+(?:" + UNIT_WORDS + "\\s*#?\\s*|#\\s*)([0-9a-z][0-9a-z-]*)$", "i");
  var UNIT_HASH = /^(.*?\S)\s*#\s*([0-9a-z][0-9a-z-]*)$/i;
  var NUMBER = /^(\d+)([a-z]?)\s+(.+)$/i;

  // As s2s.serve.normalise writes it: spaces collapsed, ", " between parts.
  function tidy(text) {
    return String(text || "").replace(/\s+/g, " ").trim().replace(/\s*,\s*/g, ", ").replace(/^[ ,]+|[ ,]+$/g, "");
  }

  // [address without its unit, the unit or null], as s2s.address.split_unit.
  function splitUnit(text) {
    var a = tidy(text);
    var parts = a.split(", ");
    for (var i = 1; i < parts.length; i++) {
      var m = UNIT_PART.exec(parts[i].trim());
      if (m) return [parts.slice(0, i).concat(parts.slice(i + 1)).join(", "), m[1]];
    }
    var t = UNIT_TAIL.exec(parts[0]) || UNIT_HASH.exec(parts[0]);
    if (t && NUMBER.test(t[1])) return [[t[1]].concat(parts.slice(1)).join(", "), t[2]];
    return [a, null];
  }

  // The address to suggest for one with a unit: a one-letter unit on the
  // house number (123C NW Example St), else the address without the unit.
  function unitFix(text) {
    var s = splitUnit(text);
    if (!s[1]) return null;
    var parts = s[0].split(", ");
    var m = NUMBER.exec(parts[0]);
    if (m && !m[2] && /^[a-z]$/i.test(s[1])) {
      parts[0] = m[1] + s[1].toUpperCase() + " " + m[3];
      return parts.join(", ");
    }
    return s[0];
  }

  function badChars(text) {
    var seen = [];
    String(text || "").split("").forEach(function (ch) {
      if (!ALLOWED_CHAR.test(ch) && seen.indexOf(ch) < 0) seen.push(ch);
    });
    return seen;
  }

  // What to tell the visitor about ``text`` while they type:
  // { warning: "..." or "", fix: "123C NW Example St" or null, block: bool }.
  // ``block`` stops Generate (the server would refuse the address); a unit
  // only warns, since the server tries the fixed form itself.
  function check(text) {
    var a = tidy(text);
    if (!a) return { warning: "", fix: null, block: false };
    var bad = badChars(a);
    if (bad.length) {
      var shown = bad.map(function (ch) { return ch === " " ? "space" : ch; }).join(" ");
      return { warning: "Only letters, digits, spaces and . , ' # & / - are accepted; remove " + shown + ".",
        fix: null, block: true };
    }
    if (!/^\d/.test(a)) {
      return { warning: "Start with the house number, e.g. 219 2nd Ave S.", fix: null, block: true };
    }
    var fix = unitFix(a);
    if (fix) {
      return { warning: "Leave out the unit: we look up the whole lot. Did you mean " + fix + "?", fix: fix,
        block: false };
    }
    if (/\s/.test(a) && !HOUSE.test(a)) {
      return { warning: "Start with the house number, e.g. 219 2nd Ave S.", fix: null, block: true };
    }
    return { warning: "", fix: null, block: false };
  }

  // Whether Generate may send ``text``: a house number and a street.
  function ready(text) {
    var a = tidy(text);
    return !!a && !check(a).block && HOUSE.test(a);
  }

  return { tidy: tidy, splitUnit: splitUnit, unitFix: unitFix, check: check, ready: ready };
});
