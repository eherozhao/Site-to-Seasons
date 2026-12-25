// The viewer's nav bar (viewer/lib.js navLinks) and the shared theme switch (viewer/theme.js).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const S2S = require(path.join(__dirname, "..", "viewer", "lib.js"));
const Theme = require(path.join(__dirname, "..", "viewer", "theme.js"));

test("the bar keeps relative links and their current flag", () => {
  const nav = [
    { label: "Ranking", href: "../../index.html", current: false },
    { label: "3D demo (Kerry Park)", href: "../../seattle/1731800300/index.html#3d", current: true },
  ];
  assert.deepEqual(S2S.navLinks(nav), nav);
});

test("the bar drops links that leave the site or are malformed", () => {
  const nav = [
    { label: "x", href: "https://example.com/" },
    { label: "x", href: "javascript:alert(1)" },
    { label: "x", href: "/etc/passwd" },
    { label: "x", href: "..\\..\\x" },
    { label: 3, href: "a.html" },
    null,
    { label: "About", href: "../../about/index.html" },
  ];
  assert.deepEqual(S2S.navLinks(nav), [{ label: "About", href: "../../about/index.html", current: false }]);
  assert.deepEqual(S2S.navLinks(undefined), []);
});

test("the theme is dark by default and flips to light", () => {
  assert.equal(Theme.DEFAULT, "dark");
  assert.equal(Theme.valid(null), "dark");
  assert.equal(Theme.valid("light"), "light");
  assert.equal(Theme.other("dark"), "light");
  assert.equal(Theme.other("light"), "dark");
  assert.equal(Theme.label("dark"), "Light");
});
