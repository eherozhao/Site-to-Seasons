// S2s/address_bar.js, the address bar's checks while typing.
// Run by tests/test_serve_address.py (node --test).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const A = require(path.join(__dirname, "..", "s2s", "address_bar.js"));

test("a unit is warned about, with the fix, and does not block", () => {
  const r = A.check("123 NW Example ST, Unit C");
  assert.equal(r.fix, "123C NW Example ST");
  assert.equal(r.warning, "Leave out the unit: we look up the whole lot. Did you mean 123C NW Example ST?");
  assert.equal(r.block, false);
  assert.equal(A.ready("123 NW Example ST, Unit C"), true);
  assert.equal(A.check("123 NW Example St #C").fix, "123C NW Example St");
  assert.equal(A.check("123 NW Example St, #C, Seattle").fix, "123C NW Example St, Seattle");
  assert.equal(A.check("1635 11th Ave Apt 2").fix, "1635 11th Ave");
  assert.equal(A.check("500 Pine St, Suite 300").fix, "500 Pine St");
  assert.equal(A.check("123B NW Example St, Unit C").fix, "123B NW Example St");
});

test("no house number or a character outside the list blocks Generate", () => {
  const n = A.check("NW Example St");
  assert.equal(n.block, true);
  assert.match(n.warning, /Start with the house number, e\.g\. 219 2nd Ave S\./);
  const b = A.check("1635 11th Ave; rm");
  assert.equal(b.block, true);
  assert.match(b.warning, /remove ;\./);
  assert.match(A.check("1635 <b> Ave").warning, /remove < >\./);
  assert.equal(A.ready("1635 11th Ave; rm"), false);
  assert.equal(A.ready("NW Example St"), false);
});

test("good addresses get no warning, and typing a number alone is not nagged", () => {
  for (const a of ["1635 11th Ave", "123C NW Example St", "123 C NW Example St", "4612 Berkman Dr, Austin, TX 78723",
    "1100 Melville St", "2290 W 4th Ave, Vancouver, BC", "1635"]) {
    assert.deepEqual(A.check(a), { warning: "", fix: null, block: false }, a);
  }
  assert.deepEqual(A.check("   "), { warning: "", fix: null, block: false });
  assert.equal(A.ready("1635"), false);
  assert.equal(A.ready("123C NW Example St"), true);
});

test("tidy and splitUnit follow the server's normalise and split_unit", () => {
  assert.equal(A.tidy("  1635   11th Ave ,  Seattle "), "1635 11th Ave, Seattle");
  assert.deepEqual(A.splitUnit("123 NW Example ST, Unit C, Seattle"), ["123 NW Example ST, Seattle", "C"]);
  assert.deepEqual(A.splitUnit("1635 11th Ave, Apt. 2, Seattle"), ["1635 11th Ave, Seattle", "2"]);
  assert.deepEqual(A.splitUnit("1635 11th Ave, Seattle"), ["1635 11th Ave, Seattle", null]);
});
