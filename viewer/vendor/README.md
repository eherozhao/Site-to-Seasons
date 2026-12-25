# Vendored files

The viewer runs offline, so deck.gl is checked in rather than loaded from a CDN.

| File | Package | Version | License | sha256 |
|---|---|---|---|---|
| `deck.gl-9.4.2.min.js` | `deck.gl` (npm, `dist.min.js`, the UMD bundle that defines `window.deck`) | 9.4.2 | MIT (`deck.gl-LICENSE`) | `976eff45d3ff8416003626ace677239e8998243e900a14f8faee64a5c43eb951` |

Source: the npm registry tarball `deck.gl-9.4.2.tgz`, whose sha512 integrity
`sha512-63DIvk5URV6AuEvu4jpQSiaiJuf2/ezq8fal29Yf7v/Mk79Srjmwelcn1KvWOej+9uxgfWl4EgULXQAj3vdJ9A==`
matched the registry's. `tests/test_viewer.py` checks the sha256 above.

To upgrade, replace the file, update `DECK_VERSION` and `DECK_SHA256` in
`s2s/viewer.py`, the `<script>` tag in `index.html` and this table.
