# Planting styles

One file per style, read by `s2s/styles.py`. A plan names its style
(`"style": "hill_country"`); `s2s/plangen.py` lays a parcel out from the
style's palette and sun picks, and `s2s/scene.py` renders it with the
style's habits and look. The six plant categories and their growth curves
stay in `plants/categories.yaml`, shared by every style.

| Style | Cities | Garden |
|---|---|---|
| `pnw_woodland` | Seattle, Vancouver | Pacific Northwest woodland garden |
| `meadow` | (none) | New Perennial meadow walk (The planting plan's first look) |
| `hill_country` | Austin | Dry, water-wise Texas Hill Country garden |

`s2s/sources.py` names each city's style.

## Keys

- `name`, `title`, `description`, `cities`.
- `bright_h`: part sun at or above this many hours is the brighter `sun`
  tier. Tiers: `shade` (under 3 h), `part`, `sun` (from `bright_h` to 6 h),
  `full` (6 h or more), from the growing-season (April-September) sun.
- `canopy_shadow_check`: when true, canopy trees must not shade the
  sunniest beds of plants that need sun (Seattle); false in Austin, where
  the trees are planted to make shade.
- `palette`: one entry per plant: `category`, `habit` (shared or the
  style's own), `spacing_m`, `species` (an example label per tier, labels
  only), `zones` (the sun zones it may go in, `shade`, `part_sun`,
  `full_sun`) and `role`.
- `pick`: palette entries per tier, `<tier>` and `<tier>_edge` (beds by the
  path take the low edging plants), and `canopy` for beds under the style's
  canopy trees. `fallback`: tried when no pick fits a bed's sun.
- `canopy`, `understory`: `trees` (`habit` and `species` each), `zones`,
  `role`; optional `layout` (`m2_per_tree`, `max`, `lattice_m`,
  `gap_m`; default one tree per 160 m², at most 6, an 8 m lattice, 7 m apart).
- `accents` (optional): `keys` from the palette, planted singly on cells
  with `min_hours` or more of sun and in the sunniest tenth of the open ground, `per_100_m2` of open ground.
- `hardscape`: `path` (`surface` plank, flagstone or gravel; `width_m`,
  `name`, `reason`), `bench` (`material` stone or cedar), `boulder`
  (`sizes_m`, `reason`), optional `rocks` (`per_100_m2` of open
  ground, `kinds` cycled from boulder, outcrop and rubble, `sizes_m` per
  kind, `path_clear_m` from the path's edge, `reason`); with `rocks` the
  path's boulders are limestone too.
- `habits`: style habits added to the shared categories, by category, each
  with `label`, `form`, `height_scale`, `spread_scale` and seasonal `looks`
  (the same keys as `plants/categories.yaml`). A style habit may not
  replace a shared one.
- `look`: sky, sun, haze and grade, and the ground and hardscape colours;
  optionally `walls`, `roofs`, `windows`, `asphalt`, `sidewalk`
  and `lawn` for the neighbourhood, and `limestone` (the rocks)
  and `bed_texture` (`grit`, `litter`, `litter_share`, `grit_scale`,
  `litter_scale`: decomposed granite with leaf litter for the beds), with scene.py's `NEIGHBOUR_LOOK` as the
  default. The neighbours' broadleaf trees take the style's first broadleaf
  `canopy` habit (else the shared deciduous canopy tree), conifers the
  shared `conifer` habit.

A planting's `species` label also picks its Sand3D model
(`plants/sand3d.yaml`); a label with no entry keeps the habit's form.

Blender's Python has no PyYAML, so the files keep to the subset
`s2s.plants.parse_yaml_subset` reads: block mappings and one-line flow
mappings and lists, no block sequences.
