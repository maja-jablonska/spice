# Open problems

Collected 2026-12-08 after the Roche, occlusion and mesh-convergence work
(branches `roche-shapes` and `mesh-convergence-study`).

## Roche distortion

- [x] **Teff edits after `add_orbit` are lost on eccentric Roche stars.** Fixed
      2026-12-08: intrinsic `base_teff` field, Teff column derived from it at every
      shape change, edits (update_parameter, spots) act on the base, `override_teff`
      to bypass, `run_darkening` to change/fit beta.
- [ ] **Pulsations on `RocheModel`** are allowed but never validated: spherical-harmonic
      modes are placed on the distorted surface.
- [ ] **Contact binaries** are refused. They need a common-envelope surface construction
      (rays from one centre do not cover it) and self-irradiation (below).
- [ ] Lower priority: misaligned spin, time-varying synchronicity, gravity darkening
      beyond plain von Zeipel (e.g. Espinosa Lara & Rieutord).

## Irradiation / reflection

- [x] **Native `RocheModel` + irradiation vs PHOEBE end to end.** Done 2026-12-08:
      `irradiation_comparison.py --part lc --systems roche-*` (circular, gravity-darkened,
      e = 0.25). Reflection signal 9-34 mmag agrees to 0.004-0.023 mmag rms at 5120
      faces, 0.015-0.085 at 1280 (outputs in `irradiation_out/roche_lc`).
- [ ] **Cost scales as N1 x N2 per epoch.** Restrict to mutually visible faces, as the
      occlusion search now does (`_candidate_neighbours` / `_pair_overlaps` in
      `mesh_view.py`).
- [ ] **Add irradiation to the convergence study** (`tutorial/paper_results/mesh_convergence`).
- [ ] Self-irradiation (needed for contact binaries / concave surfaces).

## Meshes

- [ ] **Adaptive / hierarchical meshes.** The convergence study shows where refinement
      pays: the L1 cusp of lobe-filling stars (3-4x worse than detached), sharp spot
      edges (worst case: 1.6e-3 at 1280 faces), and the limb under grazing eclipses (1.5x).
- [ ] **Should `correct_area_excess` become the default?** Off for now (keeps PHOEBE's
      volume convention and earlier results). If switched on, announce it in the
      CHANGELOG: absolute fluxes drop by 0.4% at 320 faces.
- [ ] `correct_area_excess` covers only the faceting excess; pulsations change the true
      area too.
- [ ] Users who `vmap` over times themselves get the old cost back (the occlusion `cond`
      becomes a select). Document, or offer a helper.

## Housekeeping

- [ ] Push `roche-shapes` and `mesh-convergence-study`, open PR(s).
- [ ] CHANGELOG entries: `RocheModel` + eccentric re-shaping, occlusion speed-ups, the
      measured neighbour count (high-resolution eclipses were 0.06-0.2% too shallow),
      `correct_area_excess`.
