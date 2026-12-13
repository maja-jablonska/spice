# Open problems

Collected 2026-12-08 after the Roche, occlusion and mesh-convergence work
(branches `roche-shapes` and `mesh-convergence-study`).

## Roche distortion

- [x] **Teff edits after `add_orbit` are lost on eccentric Roche stars.** Fixed
      2026-12-08: intrinsic `base_teff` field, Teff column derived from it at every
      shape change, edits (update_parameter, spots) act on the base, `override_teff`
      to bypass, `run_darkening` to change/fit beta.
- [x] **Pulsation-induced Teff changes** (2026-12-11, branch `pulsation-teff`): assumed
      law (`"adiabatic"`, `PulsationTeff(f_T, psi_T)`), fitted (same parameters, or a free
      dT/T series), user override (`evaluate_pulsations(teff_law=...)`).
- [ ] **Advance pulsations inside the orbit functions** (per-epoch geometry and Teff, then
      heating per epoch; heat-once must then be off for pulsating bodies).
- [ ] **Pulsation Teff patterns from the literature** (survey 2026-12-12; the adiabatic
      preset and the pulsational acceleration in log g are fixed):
      - literature-convention inputs: complex flux f of mode identification
        (Daszyńska-Daszkiewicz+ 2002, e^{-iωt}: f_T = |f|/4, psi_T = -arg f) and
        Watson / Balona-Stobie (R, psi_T); typical δ Sct |f| 5-30 at 90-180°, β Cep |f| ~8-15 near 180°;
      - helper turning a tabulated Teff(phase) curve (e.g. SPIPS, Cepheids / RR Lyr) into the free series;
      - white-dwarf convective filter (Wu 2001; Montgomery 2005): linear part is
        f_T / sqrt(1 + (ωτ)²), lag arctan(ωτ); nonlinear part needs per-element time integration;
      - Hough-function (traditional approximation) patterns for g modes in rotators
        (Townsend 2003), given as P_l^m coefficients, with λ replacing l(l+1) in the adiabatic preset;
      - tidal-axis modes (tidally tilted / single-sided pulsators, heartbeat stars), with the orbit item above.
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
- [x] **Cost scales as N1 x N2 per epoch.** Done 2026-12-09: only faces that can see
      the other body (about a quarter of the pairs); see below.
- [ ] Eager `run_heating` / `mutual_irradiation` calls pay ~0.2 s of op-by-op dispatch
      per call (dominant at 1280 faces); the orbit functions run compiled. A cached
      jitted core would remove it.
- [x] **Add irradiation to the convergence study.** Done 2026-12-10 (`convergence.py
      --cases irradiation`): reflection-signal error 8.0e-5 / 1.8e-5 / 3.6e-6 at
      320 / 1280 / 5120 faces (A + K Roche pair, 26 ppt hump); horizontal
      redistribution 5.8e-4 / 5.7e-5 / 6.9e-6 (32 bands too many at 320 faces).
- [ ] Self-irradiation (needed for contact binaries / concave surfaces).
- [x] **Bug: horizontal redistribution is rounding-dependent at band edges.** Fixed
      2026-12-09 (faces on an edge go to the upper band). Symmetric
      meshes put faces exactly on the equator (sin lat ~ +-1e-17), an edge for even
      `n_bands`; they flip between bands 15/16 from epoch to epoch and shift both band
      means (up to 266 K on the roche-hot-cool pair, 1280 faces). Fix: a small offset
      in the binning in `redistribute_absorbed` (found 2026-12-09).
- [x] **Irradiation speed-ups, verified safe and implemented 2026-12-09** (5120: 1.0 -> 0.4 s,
      20480: ~190 -> 5 s per epoch; circular Roche LCs heat once):
      (a) compact to faces that can see the companion (n.(c - p) > -R_max): 0 faces
      missed in 18 configurations, results equal to 6e-16, gradients equal; 4.8x faster
      build, 74% less memory, makes 20480 faces dense (~190 s -> ~3 s per epoch).
      (b) circular RocheModel pairs heat identically at every epoch (spread <= 1.4e-3 K
      on 500-2300 K heating; any i/omega/Omega/syncpar/spots/darkening/horvat/global
      redistribution): heat once per light curve. Must NOT be used for eccentric
      orbits, spheres or third-body occluders (spread 850-1500 K); horizontal
      redistribution only after the band-edge fix above.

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

- [x] Pushed `mesh-convergence-study` (contains `roche-shapes`), PR #166 opened 2026-12-10.
- [x] CHANGELOG entries (Unreleased): `RocheModel` + eccentric re-shaping, intrinsic Teff,
      occlusion and irradiation speed-ups, the measured neighbour count, the band-edge
      fix, `correct_area_excess`.
