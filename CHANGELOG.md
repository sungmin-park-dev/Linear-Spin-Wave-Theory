# Changelog

Decision numbers (D..) refer to the decision log in
`workbench/topics/toolkit-development/dev-decisions/` (Korean).

## 0.2.1 (unreleased)

Requires Python 3.10 and matplotlib 3.5 or newer.

### Results that change

- `dressed_structure_factor`: the weight of a degenerate LSWT level is shared
  between the branches into which the 1/S corrections split it. Before, one
  branch carried all of it (D76).
- `structure_factor_s0`: NaN with a warning where the 1/S shift is a
  cancellation the mesh cannot resolve, as `magnon_energies` and
  `spectral_function` already did (D69, D76).
- `solve_scswt(cubic="mean_field")`: the spurious-gap verdict follows from the
  symmetries broken by the converged state and no longer depends on the start
  state. Accidental zero modes are no longer flagged (D76).
- `SCSWTResult.magnon_energies`: 0 instead of NaN at an exact zero mode of the
  scheme, e.g. the Goldstone point of a collinear antiferromagnet (D76).
- `thermal_averages`: the helicity modulus is per area instead of per site, so
  that `2 T / pi` is the Kosterlitz-Thouless line on every lattice. Values
  grow by `2/sqrt(3)` on the triangular lattice with unit lattice constant and
  are unchanged on the unit square lattice (D76).
- `structure_factor`, `neutron_intensity`, `powder_average` at T = 0: NaN with a
  warning when a requested momentum shows that the state is unstable (D76).
- `magnetization_curve`: the thermal magnetization is NaN whenever the field
  opens a gap linearly at a zero mode, also for a small g factor (D76).
- `LSWTHarmonicFreeEnergy`: `soft_cutoff` no longer removes a hard mode at the
  projected zone centre (D76).
- `xxz`, `spiral_energy`, `band_structure`, 1/S corrections of degenerate
  bands, the two-magnon continuum at Bragg vectors, `chern_numbers` near
  unresolved gaps and skewed Brillouin zones: errors found in review (D74).
- Quantities built on a vacuum with `<n> > S`, and thermal quantities of a state
  that is unstable between mesh points, are NaN with a warning (D75).
- 1/S energies: NaN where the mesh cannot resolve the cancellation near a
  Goldstone mode (D69) or where a band inside the decay continuum has no
  broadening (D71).
- Results are read-only, JSON-safe and carry a header with settings and
  diagnostics (D66, D67); non-stationary states have no harmonic energy (D68).

### Added

- `solve_scswt`: self-consistent one-loop spin waves (D72), with
  `cubic="mean_field"` for states with three-boson vertices (D73).
- `multiplet_chern_numbers`: Chern numbers of groups of touching or degenerate
  bands (D76).
- `CandidateReport.mesh_error` of `compare_states`, and
  `diagnostics["boson_numbers_exceed_spin"]` of `solve_lswt` (D76). The LSWT
  energy of a state with `<n> > S` is still reported, but it is not controlled.

### Deprecated (removed in 0.3)

- `LSWTSettings(regularization="MAGSWT")`: use `"uniform-shift"`. The method
  MAGSWT is `augmentation="minimal"`.
- `spintoolkit.system.lattice`: give the lattice vectors to `SpinModel`.

## 0.2.0 (2026-10-16)

First tagged version: `SpinModel`, `SpinState`, `solve_lswt`, `solve_nlswt` and
the observables. The `SpinSystem` API of 0.1 is deprecated.
