# spin-toolkit

> **Status:** alpha (0.2.1). Research code under validation. Installed from GitHub; not published on PyPI.

`spintoolkit` is a Python package for two-dimensional spin models. You write
the Hamiltonian once as a `SpinModel`, find classical ordered states, and
compute linear spin-wave theory (LSWT) and its observables from the same
definition. All quantities are dimensionless: energies are in the unit E0 of
your coupling constants, fields are `μ_B B / E0` and temperatures `k_B T / E0`.

**Scope.** spin-toolkit is a semiclassical toolkit: it finds classical ordered
states and computes the fluctuations about them, with linear spin-wave theory
at the center and its 1/S corrections, classical Monte Carlo and spin dynamics
around it. Quantum many-body methods (DMRG, quantum Monte Carlo, tensor
networks) are out of scope; mature packages already cover them. Exact
diagonalization of small clusters is kept only to check the spin-wave results.

The package grew out of work on the triangular-lattice antiferromagnet
Na₂BaCo(PO₄)₂ (NBCP). That model is the main validation case and is set up in
[`code-space/model/nbcp/`](code-space/model/nbcp/README.md).

## Features

| Area | What is available |
|---|---|
| Model | Sites, bilinear exchange (any 3×3 matrix), single-ion terms, Zeeman coupling with a g-tensor; symmetry detection on the layer group |
| Classical states | Energy, torques, global search on a magnetic supercell, Luttinger–Tisza, Monte Carlo, Landau–Lifshitz and Langevin dynamics |
| LSWT | `solve_lswt` for commensurate states (Colpa diagonalization, zero-point energy, stability check); rotating-frame LSWT for single-Q spirals |
| Interacting spin waves | `solve_nlswt`: ground-state energy to order S^0 (Hartree-Fock, cubic, tadpole) and on-shell 1/S magnon energies; decay rates without broadening (golden rule, triangle integration) and the magnon spectral function; the dynamical structure factor through order S^0 (`structure_factor_s0`: corrected one-magnon weights, two-magnon continuum and their interference); exact large-S perturbation theory on a finite torus; `pseudo_goldstone_gap`: next-order (two-loop) pseudo-Goldstone gap; `solve_scswt`: self-consistent one-loop spin waves for collinear states, with an optional mean-field treatment of cubic vertices |
| Observables | Band structures and density of states; magnetization curve M(h) with the 1/S correction and moment reduction, also at finite temperature; thermodynamics; dynamical structure factor; longitudinal two-magnon continuum (zero and finite temperature) and its threshold; unpolarized neutron intensity with form factor, resolution, powder and domain averages; Berry curvature, Chern numbers (of single bands and of groups of touching bands), magnon thermal Hall; skyrmion number |
| Stability and comparison | `local_stability` checks a state at continuous momenta and resolves zero modes (Goldstone stiffness, higher orders, single-Q spirals); `compare_states` ranks candidate states by classical and harmonic (E_cl + E_zp) energy with that check |
| Figures | Bands and density of states, neutron maps (path, constant energy, powder, energy-integrated with Bragg peaks, single spin components), magnetization curves, Berry curvature, thermal Hall, spin textures with skyrmion density, phase diagrams, thermodynamics, spin configurations |
| Exact diagonalization | Small clusters, for checking LSWT |

Spin-wave theory is an expansion about an ordered classical state. The package
reports physically undefined quantities as undefined (NaN or an error), for
example a Chern number at a band touching or the inelastic weight of a
Goldstone mode at a Bragg vector, instead of returning an arbitrary value.

## Installation

Python 3.10 or newer. The package is not on PyPI; install it from GitHub:

```bash
pip install "git+https://github.com/sungmin-park-dev/Linear-Spin-Wave-Theory.git"
```

This installs the current `main`. To fix the version, append a tag, e.g.
`@v0.2.0`; [`CHANGELOG.md`](CHANGELOG.md) lists what changed since.

or from a clone of this repository (needed for the examples and tests):

```bash
pip install .            # numpy, scipy, matplotlib
pip install ".[dev]"     # adds pytest and tqdm
```

## Quick start

The spin-1/2 Heisenberg antiferromagnet on the triangular lattice, in units
of J. The script is [`code-space/examples/quickstart.py`](code-space/examples/quickstart.py).

```python
import numpy as np

import spintoolkit as stk
from spintoolkit.models import polarized_state, state_120, triangular_heisenberg
from spintoolkit.observables.bands import band_structure, high_symmetry_points
from spintoolkit.observables.neutron import neutron_intensity
from spintoolkit.observables.thermal import thermal_quantities

# Model (J = 1, S = 1/2) and the 120-degree state on its three-site magnetic cell.
model = triangular_heisenberg(J=1.0, S=0.5)
state = state_120(model)

# Linear spin-wave theory on a 24 x 24 mesh of the magnetic zone.
result = stk.solve_lswt(model, state, settings=stk.LSWTSettings(mesh=(24, 24)))
print(result.ground_state_energy)            # -0.5388 J per spin (E_cl + E_zp)

# Magnon bands along Gamma-K-M-Gamma.
bands = band_structure(result, ("Γ", "K", "M", "Γ"))

# Neutron intensity at M (g = 2), broadened with FWHM 0.05 J.
M = high_symmetry_points(model.lattice)["M"]
spectrum = neutron_intensity(result, [[M[0], M[1], 0.0]], g=2.0)
line = spectrum.broaden(np.linspace(0.0, 3.0, 301), fwhm=0.05)   # peak at 1.0 J

# Thermodynamics of the ferromagnet (J = -1) in a field h = 0.5 along z.
ferro = triangular_heisenberg(J=-1.0, S=0.5)
gapped = stk.solve_lswt(ferro, polarized_state(ferro),
                        stk.ExternalConditions(field=(0.0, 0.0, 0.5)))
thermo = thermal_quantities(gapped, [0.1, 0.5])
```

The energy −0.5388 J agrees with the spin-wave result of Chubukov, Sachdev and
Senthil, J. Phys.: Condens. Matter 6, 8891 (1994).

To define your own model, build `stk.SpinModel` from `stk.Site` and
`stk.Term` objects (see `spintoolkit/models/heisenberg.py` for a short
example) and a `stk.SpinState` for the ordered configuration, or find one with
`spintoolkit.methods.classical.classical_search`.

## Tutorials

Six tutorials in [`docs/tutorials/`](docs/tutorials/README.md) go from a
first calculation to neutron spectra, the magnetization curve at 1/S order
(checked against exact diagonalization) and magnon topology. Every number in
them is printed by a script in `code-space/examples/tutorials/` and checked by the test
suite.

## Gallery

Every figure below comes from [`code-space/examples/gallery.py`](code-space/examples/gallery.py),
using one call per plot from `spintoolkit.visualization`. Quantities that are
physically undefined are drawn in grey, never as zero: for example, the
Goldstone weight at the Bragg vector K, or a phase-diagram point where no
candidate state is stable.

![Magnon bands and neutron intensity of the triangular antiferromagnet](data-space/gallery/02-bands-and-neutron-path.png)
![Constant-energy slice and powder average](data-space/gallery/03-neutron-slice-and-powder.png)
![Berry curvature and thermal Hall conductivity of the honeycomb ferromagnet with DM interaction](data-space/gallery/04-berry-curvature-and-thermal-hall.png)
![Bands beside the density of states, and the energy-integrated intensity with Bragg peaks](data-space/gallery/08-bands-dos-and-static-structure-factor.png)
![Magnetization curve of the square-lattice antiferromagnet at classical and harmonic order](data-space/gallery/10-magnetization-curve.png)
![Skyrmion, tetrahedral and 120-degree textures with their solid-angle density](data-space/gallery/05-spin-textures.png)

## Used in

The package grew out of the spin-wave calculations in S. Park, S.-M. Park,
Y.-T. Oh, H.-Y. Lee and E.-G. Moon, "Spin-orbit-induced instability and
finite-temperature stabilization of a triangular-lattice supersolid",
Phys. Rev. B (accepted, 2026), [arXiv:2601.20963](https://arxiv.org/abs/2601.20963).

## Citing

If spin-toolkit helps your work, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## Deprecated API

The first API, built on `SpinSystem` (`SpinSite`, `Coupling`), `LSWTSolver`,
`SpinOptimizer`, `EnergyFunction`, `LSWTHamiltonian`, `AbstractSolver`, the
kelvin `Thermodynamics`, `Topology.compute_thermal_Hall` and the classes of
`spintoolkit.system.lattice`, still works in 0.2 and emits a
`DeprecationWarning`. It will be removed in 0.3, together with the name
`regularization="MAGSWT"` (now `"uniform-shift"`). The
old package name `import lswt` follows the same schedule. New code should use
`SpinModel`, `SpinState` and `solve_lswt`.

## Validation

```bash
python -m pytest code-space/tests -q
```

The tests compare against closed-form results (ferromagnet and Néel magnons,
triangular-lattice zero-point energy, free-spin powder averages), exact
diagonalization of small clusters, and the earlier implementation in
`archive/legacy/`. The NBCP research calculations moved to their own repository,
`nbcp-spin-supersolid`, on 2026-10-09; the NBCP model in `code-space/model/nbcp/` stays
here as a regression fixture.

## Performance

LSWT diagonalizes one dense `2Ns x 2Ns` matrix per momentum, so the cost grows
like `Ns^3` per k point for `Ns` spins in the magnetic cell. `H(k)` is assembled
from the non-zero entries of each bond only, so memory grows with the number of
bonds; a 400-spin ferromagnetic supercell on a 2 x 2 mesh takes about 5 s and
270 MB on one core.

The matrices are small and many, and multithreaded BLAS does not speed them up.
When several processes share a machine, BLAS threads compete and a run can be
hundreds of times slower (measured: 16 Cholesky and eigh calls on 72 x 72
matrices, 0.02 s on one thread, 9 s with four contending threads). Use one
BLAS thread per process and parallelize over parameter points with processes:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python my_sweep.py
```

The tests run the same way: `OMP_NUM_THREADS=1 python -m pytest code-space/tests -q`.
Inside Python, `threadpoolctl` (not a dependency) does the same for a block of code:
`with threadpool_limits(1): result = solve_lswt(...)`.

## Known limitations

- Two-dimensional lattices only.
- Incommensurate order is supported only as a single-Q spiral (planar or
  conical) in the rotating frame. The Hamiltonian must be invariant under
  rotations about the spiral axis; otherwise the solver raises an error rather
  than returning an approximation. Multi-Q structures and topology of spiral
  magnons are not supported.
- Magnon interactions are included only perturbatively in 1/S (`solve_nlswt`:
  zero temperature, commensurate states). Where the corrections are comparable
  to the LSWT terms, as at S = 1/2 near a decay threshold, the expansion is not
  controlled; two-magnon bound states are beyond this order.
- Thermal Hall integrals in models whose Berry curvature concentrates near
  small avoided crossings (NBCP, for example) converge slowly on a uniform
  mesh; use `AdaptiveIntegration` and check convergence.

Check model conventions, signs and convergence independently before using
results in research.

## Documentation

- [Tutorials](docs/tutorials/README.md): six English tutorials, from a first calculation to topology and interacting spin waves
- [Theory notes](workbench/topics/): LSWT and 1/S theory as English research notes, with worked examples
- [Documentation index](docs/README.md)
- [Package layout](code-space/spintoolkit/README.md) (Korean)

Design notes and the decision log (D01–D76) are in Korean, in
`workbench/topics/toolkit-development/`. Earlier snapshots are kept in
`archive/` and are no longer edited.

## Related work on NBCP

- Woodland et al., [Phys. Rev. B 112, 104413 (2025)](https://arxiv.org/abs/2505.06398)
- Gao et al., [npj Quantum Materials 7, 89 (2022)](https://doi.org/10.1038/s41535-022-00500-3)

## License

MIT, see [LICENSE](LICENSE).

## Author

Sung-Min Park (sungmin.park.0226@gmail.com)
