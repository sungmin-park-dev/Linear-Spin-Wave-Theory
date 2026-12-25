"""Regression tests of the December 2026 audit (D76).

Each test states the physical reason for its expected value; none of the
numbers is a snapshot of the implementation.
"""

import math
import warnings

import numpy as np
import pytest

import spintoolkit as stk
from spintoolkit.methods.classical import refine_classical
from spintoolkit.methods.dynamics import ClassicalTorus
from spintoolkit.methods.magnetization import magnetization_curve
from spintoolkit.methods.monte_carlo import MonteCarlo, thermal_averages
from spintoolkit.methods.nlswt import NLSWTSettings, SCSWTSettings, solve_nlswt, solve_scswt
from spintoolkit.methods.state_selection import LSWTHarmonicFreeEnergy
from spintoolkit.models import neel_state, polarized_state, square_heisenberg, state_120, triangular_heisenberg
from spintoolkit.models.honeycomb import honeycomb_ferromagnet
from spintoolkit.observables import (chern_numbers, dressed_structure_factor, multiplet_chern_numbers,
                                     neutron_intensity, powder_average, structure_factor,
                                     structure_factor_s0)
from spintoolkit.system.geometry import CalculationGeometry

STAGGERED = [[1, 1], [1, -1]]


def square(J=1.0, S=0.5, g=1.0):
    terms = [stk.Term.bilinear(("A", (0, 0)), ("A", d), stk.heisenberg(J)) for d in [(1, 0), (0, 1)]]
    terms.append(stk.Term.zeeman("A", g * np.eye(3)))
    return stk.SpinModel(np.eye(2), (stk.Site("A", (0.0, 0.0), S),), tuple(terms), {"model_id": "sq"})


def canted(model, c):
    s = math.sqrt(1 - c * c)
    return stk.SpinState.from_function(
        model, STAGGERED, lambda a, cell: np.array([s * (-1) ** (cell[0] + cell[1]), 0, c]))


# ---- order-S^0 spectra --------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["on_shell", "dyson"])
def test_split_degenerate_level_shares_its_weight_between_the_branches(mode):
    """Two decoupled layers, J S equal and S different.

    Their LSWT bands coincide, their 1/S corrections do not. The layers do not
    know of each other, so the spectrum must be the sum of the two layers: two
    peaks, each with the weight of its own layer.
    """
    sites = (stk.Site("A", (0.0, 0.0), 0.5), stk.Site("B", (0.5, 0.5), 1.0))
    bonds = {"A": 2.0, "B": 1.0}
    terms = tuple(stk.Term.bilinear((s, (0, 0)), (s, d), stk.heisenberg(J))
                  for s, J in bonds.items() for d in [(1, 0), (0, 1)])
    both = stk.SpinModel(np.eye(2), sites, terms, {"model_id": "two-layers"})
    q, w = np.array([[0.9, 0.4]]), np.linspace(-0.5, 6, 1301)

    def spectrum(model):
        state = stk.SpinState.from_function(
            model, STAGGERED, lambda s, c: np.array([0, 0, 1.0]) * (-1) ** (c[0] + c[1]))
        lswt = stk.solve_lswt(model, state, settings=stk.LSWTSettings(mesh=(6, 6)))
        nlswt = solve_nlswt(model, state, settings=NLSWTSettings(mesh=(6, 6)))
        return dressed_structure_factor(lswt, nlswt, q, w, eta=0.02, mode=mode, grid=(6, 6),
                                        levels=60, two_magnon_mesh=(6, 6))["one_magnon"][0]

    layers = [spectrum(stk.SpinModel(np.eye(2), (site,), tuple(
        stk.Term.bilinear((site.id, (0, 0)), (site.id, d), stk.heisenberg(bonds[site.id]))
        for d in [(1, 0), (0, 1)]), {"model_id": site.id})) for site in sites]
    # per-site normalization: the two-layer model has twice the sites
    np.testing.assert_allclose(spectrum(both), 0.5 * (layers[0] + layers[1]), atol=1e-8)


def test_order_s0_spectrum_is_undefined_where_the_shift_is_an_unresolved_cancellation():
    """D69 applies to structure_factor_s0 as to spectral_function: same poles, same NaN."""
    model = triangular_heisenberg(J=1.0, S=0.5)
    result = solve_nlswt(model, state_120(model), settings=NLSWTSettings(mesh=(6, 6)))
    b = result.solver.mesh.reciprocal
    near, far = np.array([0.005, 0.002]) @ b, np.array([0.31, 0.17]) @ b
    w = np.linspace(0.1, 3, 8)
    options = dict(eta=0.05, grid=(6, 6), levels=60)
    with pytest.warns(UserWarning, match="structure_factor_s0: the 1/S shift"):
        out = structure_factor_s0(result, [near, far], w, **options)
    with pytest.warns(UserWarning, match="spectral_function"):
        reference = result.spectral_function([near, far], w, **options)
    lost = np.isnan(reference["energy"])
    assert lost[0].any() and not lost[1].any()
    np.testing.assert_array_equal(np.isnan(out["energy"].real), lost)
    np.testing.assert_allclose(out["energy"].real, reference["energy"], rtol=1e-6)
    for key in ("total", "one_magnon", "continuum"):
        assert np.isnan(out[key][0]).all() and np.isfinite(out[key][1]).all()
    assert np.isfinite(out["lswt"]).all() and np.isfinite(out["lswt_weight"]).all()


# ---- self-consistent spin waves -----------------------------------------------------------------

def test_spurious_gap_verdict_does_not_depend_on_the_start_state():
    """The canted antiferromagnet breaks U(1) about the field: always a Goldstone mode."""
    model = square(S=1.0)
    conditions = stk.ExternalConditions(field=(0, 0, 4.0))
    settings = SCSWTSettings(mesh=(8, 8), cubic="mean_field")
    gaps = []
    for c in (0.5, 0.48, 0.45):                 # classically stationary only for c = 0.5
        with pytest.warns(UserWarning, match="continuous symmetries"):
            result = solve_scswt(model, canted(model, c), conditions, settings=settings)
        assert result.header.diagnostics["k0_zero_modes"] == 1
        gaps.append(result.header.diagnostics["spurious_gap"])
        with pytest.warns(UserWarning, match="spurious gap"):
            assert np.isnan(result.magnon_energies(np.zeros((1, 2)))).all()
    assert np.ptp(gaps) < 1e-7 and gaps[0] > 0.5


def test_goldstone_mode_of_the_scheme_itself_has_zero_energy():
    """Collinear antiferromagnet: H_SC is positive semidefinite at k = 0 (both modes at zero)."""
    model = square_heisenberg(J=1.0, S=0.5)
    result = solve_scswt(model, neel_state(model, (1, 0, 0)), settings=SCSWTSettings(mesh=(8, 8)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        energies = result.magnon_energies(np.array([[0.0, 0.0], [0.3, 0.1]]))
    np.testing.assert_array_equal(energies[0], 0.0)
    assert np.all(energies[1] > 0.1)


# ---- thermal quantities -------------------------------------------------------------------------

def test_soft_cutoff_leaves_the_hard_mode_of_the_projected_zone_centre_in():
    """The zone centre has lost its Goldstone pair by projection; a cutoff smaller than the
    mesh spacing then has nothing left to leave out."""
    model, conditions = square(S=0.5), stk.ExternalConditions(field=(0, 0, 1.0))
    state = refine_classical(model, canted(model, 0.25), conditions)
    values, left_out = [], []
    for cutoff in (0.0, 1e-3):
        provider = LSWTHarmonicFreeEnergy("Tetra", 4, 0.1, soft_cutoff=cutoff)
        values.append(provider(model, state, conditions, axis=(0, 0, 1)))
        left_out.append(provider.describe()["soft_modes_left_out"])
    assert np.isfinite(values[0]) and values[0] == values[1]
    assert left_out == [[0], [0]]


@pytest.mark.parametrize("g", [1.0, 1e-2, 1e-4])
def test_thermal_magnetization_divergence_does_not_depend_on_the_size_of_g(g):
    """Ferromagnet at h = 0: -dF/dh = g (S - <n>) with <n> log divergent in 2D for any g."""
    model = square(J=-1.0, g=g)
    with pytest.warns(UserWarning, match="opens or closes a gap"):
        curve = magnetization_curve(model, polarized_state(model), [0.0], k_density=8,
                                    temperatures=[0.3])
    assert np.isnan(curve.thermal).all()


# ---- unstable states ----------------------------------------------------------------------------

def test_unstable_direction_makes_the_neutron_intensity_undefined():
    """Antiferromagnet polarized below saturation: no vacuum, so no spectrum at any Q."""
    model = square(J=1.0, S=1.0)
    k = [(0.1, 0.0), (-0.1, 0.0)]               # positive only here: solve_lswt cannot see it
    result = stk.solve_lswt(model, polarized_state(model), stk.ExternalConditions(field=(0, 0, 1.0)),
                            settings=stk.LSWTSettings(k_points=k))
    with pytest.warns(UserWarning, match="unstable .not a Goldstone mode."):
        factor = structure_factor(result, [[0.1, 0.0], [np.pi, np.pi]])
    assert np.isnan(factor.weights).all()
    with pytest.warns(UserWarning, match="unstable"):
        assert np.isnan(powder_average(result, [1.5], [0.7], 0.12, num_directions=20)).all()


def test_powder_average_leaves_out_isolated_zero_modes_of_a_stable_state():
    model = square_heisenberg(J=1.0, S=0.5)
    result = stk.solve_lswt(model, neel_state(model), settings=stk.LSWTSettings(mesh=(8, 8)))
    with pytest.warns(UserWarning, match="zero mode"):
        bragg = neutron_intensity(result, [[np.pi, np.pi]])
    assert np.isnan(bragg.intensities).all()
    assert np.isfinite(powder_average(result, [2.0], [1.0], 0.2, num_directions=50)).all()


def test_boson_numbers_above_spin_are_flagged_and_the_energy_kept():
    """J1-J2 antiferromagnet next to the classical degeneracy at J2 = J1/2: <n> > S."""
    terms = [stk.Term.bilinear(("A", (0, 0)), ("A", d), stk.heisenberg(1.0)) for d in [(1, 0), (0, 1)]]
    terms += [stk.Term.bilinear(("A", (0, 0)), ("A", d), stk.heisenberg(0.4999))
              for d in [(1, 1), (1, -1)]]
    model = stk.SpinModel(np.eye(2), (stk.Site("A", (0.0, 0.0), 0.5),), tuple(terms),
                          {"model_id": "j1j2"})
    with pytest.warns(UserWarning, match="boson_numbers_exceed_spin"):
        result = stk.solve_lswt(model, neel_state(model), settings=stk.LSWTSettings(mesh=(24, 24)))
    assert result.header.diagnostics["boson_numbers_exceed_spin"] is True
    assert np.isfinite(result.ground_state_energy) and np.isnan(result.ordered_moments()).all()
    plain = square_heisenberg(J=1.0, S=0.5)
    fine = stk.solve_lswt(plain, neel_state(plain), settings=stk.LSWTSettings(mesh=(8, 8)))
    assert fine.header.diagnostics["boson_numbers_exceed_spin"] is False


# ---- topology -----------------------------------------------------------------------------------

def two_layers(model):
    """Two decoupled copies of ``model`` (every band doubly degenerate)."""
    sites = tuple(stk.Site(s.id + layer, s.position, s.spin) for layer in "12" for s in model.sites)
    terms = tuple(type(t)(t.kind, tuple((s + layer, c) for s, c in t.participants), t.coefficient)
                  for layer in "12" for t in model.terms)
    return stk.SpinModel(model.lattice, sites, terms, {"model_id": "two-copies"})


def test_multiplet_chern_number_of_two_copies_is_twice_the_single_one():
    conditions = stk.ExternalConditions(field=(0, 0, 0.3))
    settings = stk.LSWTSettings(mesh=(10, 10))
    single = honeycomb_ferromagnet(J=1.0, D=0.2)
    one = stk.solve_lswt(single, polarized_state(single), conditions, settings=settings)
    chern = chern_numbers(one)
    assert sorted(np.abs(chern)) == [1, 1]
    groups = multiplet_chern_numbers(one)
    assert [g for g, _ in groups] == [(0,), (1,)]
    np.testing.assert_allclose([c for _, c in groups], chern, atol=1e-9)
    double = two_layers(single)
    two = stk.solve_lswt(double, polarized_state(double), conditions, settings=settings)
    groups = multiplet_chern_numbers(two)
    assert [g for g, _ in groups] == [(0, 1), (2, 3)]
    np.testing.assert_allclose([c for _, c in groups], 2 * chern, atol=1e-9)


def test_dirac_touching_bands_form_one_trivial_multiplet():
    """D = 0: the bands touch at K, K' and time reversal makes the total Chern number zero."""
    model = honeycomb_ferromagnet(J=1.0, D=0.0)
    result = stk.solve_lswt(model, polarized_state(model), stk.ExternalConditions(field=(0, 0, 0.3)),
                            settings=stk.LSWTSettings(mesh=(8, 8)))
    (bands, chern), = multiplet_chern_numbers(result)
    assert bands == (0, 1) and chern == pytest.approx(0.0, abs=1e-9)


# ---- conventions and reports --------------------------------------------------------------------

def test_helicity_modulus_is_per_area():
    """T -> 0, triangular ferromagnet: energy per area (Upsilon / 2) delta^2.

    Three bonds per site with sum (u . d)^2 = 3/2 and the area sqrt(3)/2 per
    site give Upsilon = sqrt(3) |J| S^2, and doubling the lattice constant
    does not change it.
    """
    S, J = 0.5, -1.0
    for a in (1.0, 2.0):
        terms = tuple(stk.Term.bilinear(("A", (0, 0)), ("A", d), stk.heisenberg(J))
                      for d in [(1, 0), (0, 1), (-1, 1)])
        model = stk.SpinModel(a * np.array([[1, 0], [0.5, np.sqrt(3) / 2]]),
                              (stk.Site("A", (0.0, 0.0), S),), terms, {"model_id": "tri"})
        torus = ClassicalTorus(model, CalculationGeometry.finite_torus([[4, 0], [0, 4]]))
        spins = np.tile([S, 0.0, 0.0], (torus.num_sites, 1))
        averages, _ = thermal_averages(MonteCarlo(torus, 1e-7, seed=1), spins, 2, 4,
                                       twists={"z": ((0, 0, 1), (1, 0))}, bins=2)
        assert averages.helicity["z"][0] == pytest.approx(math.sqrt(3) * S ** 2, rel=1e-2)


def test_compare_states_reports_a_mesh_error_that_covers_the_cell_shape_difference():
    """The same Neel state in two cells: equal energies up to the momentum sums."""
    model = square_heisenberg(J=1.0, S=0.5)
    pattern = lambda s, c: np.array([1.0, 0, 0]) * (-1) ** (c[0] + c[1])  # noqa: E731
    states = {name: stk.SpinState.from_function(model, cell, pattern)
              for name, cell in {"compact": STAGGERED, "elongated": [[1, 1], [-4, 4]]}.items()}
    reports = {r.name: r for r in stk.compare_states(model, states, k_density=12, refine=False,
                                                     local_stability=False)}
    exact = -0.157947421                                    # 2 J S (<sqrt(1 - gamma^2)> - 1)
    for report in reports.values():
        assert abs(report.zero_point_energy - exact) <= report.mesh_error
        assert report.to_dict()["mesh_error"] == report.mesh_error
    difference = abs(np.subtract(*(r.harmonic_energy for r in reports.values())))
    assert difference <= sum(r.mesh_error for r in reports.values())


def test_old_names_warn_and_keep_working():
    with pytest.warns(DeprecationWarning, match="uniform-shift"):
        settings = stk.LSWTSettings(regularization="MAGSWT")
    assert settings.regularization == "uniform-shift"
    from spintoolkit.system.lattice import TriangularLattice
    with pytest.warns(DeprecationWarning, match="SpinModel"):
        TriangularLattice()
