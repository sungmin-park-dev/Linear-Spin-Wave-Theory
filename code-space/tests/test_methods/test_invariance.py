"""Results do not depend on the units or on the description of the same state (D20, D76).

Scaling every coupling and temperature by ``c`` scales energies by ``c`` and
leaves boson numbers, weights and Chern numbers unchanged; scaling the lattice
by ``a`` with ``k -> k / a`` changes nothing dimensionless; and two bases of
the same magnetic lattice describe the same state.
"""

import numpy as np
import pytest

import spintoolkit as stk
from spintoolkit.methods.nlswt import NLSWTSettings, SCSWTSettings, solve_nlswt, solve_scswt
from spintoolkit.models import polarized_state
from spintoolkit.models.honeycomb import honeycomb_ferromagnet
from spintoolkit.observables import chern_numbers, scan_zero_modes, structure_factor, thermal_quantities
from spintoolkit.system.geometry import CalculationGeometry

STAGGERED = [[1, 1], [1, -1]]


def easy_axis(c=1.0, a=1.0):
    """Square antiferromagnet with easy-axis exchange (gapped, collinear)."""
    J = c * np.diag([1.0, 1.0, 1.1])
    terms = tuple(stk.Term.bilinear(("A", (0, 0)), ("A", d), J) for d in [(1, 0), (0, 1)])
    return stk.SpinModel(a * np.eye(2), (stk.Site("A", (0.0, 0.0), 0.5),), terms, {"model_id": "xxz"})


def neel(model, cell=STAGGERED):
    return stk.SpinState.from_function(model, cell,
                                       lambda s, r: np.array([0, 0, 1.0]) * (-1) ** (r[0] + r[1]))


Q = np.array([[0.4, 0.9], [2.0, 0.3], [np.pi, np.pi]])


def summary(c=1.0, a=1.0, t=0.2):
    model = easy_axis(c, a)
    state = neel(model)
    result = stk.solve_lswt(model, state, settings=stk.LSWTSettings(mesh=(8, 8)))
    factor = structure_factor(result, Q / a, temperature=t * c)
    thermal = thermal_quantities(result, [t * c])
    interacting = solve_nlswt(model, state, settings=NLSWTSettings(mesh=(6, 6)))
    consistent = solve_scswt(model, state, settings=SCSWTSettings(mesh=(6, 6)))
    energies = {"E": result.ground_state_energy, "bands": np.sort(result.bands(), axis=None),
                "1/S": interacting.ground_state_energy, "scswt": consistent.ground_state_energy,
                "scswt bands": consistent.magnon_energies(Q[:2] / a)}
    numbers = {"n": result.boson_numbers, "trace": factor.trace().sum(axis=1), "bragg": factor.elastic,
               "n(t)": thermal.boson_numbers, "n scswt": consistent.boson_numbers}
    return energies, numbers


@pytest.mark.parametrize("c, a", [(1e-4, 1.0), (1e4, 1.0), (1.0, 1e-3), (1.0, 1e3)])
def test_energy_and_length_units(c, a):
    energies, numbers = summary()
    scaled_energies, scaled_numbers = summary(c, a)
    for key, value in energies.items():
        np.testing.assert_allclose(np.asarray(scaled_energies[key]) / c, value, rtol=1e-7, err_msg=key)
    for key, value in numbers.items():
        np.testing.assert_allclose(scaled_numbers[key], value, rtol=1e-7, atol=1e-10, err_msg=key)


@pytest.mark.parametrize("c", [1e-3, 1e3])
def test_chern_numbers_and_zero_modes_do_not_depend_on_the_energy_unit(c):
    def chern(scale):
        model = honeycomb_ferromagnet(J=scale, D=0.2 * scale)
        return chern_numbers(stk.solve_lswt(
            model, polarized_state(model), stk.ExternalConditions(field=(0, 0, 0.3 * scale)),
            settings=stk.LSWTSettings(mesh=(8, 8))))

    np.testing.assert_array_equal(chern(c), chern(1.0))

    def classes(scale):
        terms = tuple(stk.Term.bilinear(("A", (0, 0)), ("A", d), stk.heisenberg(scale))
                      for d in [(1, 0), (0, 1)])
        model = stk.SpinModel(np.eye(2), (stk.Site("A", (0.0, 0.0), 0.5),), terms, {"model_id": "h"})
        report = scan_zero_modes(stk.solve_lswt(model, neel(model),
                                                settings=stk.LSWTSettings(mesh=(6, 6))))
        return sorted(p.classification for p in report.candidates)

    assert classes(c) == classes(1.0)


@pytest.mark.parametrize("cell", [[[1, 1], [2, 0]], [[1, 1], [0, 2]], [[2, 0], [0, 2]]])
def test_basis_and_size_of_the_magnetic_cell(cell):
    """On one torus every description of the Neel state sums the same modes."""
    model = easy_axis()
    torus = CalculationGeometry.finite_torus([[8, 0], [0, 8]])
    reference = stk.solve_lswt(model, neel(model), geometry=torus)
    other = stk.solve_lswt(model, neel(model, cell), geometry=torus)
    assert other.ground_state_energy == pytest.approx(reference.ground_state_energy, abs=1e-12)
    assert np.mean(other.boson_numbers) == pytest.approx(np.mean(reference.boson_numbers), abs=1e-12)
    np.testing.assert_allclose(structure_factor(other, Q).trace().sum(axis=1),
                               structure_factor(reference, Q).trace().sum(axis=1), atol=1e-12)
