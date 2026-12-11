import pytest
import numpy as np
from numpy.testing import assert_almost_equal

from pipe_lens.types import Solid, Fluid, Material
from pipe_lens.simulator.bulkwave_physics import (
    compute_tension_transmission_coefficient,
    compute_tension_reflection_coefficient,
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def steel():
    return Solid(cp=5900, cs=3200, density=7850)


@pytest.fixture(scope="module")
def aluminium():
    return Solid(cp=6320, cs=3130, density=2700)


@pytest.fixture(scope="module")
def water():
    return Fluid(cp=1480, density=1000)


@pytest.fixture(scope="module")
def oil():
    return Fluid(cp=1400, density=870)


@pytest.fixture(scope="module")
def normal_incidence():
    """Normal incidence angles (theta_p1, theta_p2)."""
    return 0.0, 0.0

# -----------------------------------------------------------------------------
# Analytic reference formulas
# -----------------------------------------------------------------------------

def acoustic_impedance_Tpp(mat1: Material, mat2: Material):
    z1 = mat1.acoustic_impedance
    z2 = mat2.acoustic_impedance
    return 2 * z2 / (z1 + z2)


def acoustic_impedance_Rpp(mat1: Material, mat2: Material):
    z1 = mat1.acoustic_impedance
    z2 = mat2.acoustic_impedance
    return (z2 - z1) / (z1 + z2)


# -----------------------------------------------------------------------------
# Transmission Tpp tests
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mat1, mat2",
    [
        ("steel", "aluminium"),
        ("aluminium", "steel"),
        ("steel", "water"),
        ("water", "steel"),
        ("water", "oil"),
        ("oil", "water"),
    ],
)
def test_Tpp_normal_incidence(mat1, mat2, request, normal_incidence):
    m1 = request.getfixturevalue(mat1)
    m2 = request.getfixturevalue(mat2)
    theta_p1, theta_p2 = normal_incidence

    T_numeric = compute_tension_transmission_coefficient(
        theta_p1, theta_p2, m1, m2
    )
    T_analytic = acoustic_impedance_Tpp(m1, m2)

    assert_almost_equal(T_numeric, T_analytic, decimal=6)


# -----------------------------------------------------------------------------
# Reflection Rpp tests
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mat1, mat2",
    [
        ("steel", "aluminium"),
        ("aluminium", "steel"),
        ("steel", "water"),
        ("water", "steel"),
        ("water", "oil"),
        ("oil", "water"),
    ],
)
def test_Rpp_normal_incidence(mat1, mat2, request, normal_incidence):
    m1 = request.getfixturevalue(mat1)
    m2 = request.getfixturevalue(mat2)
    theta_p1, theta_p2 = normal_incidence

    R_numeric = compute_tension_reflection_coefficient(
        theta_p1, theta_p2, m1, m2
    )
    R_analytic = acoustic_impedance_Rpp(m1, m2)

    assert_almost_equal(R_numeric, R_analytic, decimal=6)

# -----------------------------------------------------------------------------
# Geometric spreading test
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mat1, mat2",
    [
        ("steel", "aluminium"),
        ("aluminium", "steel"),
        ("steel", "water"),
        ("water", "steel"),
        ("water", "oil"),
        ("oil", "water"),
    ],
)
def test_multimedia_geom_spreading(mat1, mat2, request, incidence_angle):
    m1 = request.getfixturevalue(mat1)
    m2 = request.getfixturevalue(mat2)

    if m1.cp >= m2.cp:
        ang_lim = np.arcsin(m1.cp / m2.cp)
    else:
        ang_lim = np.pi/2

    angles = np.linspace(0, ang_lim)

    geometric_spreading = ge
    T_analytic = acoustic_impedance_Tpp(m1, m2)

    assert_almost_equal(T_numeric, T_analytic, decimal=6)
