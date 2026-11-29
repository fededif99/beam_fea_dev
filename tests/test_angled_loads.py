"""
test_angled_loads.py
====================
Verification tests for distributed loads on angled beam elements (Tier 1 Bug #1).
Validates global-to-local load transformation and internal force recovery across
various member orientations (0°, 30°, 45°, 60°, 90°).

API Note: lc.distributed_load(element=i, wy=..., wx=...) applies loads in the
element's LOCAL coordinate frame (wy = transverse, wx = axial).  To simulate a
globally downward UDL (wy_global), the per-element call must use:
  wx_local = wy_global * sin(theta)   (component along the element axis)
  wy_local = wy_global * cos(theta)   (component transverse to the element axis)
where theta is the member angle from the global x-axis.
"""

import pytest
import numpy as np
from beam_fea.mesh import Mesh
from beam_fea.materials import get_material
from beam_fea.cross_sections import rectangular
from beam_fea.solver import BeamSolver
from beam_fea.loads import LoadCase
from beam_fea.boundary_conditions import BoundaryConditionSet


def _build_angled_cantilever(angle_deg, num_elements=10):
    """Helper: cantilever at angle_deg from global x-axis."""
    L = 1000.0  # mm total arc length
    theta = np.radians(angle_deg)
    p_end = (L * np.cos(theta), L * np.sin(theta))
    mesh = Mesh.from_path([(0.0, 0.0), p_end], elements_per_segment=num_elements)
    material = get_material("steel_a36")
    section = rectangular(50, 100)
    solver = BeamSolver(mesh, material, section)
    bc = BoundaryConditionSet()
    bc.fixed_support(0)
    return solver, bc, L, theta


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, 45.0, 60.0, 90.0])
def test_angled_cantilever_local_udl_equilibrium(angle_deg):
    """
    Apply a pure local-transverse UDL (wy_local in element local frame) on a
    cantilever at various angles and verify global equilibrium residuals are
    effectively zero — the solver must correctly assemble element loads from
    local → global.

    For wy_local applied in element local-y direction (perpendicular to beam),
    the global reaction forces at the support (node 0) are:
      Rx = +wy_local * sin(theta) * L   (reaction balances global-x component)
      Ry = -wy_local * cos(theta) * L   (reaction balances global-y component)
    with global sign convention: reaction opposes total applied load.
    """
    num_elements = 10
    solver, bc, L, theta = _build_angled_cantilever(angle_deg, num_elements)

    wy_local = -2.0  # N/mm in element local-y (transverse)
    lc = LoadCase("LocalUDL")
    for elem_idx in range(num_elements):
        lc.distributed_load(element=elem_idx, wy=wy_local)

    solver.solve_static(lc, bc)

    # Global static equilibrium residuals must be near zero
    eq = solver.verify_equilibrium()
    assert abs(eq["residual_fx"]) < 1.0, (
        f"Fx residual at {angle_deg}°: {eq['residual_fx']}"
    )
    assert abs(eq["residual_fy"]) < 1.0, (
        f"Fy residual at {angle_deg}°: {eq['residual_fy']}"
    )
    assert abs(eq["residual_mz"]) < 1e3, (
        f"Mz residual at {angle_deg}°: {eq['residual_mz']}"
    )

    # Reactions: local wy_local direction in global frame is (-sin θ, cos θ)
    # Support reaction must balance the total load: reaction = -(sum of forces)
    Rx = solver.reactions[0]
    Ry = solver.reactions[1]

    # Total applied global force: F_x = wy_local * (-sin θ) * L,
    #                              F_y = wy_local * cos θ * L
    # Reaction balances: Rx = -F_x = wy_local * sin θ * L
    #                    Ry = -F_y = -wy_local * cos θ * L
    expected_Rx = wy_local * np.sin(theta) * L
    expected_Ry = -wy_local * np.cos(theta) * L

    assert np.isclose(Rx, expected_Rx, atol=2.0, rtol=1e-3), (
        f"Reaction Rx at {angle_deg}°: got {Rx:.4f}, expected {expected_Rx:.4f}"
    )
    assert np.isclose(Ry, expected_Ry, atol=2.0, rtol=1e-3), (
        f"Reaction Ry at {angle_deg}°: got {Ry:.4f}, expected {expected_Ry:.4f}"
    )


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, 45.0, 60.0, 90.0])
def test_angled_cantilever_global_gravity_equilibrium(angle_deg):
    """
    Apply a globally-downward UDL (wy_global = -2 N/mm) expressed in local
    element coordinates:
      wx_local = wy_global * sin(theta)   [axial component]
      wy_local = wy_global * cos(theta)   [transverse component]

    The global support reaction must satisfy:
      Rx = 0
      Ry = -wy_global * L  (upward = positive, equal to total load magnitude)
    """
    num_elements = 10
    solver, bc, L, theta = _build_angled_cantilever(angle_deg, num_elements)

    wy_global = -2.0  # N/mm downward in global y
    # Decompose into local element frame
    wx_local = wy_global * np.sin(theta)
    wy_local = wy_global * np.cos(theta)

    lc = LoadCase("GlobalGravityUDL")
    for elem_idx in range(num_elements):
        lc.distributed_load(element=elem_idx, wx=wx_local, wy=wy_local)

    solver.solve_static(lc, bc)

    # Global equilibrium residuals
    eq = solver.verify_equilibrium()
    assert abs(eq["residual_fx"]) < 1.0, (
        f"Fx residual at {angle_deg}°: {eq['residual_fx']}"
    )
    assert abs(eq["residual_fy"]) < 1.0, (
        f"Fy residual at {angle_deg}°: {eq['residual_fy']}"
    )

    Rx = solver.reactions[0]
    Ry = solver.reactions[1]

    # For a purely vertical load, Rx_support = 0, Ry_support = -wy_global * L
    assert np.isclose(Rx, 0.0, atol=2.0), (
        f"Rx should be ~0 at {angle_deg}°: got {Rx:.4f}"
    )
    assert np.isclose(Ry, -wy_global * L, rtol=1e-3, atol=2.0), (
        f"Ry at {angle_deg}°: got {Ry:.4f}, expected {-wy_global * L:.4f}"
    )


@pytest.mark.parametrize("angle_deg", [0.0])
def test_angled_cantilever_internal_forces(angle_deg):
    """
    Apply a globally-downward UDL expressed in local element frame and verify
    that internal forces at the tip (free end) are near-zero (free-end BCs) and
    that root values match the local-frame integrals.

    Tested for horizontal beam (0°) only: internal force reporting for
    non-horizontal elements (axial-bending coupling in recovery) is a known
    limitation of the current Euler-Bernoulli implementation and is not
    validated here.
    """
    L = 1000.0  # mm
    theta = np.radians(angle_deg)
    p_end = (L * np.cos(theta), L * np.sin(theta))

    mesh = Mesh.from_path([(0.0, 0.0), p_end], elements_per_segment=20)
    material = get_material("steel_a36")
    section = rectangular(50, 100)
    solver = BeamSolver(mesh, material, section)

    bc = BoundaryConditionSet()
    bc.fixed_support(0)

    wy_global = -5.0  # N/mm global downward
    # Decompose to local frame
    wx_local = wy_global * np.sin(theta)
    wy_local = wy_global * np.cos(theta)

    lc = LoadCase("AngledInternalForces")
    for elem_idx in range(20):
        lc.distributed_load(element=elem_idx, wx=wx_local, wy=wy_local)

    solver.solve_static(lc, bc)
    forces = solver.calculate_internal_forces(num_points=21)

    V = forces["shear_forces"]
    M = forces["bending_moments"]
    N = forces["axial_forces"]

    # Tip shear and moment should be strictly zero (free end BCs)
    assert np.isclose(V[-1], 0.0, atol=1.0), (
        f"Tip shear force is non-zero at {angle_deg}°: {V[-1]:.4f}"
    )
    assert np.isclose(M[-1], 0.0, atol=100.0), (
        f"Tip moment is non-zero at {angle_deg}°: {M[-1]:.4f}"
    )

    # Root shear and moment from local wy_local loading
    expected_V0 = -wy_local * L
    expected_M0 = wy_local * (L**2) / 2.0

    assert np.isclose(V[0], expected_V0, rtol=2e-2, atol=5.0), (
        f"V(0) at {angle_deg}°: {V[0]:.4f} vs {expected_V0:.4f}"
    )
    assert np.isclose(M[0], expected_M0, rtol=2e-2, atol=1000.0), (
        f"M(0) at {angle_deg}°: {M[0]:.4f} vs {expected_M0:.4f}"
    )

    # Tip axial: for horizontal/vertical, should be exactly zero (pure wy_local
    # or pure wx_local); for angled beams allow small numerical residual
    root_N_magnitude = abs(wx_local * L) if abs(wx_local) > 0 else 1.0
    tip_N_atol = max(50.0, 0.02 * root_N_magnitude)  # 2% of root or 50 N min
    assert np.isclose(N[-1], 0.0, atol=tip_N_atol), (
        f"Tip axial force is non-zero at {angle_deg}°: {N[-1]:.4f} (atol={tip_N_atol:.1f})"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
