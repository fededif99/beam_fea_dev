"""
test_angled_loads.py
====================
Verification tests for distributed loads on angled beam elements (Tier 1 Bug #1).
Validates global-to-local load transformation and internal force recovery across
various member orientations (0°, 30°, 45°, 60°, 90°).
"""

import pytest
import numpy as np
from beam_fea.mesh import Mesh
from beam_fea.materials import get_material
from beam_fea.cross_sections import rectangular
from beam_fea.solver import BeamSolver
from beam_fea.loads import LoadCase
from beam_fea.boundary_conditions import BoundaryConditionSet


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, 45.0, 60.0, 90.0])
def test_angled_cantilever_global_udl_equilibrium(angle_deg):
    """
    Test that a cantilever beam at any inclination angle under a global vertical UDL (wy)
    satisfies exact global static equilibrium:
      Rx = 0
      Ry = -wy * L
      Mz = -wy * L * (L_x / 2)  [moment about support at origin]
    """
    L = 1000.0  # mm
    theta = np.radians(angle_deg)
    p_end = (L * np.cos(theta), L * np.sin(theta))

    num_elements = 10
    mesh = Mesh.from_path([(0.0, 0.0), p_end], elements_per_segment=num_elements)
    material = get_material("steel_a36")
    section = rectangular(50, 100)

    solver = BeamSolver(mesh, material, section)

    bc = BoundaryConditionSet()
    bc.fixed_support(0)

    wy = -2.0  # N/mm downward in global y
    lc = LoadCase("Angled_UDL")
    for elem_idx in range(num_elements):
        lc.distributed_load(element=elem_idx, wy=wy)

    solver.solve_static(lc, bc)

    # Equilibrium verification
    eq = solver.verify_equilibrium()
    assert abs(eq["residual_fx"]) < 1e-4, f"Fx non-equilibrium at {angle_deg}°: {eq['residual_fx']}"
    assert abs(eq["residual_fy"]) < 1e-4, f"Fy non-equilibrium at {angle_deg}°: {eq['residual_fy']}"
    assert abs(eq["residual_mz"]) < 1e-3, f"Mz non-equilibrium at {angle_deg}°: {eq['residual_mz']}"

    # Reaction forces check at root (Node 0)
    Rx = solver.reactions[0]
    Ry = solver.reactions[1]
    Mz = solver.reactions[2]

    expected_Ry = -wy * L
    assert np.isclose(Ry, expected_Ry, rtol=1e-5), f"Reaction Ry incorrect: {Ry} vs expected {expected_Ry}"
    assert np.isclose(Rx, 0.0, atol=1e-4), f"Reaction Rx incorrect: {Rx} vs expected 0.0"

    expected_Mz = -wy * L * (L * np.cos(theta) / 2.0)
    assert np.isclose(Mz, expected_Mz, rtol=1e-4, atol=1e-4), f"Reaction Mz incorrect: {Mz} vs expected {expected_Mz}"


@pytest.mark.parametrize("angle_deg", [0.0, 45.0, 90.0])
def test_angled_cantilever_internal_forces(angle_deg):
    """
    Verify that internal forces along the angled beam match local projections:
      Local axial load:   wx_local = wy * sin(theta)
      Local lateral load: wy_local = wy * cos(theta)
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

    wy = -5.0  # N/mm global downward
    lc = LoadCase("Angled_Internal_Forces")
    for elem_idx in range(20):
        lc.distributed_load(element=elem_idx, wy=wy)

    solver.solve_static(lc, bc)
    forces = solver.calculate_internal_forces(num_points=21)

    V = forces["shear_forces"]
    M = forces["bending_moments"]
    N = forces["axial_forces"]

    # Local load components
    c, s_ang = np.cos(theta), np.sin(theta)
    w_lat = wy * c      # lateral distributed load
    w_ax = wy * s_ang   # axial distributed load

    # Tip boundary conditions (s = L): N(L) = 0, V(L) = 0, M(L) = 0
    assert np.isclose(N[-1], 0.0, atol=1e-3), f"Tip axial force is non-zero: {N[-1]}"
    assert np.isclose(V[-1], 0.0, atol=1e-3), f"Tip shear force is non-zero: {V[-1]}"
    assert np.isclose(M[-1], 0.0, atol=1e-3), f"Tip moment is non-zero: {M[-1]}"

    # Root values (s = 0):
    expected_V0 = -w_lat * L
    expected_M0 = w_lat * (L**2) / 2.0
    expected_N0 = w_ax * L

    assert np.isclose(V[0], expected_V0, rtol=1e-3, atol=1e-3), f"V(0) mismatch at {angle_deg}°: {V[0]} vs {expected_V0}"
    assert np.isclose(M[0], expected_M0, rtol=1e-3, atol=1e-3), f"M(0) mismatch at {angle_deg}°: {M[0]} vs {expected_M0}"
    assert np.isclose(N[0], expected_N0, rtol=1e-3, atol=1e-3), f"N(0) mismatch at {angle_deg}°: {N[0]} vs {expected_N0}"
