"""
test_report_generation.py
=========================
Content and structure validation tests for BeamReportGenerator and BatchReportGenerator.
Validates markdown headers, table presence, equilibrium section, and image output generation.
"""

import pytest
from pathlib import Path
from beam_fea.mesh import Mesh
from beam_fea.materials import get_material
from beam_fea.cross_sections import rectangular
from beam_fea.solver import BeamSolver
from beam_fea.loads import LoadCase
from beam_fea.boundary_conditions import BoundaryConditionSet
from beam_fea.composites import Ply, Laminate
from beam_fea.report_generator import BeamReportGenerator, BatchReportGenerator


def test_static_report_content(tmp_path):
    """Validate static analysis report content, headers, and generated images."""
    mesh = Mesh.from_path([(0, 0), (1000, 0)], elements_per_segment=10)
    mat = get_material('steel_a36')
    sec = rectangular(50, 100)
    solver = BeamSolver(mesh, mat, sec)

    bc = BoundaryConditionSet()
    bc.fixed_support(0)
    lc = LoadCase("Test_Load")
    lc.point_load(10, fy=-1000.0)

    solver.solve_static(lc, bc)

    report_file = tmp_path / "static_report.md"
    solver.generate_report(str(report_file))

    assert report_file.exists()
    content = report_file.read_text(encoding='utf-8')

    # Verify key sections
    assert "# Beam FEA Analysis Report (Static)" in content
    assert "## 1. Executive Summary" in content
    assert "## 2. Model Setup & Inputs" in content
    assert "## 3. Static Analysis Results" in content
    assert "### Reaction Forces & Equilibrium Check" in content
    assert "### Deformed Shape" in content
    assert "### Internal Force Recovery" in content
    assert "### Stress Analysis & Integrity" in content

    # Verify images directory and generated plots
    images_dir = tmp_path / "static_report_images"
    assert images_dir.exists()
    assert (images_dir / "structure_diagram.png").exists()
    assert (images_dir / "reaction_diagram.png").exists()
    assert (images_dir / "deformed_shape.png").exists()
    assert (images_dir / "shear_diagram.png").exists()
    assert (images_dir / "moment_diagram.png").exists()
    assert (images_dir / "stress_distribution.png").exists()
    assert (images_dir / "cross_sections.png").exists()


def test_combined_static_and_modal_report(tmp_path):
    """Validate combined static & modal report content."""
    mesh = Mesh.from_path([(0, 0), (1000, 0)], elements_per_segment=10)
    mat = get_material('aluminum_7075')
    sec = rectangular(40, 80)
    solver = BeamSolver(mesh, mat, sec)

    bc = BoundaryConditionSet()
    bc.pinned_support(0)
    bc.roller_support(10)
    lc = LoadCase("Combined_Case")
    lc.distributed_load(element=0, wy=-2.0)

    solver.solve_static(lc, bc)
    solver.solve_modal(bc, num_modes=3)

    report_file = tmp_path / "combined_report.md"
    solver.generate_report(str(report_file))

    assert report_file.exists()
    content = report_file.read_text(encoding='utf-8')

    assert "# Beam FEA Analysis Report (Static & Modal)" in content
    assert "## 4. Modal Analysis Results" in content
    assert "| Mode | Frequency (Hz) |" in content
    assert "### Mode Shapes (First 3)" in content

    images_dir = tmp_path / "combined_report_images"
    assert (images_dir / "mode_1_shape.png").exists()
    assert (images_dir / "mode_2_shape.png").exists()


def test_composite_laminate_report(tmp_path):
    """Validate composite laminate section in report."""
    mesh = Mesh.from_path([(0, 0), (500, 0)], elements_per_segment=5)
    ply = Ply(name="Carbon_UD", E1=140000, E2=10000, nu12=0.3, G12=5000, thickness=1.0,
              Xt=1500, Xc=1200, Yt=50, Yc=150, S=70)
    lam = Laminate("Quasi_Iso", stack=[(ply, 0.0), (ply, 90.0), (ply, 90.0), (ply, 0.0)])
    sec = rectangular(20, 4)

    solver = BeamSolver(mesh, lam, sec)
    bc = BoundaryConditionSet()
    bc.fixed_support(0)
    lc = LoadCase("Composite_Tip")
    lc.point_load(5, fy=-100.0)

    solver.solve_static(lc, bc)

    report_file = tmp_path / "laminate_report.md"
    solver.generate_report(str(report_file), deformation_scale=1.0)

    assert report_file.exists()
    content = report_file.read_text(encoding='utf-8')

    assert "Composite Laminate Details" in content
    assert "Ply-by-Ply Maximum Stresses" in content
    assert "Laminate Properties (Composite Laminate)" in content or "Ex (Longitudinal)" in content


def test_batch_report_content(tmp_path):
    """Validate BatchReportGenerator creates envelope and summary tables."""
    mesh = Mesh.from_path([(0, 0), (1000, 0)], elements_per_segment=5)
    mat = get_material('steel_a36')
    sec = rectangular(50, 100)
    solver = BeamSolver(mesh, mat, sec)

    bc = BoundaryConditionSet()
    bc.fixed_support(0)

    lc1 = LoadCase("LC1")
    lc1.point_load(5, fy=-500.0)
    lc2 = LoadCase("LC2")
    lc2.point_load(5, fy=-1000.0)

    solver.solve_batch([lc1, lc2], bc)

    report_path = tmp_path / "batch_report.md"
    solver.generate_batch_report(str(report_path))

    assert report_path.exists()
    content = report_path.read_text(encoding='utf-8')

    assert "# Batch Analysis Summary Report" in content
    assert "ENVELOPE (ABS MAX)" in content
    assert "LC1" in content
    assert "LC2" in content
