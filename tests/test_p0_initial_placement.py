"""Unit tests for PRD P0.2/P0.3 open-path placement QC, gating, and local 3D orientation."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "scripts" / "gap_benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from mdna import make
from mdna.generators import StructureGenerator
from mdna.structure_qc import measure_open_chain_geometry
from p0_placement_qc import (
    FastDuplexEvaluator,
    check_p03_gates,
    severity_rank,
)
from probe_resampled_initial_placement import (
    describe,
    fixed_heavy_indexes,
    refine_local_orientation,
)


def _sample_stats(**overrides):
    base = dict(
        fixed_contacts=129,
        fixed_contacts_below_1A=18,
        min_fixed_atom_dist_A=0.4925,
        short_heavy_contacts=272,
        max_o3p_A=10.1672,
        links_above_5A=5,
        missing_links=0,
        unmeasured_links=0,
        unmeasured_angles=0,
        angle_outliers={"c3_o3_p_deg": 30, "o3_p_o5_deg": 67, "p_o5_c5_deg": 0},
        angle_outliers_total=97,
        invariants=dict(frames_valid=True, base_pairing_ok=True, sugar_chirality_ok=True),
    )
    base.update(overrides)
    base["angle_outliers_total"] = sum(base["angle_outliers"].values())
    return base


def test_p03_rejects_clash_depth_regression_even_when_contact_counts_drop():
    base = _sample_stats()
    counterexample = _sample_stats(
        fixed_contacts=108,
        fixed_contacts_below_1A=12,
        short_heavy_contacts=239,
        min_fixed_atom_dist_A=0.1248,
        max_o3p_A=9.9907,
        angle_outliers={"c3_o3_p_deg": 31, "o3_p_o5_deg": 68, "p_o5_c5_deg": 0},
    )
    gate = check_p03_gates(counterexample, base, torsion_cap_deg=None)
    assert not gate["passed"]
    assert "min_fixed_atom_dist_worse" in gate["failures"]
    assert "angle_c3_o3_p_deg_worse" in gate["failures"]
    assert "angle_o3_p_o5_deg_worse" in gate["failures"]


def test_p03_requires_joint_collision_and_break_improvement_and_checks_invariants():
    base = _sample_stats()
    only_clash_improved = _sample_stats(min_fixed_atom_dist_A=0.60, fixed_contacts=120)
    gate_one = check_p03_gates(only_clash_improved, base, torsion_cap_deg=None)
    assert not gate_one["passed"]
    assert gate_one["failures"] == ["no_break_improvement"]

    chiral_broken = _sample_stats(
        min_fixed_atom_dist_A=0.60,
        max_o3p_A=9.50,
        invariants=dict(frames_valid=True, base_pairing_ok=False, sugar_chirality_ok=False),
    )
    gate_inv = check_p03_gates(chiral_broken, base, torsion_cap_deg=None)
    assert not gate_inv["passed"]
    assert "base_pairing_violation" in gate_inv["failures"]
    assert "sugar_chirality_inversion" in gate_inv["failures"]


def test_severity_rank_prefers_worst_clash_depth_and_longest_break_over_raw_counts():
    better_depth = _sample_stats(fixed_contacts_below_1A=12, links_above_5A=5, min_fixed_atom_dist_A=0.55, fixed_contacts=125)
    worse_depth = _sample_stats(fixed_contacts_below_1A=12, links_above_5A=5, min_fixed_atom_dist_A=0.15, fixed_contacts=100)
    assert severity_rank(better_depth) < severity_rank(worse_depth)


def test_fast_evaluator_matches_structure_generator_and_handles_straight_duplex():
    seq = "ACGT" * 3
    straight = np.column_stack([np.linspace(0.0, 3.74, 6), np.zeros((6, 2))])
    model = make(sequence=seq, control_points=straight, preserve_path_endpoints=True)
    frames = model.get_frames()[:, 0].copy()

    # Bend an interior frame to create both contacts and long links.
    bent = frames.copy()
    bent[5, 1:] = Rotation.from_euler("y", 55.0, degrees=True).apply(bent[5, 1:])

    evaluator = FastDuplexEvaluator.for_sequence(seq)
    for test_frames in (frames, bent):
        fast = evaluator.evaluate(test_frames)
        traj = StructureGenerator(sequence=seq, frames=test_frames).get_traj(remove_terminal_phosphates=True)
        heavy = traj.atom_slice([a.index for a in traj.topology.atoms if a.element.atomic_number > 1])
        qc = measure_open_chain_geometry(heavy, include_contact_pairs=True)
        ref = describe(test_frames, heavy, qc, fixed_heavy_indexes(heavy.topology))

        assert fast["fixed_contacts"] == ref["fixed_contacts"]
        assert fast["fixed_contacts_below_1A"] == ref["fixed_contacts_below_1A"]
        assert fast["short_heavy_contacts"] == ref["short_heavy_contacts"]
        assert fast["angle_outliers"] == ref["angle_outliers"]
        assert fast["min_fixed_atom_dist_A"] is not None
        assert abs(fast["max_o3p_A"] - ref["longest_links"][0]["o3p_A"]) < 1e-10
        assert fast["invariants"]["frames_valid"]
        assert fast["invariants"]["base_pairing_ok"]
        assert fast["invariants"]["sugar_chirality_ok"]

    straight_stats = evaluator.evaluate(frames)
    assert straight_stats["fixed_contacts"] == 0
    assert straight_stats["min_fixed_atom_dist_A"] > 2.0
    assert "residue_seq" in straight_stats["closest_fixed_pairs"][0]["atom_i"]
    assert straight_stats["longest_links"][0]["atom_pair"] == ["O3'", "P"]

    res = refine_local_orientation(evaluator, frames, straight_stats, seed="straight_test", max_local_rotation_deg=30.0)
    assert np.array_equal(res["_final_frames"][:, 0], frames[:, 0])
    assert res["max_frame_rotation_deg"] <= 30.0 + 1e-8
    gate = check_p03_gates(
        evaluator.evaluate(res["_final_frames"]),
        straight_stats,
        torsion_cap_deg=60.0,
        require_joint_improvement=False,
        require_any_improvement=False,
    )
    assert gate["passed"]
