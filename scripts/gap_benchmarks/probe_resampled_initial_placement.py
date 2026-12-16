"""Evaluate open-path initial DNA placement under PRD P0.2/P0.3 gates and local 3D orientation."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_open_path_bends import ROOT, SEQUENCE, controls, screen_atomic_geometry
from p0_placement_qc import (
    FastDuplexEvaluator,
    check_p03_gates,
    fixed_heavy_indexes_from_topology,
    public_metrics,
    severity_rank,
)
from probe_open_path_resampling import duplex_atom_frames, frames_on_grid
from probe_resampled_orientation import angle_outliers, rotate_frames


def fixed_heavy_indexes(topology: Any) -> set[int]:
    """Keep compatibility with callers passing either OpenMM or MDTraj topologies."""
    if callable(getattr(topology, "chains", None)):
        from probe_amber_anchor_restraints import _glycosidic_base_group

        fixed: set[int] = set()
        for chain in topology.chains():
            residues = list(chain.residues())
            for residue in residues:
                _, base_heavy = _glycosidic_base_group(topology, residue)
                fixed.update(base_heavy)
                fixed.update(
                    atom.index
                    for atom in residue.atoms()
                    if atom.name == "C1'" or residue in (residues[0], residues[-1])
                )
        return fixed
    return fixed_heavy_indexes_from_topology(topology)


def describe(frames: np.ndarray, trajectory: Any, qc: dict[str, Any], fixed: set[int]) -> dict[str, Any]:
    """Legacy summary helper retained for cross-checking against StructureGenerator."""
    atoms = list(trajectory.topology.atoms)
    by_atom = duplex_atom_frames(trajectory.topology)
    by_residue = {atom.residue.index: by_atom[atom.index] for atom in atoms}
    centers = frames[:, 0]

    def placement(i: int, j: int) -> dict[str, Any]:
        return dict(
            frames=[i, j],
            frame_span=abs(i - j),
            center_distance_A=float(np.linalg.norm(centers[i] - centers[j]) * 10.0),
            tangent_change_deg=float(np.degrees(np.arccos(np.clip(frames[i, 3] @ frames[j, 3], -1.0, 1.0)))),
        )

    def label(index: int) -> list[Any]:
        atom = atoms[index]
        return [atom.residue.index, atom.residue.name, atom.name]

    pairs = [(i, j, d) for i, j, d in qc["short_heavy_contact_pairs"] if i in fixed and j in fixed]
    close_pairs = sorted(pairs, key=lambda pair: pair[2])[:5]
    longest = sorted((row for row in qc["links"] if row["o3p_A"] is not None), key=lambda row: -row["o3p_A"])[:5]
    return dict(
        fixed_contacts=len(pairs),
        fixed_contacts_below_1A=sum(d < 1.0 for _, _, d in pairs),
        short_heavy_contacts=qc["short_heavy_contacts"],
        closest_fixed_pairs=[
            dict(atom_i=label(i), atom_j=label(j), distance_A=d, **placement(by_atom[i], by_atom[j]))
            for i, j, d in close_pairs
        ],
        longest_links=[
            dict(**row, **placement(by_residue[row["left_residue_index"]], by_residue[row["right_residue_index"]]))
            for row in longest
        ],
        links_above_5A=sum(row["o3p_A"] is not None and row["o3p_A"] > 5.0 for row in qc["links"]),
        angle_outliers=angle_outliers(qc["links"]),
        triage=screen_atomic_geometry(qc),
    )


def _legacy_refine_phase(initial: np.ndarray, baseline_legacy: dict[str, Any], measure_legacy, *, seed: int) -> dict[str, Any]:
    """Reproduce the original count-only local axial phase search for counterexample comparison."""
    centers = initial[:, 0]
    offsets = np.zeros(len(initial), dtype=int)
    current, geometry = initial, baseline_legacy
    iterations = []
    keys = ("fixed_contacts_below_1A", "links_above_5A", "fixed_contacts", "short_heavy_contacts")

    def score(stats: dict[str, Any]) -> tuple[Any, ...]:
        return (*[stats[name] for name in keys], stats["longest_links"][0]["o3p_A"])

    termination = "round_limit"
    for round_index in range(1, 7):
        link_frames = [
            frame for link in geometry["longest_links"] if link["o3p_A"] > 5.0 for frame in link["frames"]
        ]
        contact_frames = [frame for pair in geometry["closest_fixed_pairs"] for frame in pair["frames"]]
        targets = list(
            dict.fromkeys(
                frame
                for pair in zip_longest(link_frames, contact_frames)
                for frame in pair
                if frame is not None and 0 < frame < len(initial) - 1
            )
        )[:10]
        original_score = best_score = score(geometry)
        best = None
        row: dict[str, Any] = dict(targeted_frames=targets, evaluated=0, preserves_screens=0)
        iterations.append(row)
        for frame in targets:
            for change in (-15, -10, -5, 5, 10, 15):
                requested = offsets[frame] + change
                if abs(requested) > 30 or np.any(abs(offsets[[frame - 1, frame + 1]] - requested) > 15):
                    continue
                trial = rotate_frames(current, [frame], 2, [change])
                stats = measure_legacy(trial)
                row["evaluated"] += 1
                if any(stats[name] > geometry[name] for name in keys):
                    continue
                row["preserves_screens"] += 1
                rank = score(stats)
                if rank[-1] <= original_score[-1] + 1e-8 and rank < best_score:
                    best_score = rank
                    best = frame, change, trial, stats
        if best is None:
            termination = "no_improving_move"
            print(f"{seed} phase round {round_index}: evaluated {row['evaluated']}; stopped", file=sys.stderr)
            break
        frame, change, current, geometry = best
        offsets[frame] += change
        row.update(accepted=dict(frame=frame, change_deg=change), score=best_score)
        print(
            f"{seed} phase round {round_index}: evaluated {row['evaluated']}; accepted frame {frame}",
            file=sys.stderr,
        )

    if not np.array_equal(current[:, 0], centers):
        raise RuntimeError("Joint phase search moved frame centers")
    return dict(
        mode="legacy_joint_local_phase",
        termination=termination,
        rounds=iterations,
        cumulative_phase_deg=offsets.tolist(),
        final=geometry,
    )


def _select_target_frames(stats: dict[str, Any], n_frames: int, *, include_neighbors: bool) -> list[int]:
    link_frames = [
        frame
        for link in stats["longest_links"]
        if link["o3p_A"] is not None and link["o3p_A"] > 5.0
        for frame in link["frames"]
    ]
    contact_frames = (
        [frame for pair in stats["closest_fixed_pairs"] for frame in pair["frames"]]
        if stats["fixed_contacts"] > 0
        else []
    )
    ordered = list(
        dict.fromkeys(
            frame
            for pair in zip_longest(link_frames, contact_frames)
            for frame in pair
            if frame is not None and 0 < frame < n_frames - 1
        )
    )
    if not include_neighbors:
        return ordered[:10]
    expanded: list[int] = []
    for frame in ordered[:10]:
        for neighbor in (frame, frame - 1, frame + 1):
            if 0 < neighbor < n_frames - 1 and neighbor not in expanded:
                expanded.append(neighbor)
    return expanded[:14]


def refine_phase_p03(
    evaluator: FastDuplexEvaluator,
    initial: np.ndarray,
    baseline: dict[str, Any],
    *,
    seed: int | str,
    torsion_cap_deg: float = 60.0,
    max_rounds: int = 6,
) -> dict[str, Any]:
    """Run local axial phase search gated strictly by PRD P0.3."""
    centers = initial[:, 0]
    offsets = np.zeros(len(initial), dtype=int)
    current, stats = initial, baseline
    iterations = []
    rejection_counts: Counter[str] = Counter()
    termination = "round_limit"

    for round_index in range(1, max_rounds + 1):
        targets = _select_target_frames(stats, len(initial), include_neighbors=False)
        if not targets:
            targets = list(range(1, len(initial) - 1))
        best_rank = severity_rank(stats)
        best = None
        row: dict[str, Any] = dict(
            targeted_frames=targets,
            evaluated=0,
            passed_non_worsening=0,
            round_rejections={},
        )
        round_rej: Counter[str] = Counter()
        iterations.append(row)

        for frame in targets:
            for change in (-15, -10, -5, 5, 10, 15):
                requested = offsets[frame] + change
                if abs(requested) > 30 or np.any(abs(offsets[[frame - 1, frame + 1]] - requested) > 15):
                    continue
                trial = rotate_frames(current, [frame], 2, [change])
                trial_stats = evaluator.evaluate(trial)
                row["evaluated"] += 1
                gate = check_p03_gates(
                    trial_stats,
                    stats,
                    base_reference=baseline,
                    torsion_cap_deg=torsion_cap_deg,
                    require_joint_improvement=False,
                )
                if not gate["passed"]:
                    for reason in gate["failures"]:
                        round_rej[reason] += 1
                        rejection_counts[reason] += 1
                    continue
                row["passed_non_worsening"] += 1
                rank = severity_rank(trial_stats)
                if rank < best_rank:
                    best_rank = rank
                    best = (frame, change, trial, trial_stats)

        row["round_rejections"] = dict(round_rej)
        if best is None:
            termination = "no_improving_move"
            print(f"{seed} P0.3 phase round {round_index}: evaluated {row['evaluated']}; stopped", file=sys.stderr)
            break
        frame, change, current, stats = best
        offsets[frame] += change
        row.update(accepted=dict(frame=frame, change_deg=change), score=list(best_rank))
        print(
            f"{seed} P0.3 phase round {round_index}: evaluated {row['evaluated']}; accepted frame {frame} ({change:+d} deg)",
            file=sys.stderr,
        )

    if not np.array_equal(current[:, 0], centers):
        raise RuntimeError("P0.3 phase search moved frame centers")

    final_gate = check_p03_gates(
        stats,
        baseline,
        torsion_cap_deg=torsion_cap_deg,
        require_joint_improvement=True,
    )
    return dict(
        mode="p03_joint_local_phase",
        acceptance="p03",
        torsion_cap_deg=torsion_cap_deg,
        termination=termination,
        rounds=iterations,
        rejection_distribution=dict(rejection_counts),
        cumulative_phase_deg=offsets.tolist(),
        final_gate=final_gate,
        joint_feasible=bool(final_gate["passed"]),
        final=public_metrics(stats, torsion_ref=baseline),
        _final_frames=current,
    )


def _bisector_tilt_proposal(frames: np.ndarray, frame_idx: int, centers: np.ndarray, fraction: float) -> np.ndarray | None:
    d_in = centers[frame_idx] - centers[frame_idx - 1]
    d_out = centers[frame_idx + 1] - centers[frame_idx]
    n_in, n_out = float(np.linalg.norm(d_in)), float(np.linalg.norm(d_out))
    if n_in <= 1e-12 or n_out <= 1e-12:
        return None
    bisector = d_in / n_in + d_out / n_out
    nb = float(np.linalg.norm(bisector))
    if nb <= 1e-12:
        return None
    bisector /= nb
    cur_t = frames[frame_idx, 3]
    axis = np.cross(cur_t, bisector)
    sin_a = float(np.linalg.norm(axis))
    if sin_a <= 1e-12:
        return None
    angle = np.arctan2(sin_a, float(np.clip(cur_t @ bisector, -1.0, 1.0))) * fraction
    trial = frames.copy()
    trial[frame_idx, 1:] = Rotation.from_rotvec((axis / sin_a) * angle).apply(trial[frame_idx, 1:])
    return trial


def refine_local_orientation(
    evaluator: FastDuplexEvaluator,
    initial: np.ndarray,
    baseline: dict[str, Any],
    *,
    seed: int | str,
    max_local_rotation_deg: float = 30.0,
    torsion_cap_deg: float = 60.0,
    max_rounds: int = 15,
) -> dict[str, Any]:
    """Controlled local 3D orientation prototype (tilt/roll/twist) under strict PRD P0.3 gates."""
    centers = initial[:, 0]
    current, stats = initial, baseline
    iterations = []
    rejection_counts: Counter[str] = Counter()
    termination = "round_limit"

    def within_rotation_budget(trial: np.ndarray, indices: tuple[int, ...]) -> tuple[bool, float]:
        max_rot = 0.0
        for idx in indices:
            delta = trial[idx, 1:] @ initial[idx, 1:].T
            rot_deg = float(np.degrees(Rotation.from_matrix(delta).magnitude()))
            max_rot = max(max_rot, rot_deg)
            if rot_deg > max_local_rotation_deg + 1e-8:
                return False, max_rot
        return True, max_rot

    for round_index in range(1, max_rounds + 1):
        targets = _select_target_frames(stats, len(initial), include_neighbors=True)
        if not targets:
            termination = "no_targets_remaining"
            break
        best_rank = severity_rank(stats)
        best = None
        row: dict[str, Any] = dict(
            targeted_frames=targets,
            evaluated=0,
            passed_non_worsening=0,
            round_rejections={},
        )
        round_rej: Counter[str] = Counter()
        iterations.append(row)

        def consider(trial: np.ndarray, move_desc: dict[str, Any], moved_indices: tuple[int, ...]) -> None:
            nonlocal best_rank, best
            ok_rot, rot_deg = within_rotation_budget(trial, moved_indices)
            if not ok_rot:
                round_rej["local_rotation_cap_exceeded"] += 1
                rejection_counts["local_rotation_cap_exceeded"] += 1
                return
            trial_stats = evaluator.evaluate(trial)
            row["evaluated"] += 1
            gate = check_p03_gates(
                trial_stats,
                stats,
                base_reference=baseline,
                torsion_cap_deg=torsion_cap_deg,
                require_joint_improvement=False,
            )
            if not gate["passed"]:
                for reason in gate["failures"]:
                    round_rej[reason] += 1
                    rejection_counts[reason] += 1
                return
            row["passed_non_worsening"] += 1
            rank = severity_rank(trial_stats)
            if rank < best_rank:
                best_rank = rank
                best = (dict(move_desc, cumulative_frame_rotation_deg=rot_deg), trial, trial_stats)

        for frame in targets:
            for frac in (0.125, 0.25, 0.5, 1.0):
                trial = _bisector_tilt_proposal(current, frame, centers, frac)
                if trial is not None:
                    consider(trial, dict(kind="bisector_tilt", frame=frame, fraction=frac), (frame,))
            for axis in (0, 1, 2):
                for angle in (-15, -10, -5, 5, 10, 15):
                    trial = rotate_frames(current, [frame], axis, [angle])
                    consider(trial, dict(kind="single_axis", frame=frame, axis=axis, angle_deg=angle), (frame,))

        pair_targets = []
        if stats["longest_links"] and stats["longest_links"][0]["o3p_A"] is not None and stats["longest_links"][0]["o3p_A"] > 5.0:
            pair_targets.append(tuple(stats["longest_links"][0]["frames"]))
        if stats["fixed_contacts"] > 0:
            for pair in stats["closest_fixed_pairs"][:2]:
                pair_targets.append(tuple(pair["frames"]))
        for f1, f2 in dict.fromkeys(pair_targets):
            if f1 == f2 or not (0 < f1 < len(initial) - 1 and 0 < f2 < len(initial) - 1):
                continue
            for axis in (0, 1, 2):
                for a1, a2 in ((5, 5), (-5, -5), (10, 10), (-10, -10), (5, -5), (-5, 5)):
                    trial = rotate_frames(current, [f1, f2], axis, [a1, a2])
                    consider(
                        trial,
                        dict(kind="pair_axis", frames=[f1, f2], axis=axis, angles_deg=[a1, a2]),
                        (f1, f2),
                    )

        row["round_rejections"] = dict(round_rej)
        if best is None:
            termination = "no_improving_move"
            print(f"{seed} local-orient round {round_index}: evaluated {row['evaluated']}; stopped", file=sys.stderr)
            break
        move_desc, current, stats = best
        row.update(accepted=move_desc, score=list(best_rank))
        print(
            f"{seed} local-orient round {round_index}: evaluated {row['evaluated']}; accepted {move_desc}",
            file=sys.stderr,
        )

    if not np.array_equal(current[:, 0], centers):
        raise RuntimeError("Local orientation search moved frame centers")

    delta = current[:, 1:] @ np.swapaxes(initial[:, 1:], 1, 2)
    frame_rotations = np.degrees(Rotation.from_matrix(delta).magnitude())
    final_gate = check_p03_gates(
        stats,
        baseline,
        torsion_cap_deg=torsion_cap_deg,
        require_joint_improvement=True,
    )
    return dict(
        mode="controlled_local_orientation_3d",
        max_local_rotation_deg=max_local_rotation_deg,
        torsion_cap_deg=torsion_cap_deg,
        termination=termination,
        rounds=iterations,
        rejection_distribution=dict(rejection_counts),
        max_frame_rotation_deg=float(np.max(frame_rotations)),
        modified_frames=[int(i) for i in np.flatnonzero(frame_rotations > 1e-6)],
        final_gate=final_gate,
        joint_feasible=bool(final_gate["passed"]),
        final=public_metrics(stats, torsion_ref=baseline),
        _final_frames=current,
    )


def _cross_check_with_structure_generator(sequence: str, frames: np.ndarray, fast_stats: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute via StructureGenerator + measure_open_chain_geometry."""
    from mdna.generators import StructureGenerator
    from mdna.structure_qc import measure_open_chain_geometry

    traj = StructureGenerator(sequence=sequence, frames=frames).get_traj(remove_terminal_phosphates=True)
    heavy = traj.atom_slice([atom.index for atom in traj.topology.atoms if atom.element.atomic_number > 1])
    qc = measure_open_chain_geometry(heavy, include_contact_pairs=True)
    fixed = fixed_heavy_indexes(heavy.topology)
    ref = describe(frames, heavy, qc, fixed)
    ref_max_o3p = ref["longest_links"][0]["o3p_A"] if ref["longest_links"] else None
    ref_min_fix = ref["closest_fixed_pairs"][0]["distance_A"] if ref["closest_fixed_pairs"] else None
    matches = (
        ref["fixed_contacts"] == fast_stats["fixed_contacts"]
        and ref["fixed_contacts_below_1A"] == fast_stats["fixed_contacts_below_1A"]
        and ref["short_heavy_contacts"] == fast_stats["short_heavy_contacts"]
        and ref["angle_outliers"] == fast_stats["angle_outliers"]
        and (ref_max_o3p is None or abs(ref_max_o3p - fast_stats["max_o3p_A"]) < 1e-8)
        and (ref_min_fix is None or abs(ref_min_fix - fast_stats["min_fixed_atom_dist_A"]) < 1e-8)
    )
    if not matches:
        raise RuntimeError("Cross-check against StructureGenerator failed")
    return dict(verified=True, short_heavy_contacts=ref["short_heavy_contacts"], fixed_contacts=ref["fixed_contacts"])


def evaluate(
    source: Path,
    *,
    joint_phase: bool = False,
    acceptance: str = "p03",
    local_orientation: bool = False,
    torsion_cap_deg: float = 60.0,
    max_local_rotation_deg: float = 30.0,
) -> dict[str, Any]:
    from mdna.generators import StructureGenerator
    from mdna.structure_qc import measure_open_chain_geometry

    raw = source.read_bytes()
    previous = json.loads(raw)
    if "sweeps" in previous:
        frozen_raw = source.with_name(previous["source_report"]).read_bytes()
        if sha256(frozen_raw).hexdigest() != previous["source_sha256"]:
            raise ValueError("Frozen center report hash differs")
        frozen = json.loads(frozen_raw)
        seed, sequence = frozen["seed"], frozen["sequence"]
        centers = np.asarray(frozen["final"]["frame_origins_nm"])
        points = controls(seed)
        outgoing = frames_on_grid(points, centers)
        (sweep,) = [row for row in previous["sweeps"] if row["torsion_cap_deg"] == 60.0]
        resumed = outgoing
        for step in sweep["steps"]:
            if step["status"] == "accepted":
                resumed = rotate_frames(resumed, step["frames"], step["local_basis_axis"], step["angles_deg"])
        expected_contacts = sweep["final_short_heavy_contacts"]
        baseline_kind = "resampling_plus_60deg_torsion_sweep"
    elif "final" in previous and "frame_origins_nm" in previous["final"]:
        seed, sequence = previous["seed"], previous["sequence"]
        centers = np.asarray(previous["final"]["frame_origins_nm"])
        points = controls(seed)
        resumed = frames_on_grid(points, centers)
        expected_contacts = previous["final"]["result"]["short_heavy_contacts"]
        baseline_kind = "resampling_adjacent_round10"
    else:
        raise ValueError(f"Unsupported source report format in {source}")

    evaluator = FastDuplexEvaluator.for_sequence(sequence)
    baseline_fast = evaluator.evaluate(resumed)
    _cross_check_with_structure_generator(sequence, resumed, baseline_fast)
    if baseline_fast["short_heavy_contacts"] != expected_contacts:
        raise ValueError("Frozen reference contact count differs after replay")

    report: dict[str, Any] = dict(
        seed=seed,
        sequence=sequence,
        source_report=source.name,
        source_sha256=sha256(raw).hexdigest(),
        baseline_kind=baseline_kind,
        fixed_frame_centers=True,
        endpoint_error_nm=[0.0, 0.0],
        baseline_60deg=public_metrics(baseline_fast),
    )

    if joint_phase and acceptance == "legacy":
        fixed = None

        def measure_legacy(frames: np.ndarray) -> dict[str, Any]:
            nonlocal fixed
            if not np.array_equal(frames[:, 0], centers):
                raise ValueError("Frame centers changed")
            traj = StructureGenerator(sequence=sequence, frames=frames).get_traj(remove_terminal_phosphates=True)
            traj = traj.atom_slice([atom.index for atom in traj.topology.atoms if atom.element.atomic_number > 1])
            if fixed is None:
                fixed = fixed_heavy_indexes(traj.topology)
            return describe(frames, traj, measure_open_chain_geometry(traj, include_contact_pairs=True), fixed)

        baseline_legacy = measure_legacy(resumed)
        return dict(report, **_legacy_refine_phase(resumed, baseline_legacy, measure_legacy, seed=seed))

    if joint_phase:
        res = refine_phase_p03(evaluator, resumed, baseline_fast, seed=seed, torsion_cap_deg=torsion_cap_deg)
        final_frames = res.pop("_final_frames")
        res["structure_generator_crosscheck"] = _cross_check_with_structure_generator(sequence, final_frames, res["final"])
        return dict(report, **res)

    if local_orientation:
        res = refine_local_orientation(
            evaluator,
            resumed,
            baseline_fast,
            seed=seed,
            max_local_rotation_deg=max_local_rotation_deg,
            torsion_cap_deg=torsion_cap_deg,
        )
        final_frames = res.pop("_final_frames")
        res["structure_generator_crosscheck"] = _cross_check_with_structure_generator(sequence, final_frames, res["final"])
        return dict(report, **res)

    # 16-candidate global audit with both legacy and PRD P0.3 evaluations
    candidates = []
    p03_rejections: Counter[str] = Counter()
    for mode in ("outgoing", "bisector"):
        frames = frames_on_grid(points, centers, tangent_mode=mode)
        for phase in range(0, 360, 45):
            trial = frames.copy()
            rotations = Rotation.from_rotvec(trial[:, 3] * np.radians(phase))
            for i, rotation in enumerate(rotations):
                trial[i, 1:] = rotation.apply(trial[i, 1:])
            stats = evaluator.evaluate(trial)
            gate = check_p03_gates(
                stats,
                baseline_fast,
                torsion_cap_deg=torsion_cap_deg,
                require_joint_improvement=True,
            )
            for reason in gate["failures"]:
                p03_rejections[reason] += 1
            candidates.append(
                dict(
                    tangent_mode=mode,
                    phase_deg=phase,
                    geometry=public_metrics(stats, torsion_ref=baseline_fast),
                    p03_gate=gate,
                )
            )

    def legacy_improves(row: dict[str, Any]) -> bool:
        stats = row["geometry"]
        return (
            stats["fixed_contacts"] < baseline_fast["fixed_contacts"]
            and stats["links_above_5A"] < baseline_fast["links_above_5A"]
            and stats["short_heavy_contacts"] <= baseline_fast["short_heavy_contacts"]
        )

    return dict(
        report,
        candidates=candidates,
        legacy_improved_candidates=[
            dict(tangent_mode=row["tangent_mode"], phase_deg=row["phase_deg"])
            for row in candidates
            if legacy_improves(row)
        ],
        p03_accepted_candidates=[
            dict(tangent_mode=row["tangent_mode"], phase_deg=row["phase_deg"])
            for row in candidates
            if row["p03_gate"]["passed"]
        ],
        p03_rejection_distribution=dict(p03_rejections),
    )


def evaluate_straight_baseline(
    *,
    torsion_cap_deg: float = 60.0,
    max_local_rotation_deg: float = 30.0,
) -> dict[str, Any]:
    """Run the frozen P0.3 gate + local orientation search on a 48 bp straight duplex baseline."""
    from mdna import make

    points = controls(20261127)
    straight = np.linspace(points[0], points[-1], len(points))
    model = make(sequence=SEQUENCE, control_points=straight, preserve_path_endpoints=True)
    frames = model.get_frames()[:, 0].copy()
    evaluator = FastDuplexEvaluator.for_sequence(SEQUENCE)
    baseline_fast = evaluator.evaluate(frames)
    _cross_check_with_structure_generator(SEQUENCE, frames, baseline_fast)

    res = refine_local_orientation(
        evaluator,
        frames,
        baseline_fast,
        seed="straight_48bp",
        max_local_rotation_deg=max_local_rotation_deg,
        torsion_cap_deg=torsion_cap_deg,
    )
    final_frames = res.pop("_final_frames")
    res["structure_generator_crosscheck"] = _cross_check_with_structure_generator(SEQUENCE, final_frames, res["final"])
    non_worsening_gate = check_p03_gates(
        evaluator.evaluate(final_frames),
        baseline_fast,
        torsion_cap_deg=torsion_cap_deg,
        require_joint_improvement=False,
        require_any_improvement=False,
    )
    return dict(
        seed="straight_48bp",
        sequence=SEQUENCE,
        fixed_frame_centers=True,
        endpoint_error_nm=np.linalg.norm(final_frames[[0, -1], 0] - straight[[0, -1]], axis=1).tolist(),
        baseline=public_metrics(baseline_fast),
        non_worsening_gate=non_worsening_gate,
        **res,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="*", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--joint-phase",
        action="store_true",
        help="Refine local axial phase using both long links and fixed-atom contacts.",
    )
    mode.add_argument(
        "--local-orientation",
        action="store_true",
        help="Run the frozen controlled local 3D orientation prototype under PRD P0.3 gates.",
    )
    parser.add_argument(
        "--acceptance",
        choices=("p03", "legacy"),
        default="p03",
        help="Acceptance rule used with --joint-phase (default: p03).",
    )
    parser.add_argument("--torsion-cap-deg", type=float, default=60.0)
    parser.add_argument("--max-local-rotation-deg", type=float, default=30.0)
    parser.add_argument(
        "--straight-baseline",
        action="store_true",
        help="Include a 48 bp straight duplex control evaluated with the frozen P0.3 method.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.source and not args.straight_baseline:
        parser.error("provide --source paths or --straight-baseline")
    if args.acceptance == "legacy" and not args.joint_phase:
        parser.error("--acceptance legacy requires --joint-phase")
    sys.path.insert(0, str(ROOT))
    with redirect_stdout(sys.stderr):
        cases = [
            evaluate(
                path,
                joint_phase=args.joint_phase,
                acceptance=args.acceptance,
                local_orientation=args.local_orientation,
                torsion_cap_deg=args.torsion_cap_deg,
                max_local_rotation_deg=args.max_local_rotation_deg,
            )
            for path in args.source
        ]
        if args.straight_baseline:
            cases.append(
                evaluate_straight_baseline(
                    torsion_cap_deg=args.torsion_cap_deg,
                    max_local_rotation_deg=args.max_local_rotation_deg,
                )
            )
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")
