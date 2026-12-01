"""P0.2/P0.3 geometry evaluation, acceptance gates, and severity scoring for open-path DNA."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from evaluate_open_path_bends import (
    LINK_ANGLE_WINDOWS_DEG,
    LINK_TORSION_FIELDS,
    ROOT,
    screen_atomic_geometry,
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mdna.generators import SequenceGenerator
from probe_open_path_resampling import duplex_atom_frames
from probe_resampled_orientation import angle_outliers, periodic_change, torsion_changes

WC_HBOND_PAIRS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("DA", "DT"): (("N6", "O4"), ("N1", "N3")),
    ("DT", "DA"): (("O4", "N6"), ("N3", "N1")),
    ("DG", "DC"): (("O6", "N4"), ("N1", "N3"), ("N2", "O2")),
    ("DC", "DG"): (("N4", "O6"), ("N3", "N1"), ("O2", "N2")),
}

CHIRAL_CENTERS: tuple[tuple[str, tuple[str, str, str]], ...] = (
    ("C1'", ("O4'", "C2'", "GLY_N")),
    ("C3'", ("C2'", "C4'", "O3'")),
    ("C4'", ("C3'", "O4'", "C5'")),
)


def _glycosidic_base_group_mdtraj(topology: Any, residue: Any) -> tuple[list[int], list[int]]:
    """Find base-side atoms after cutting C1'-N1/N9 on an MDTraj Topology."""
    residue_atoms = list(residue.atoms)
    atoms_by_name = {atom.name: atom for atom in residue_atoms}
    glycosidic_name = "N1" if residue.name in {"DC", "DT"} else "N9"
    if "C1'" not in atoms_by_name or glycosidic_name not in atoms_by_name:
        raise ValueError(f"Cannot identify glycosidic bond in {residue.name} {residue.index}")
    glyco_n = atoms_by_name[glycosidic_name]
    res_indices = {atom.index for atom in residue_atoms}
    adjacency: dict[int, set[int]] = {atom.index: set() for atom in residue_atoms}
    for a, b in topology.bonds:
        if a.index not in res_indices or b.index not in res_indices:
            continue
        if {a.name, b.name} == {"C1'", glycosidic_name}:
            continue
        adjacency[a.index].add(b.index)
        adjacency[b.index].add(a.index)
    visited = {glyco_n.index}
    stack = [glyco_n.index]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current] - visited:
            visited.add(neighbor)
            stack.append(neighbor)
    heavy = [atom.index for atom in residue_atoms if atom.index in visited and atom.element.symbol != "H"]
    if not heavy:
        raise ValueError(f"No base heavy atoms found in {residue.name} {residue.index}")
    return sorted(visited), heavy


def fixed_heavy_indexes_from_topology(topology: Any) -> set[int]:
    """Return base + C1' + terminal heavy atom indices fixed under backbone minimization."""
    fixed: set[int] = set()
    for chain in topology.chains:
        residues = list(chain.residues)
        for residue in residues:
            _, base_heavy = _glycosidic_base_group_mdtraj(topology, residue)
            fixed.update(base_heavy)
            fixed.update(
                atom.index
                for atom in residue.atoms
                if atom.name == "C1'" or residue in (residues[0], residues[-1])
            )
    return fixed


def _signed_tetrahedral_volume(center: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(np.dot(np.cross(a - center, b - center), c - center))


def _vec_angles(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    left = a - b
    right = c - b
    cross_norm = np.linalg.norm(np.cross(left, right), axis=1)
    dot = np.einsum("ij,ij->i", left, right)
    return np.degrees(np.arctan2(cross_norm, dot))


def _vec_dihedrals(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    axis = c - b
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    first = a - b
    last = d - c
    first = first - np.einsum("ij,ij->i", first, axis)[:, None] * axis
    last = last - np.einsum("ij,ij->i", last, axis)[:, None] * axis
    y = np.einsum("ij,ij->i", np.cross(axis, first), last)
    x = np.einsum("ij,ij->i", first, last)
    return np.degrees(np.arctan2(y, x))


def check_pairing_and_chirality(
    xyz_A: np.ndarray,
    bp_c1_idx: np.ndarray,
    bp_c1_tpl: np.ndarray,
    bp_hb_idx: np.ndarray,
    bp_hb_tpl: np.ndarray,
    chiral_idx: np.ndarray,
    chiral_sign: np.ndarray,
    frames: np.ndarray,
) -> dict[str, Any]:
    """Verify proper right-handed frames, canonical WC base pairing, and sugar chirality."""
    basis = frames[:, 1:, :]
    gram_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", basis, basis) - np.eye(3)[None, :, :])))
    min_det = float(np.min(np.linalg.det(basis)))
    frames_valid = gram_err <= 1e-3 and min_det > 0.9

    c1_dists = np.linalg.norm(xyz_A[bp_c1_idx[:, 0]] - xyz_A[bp_c1_idx[:, 1]], axis=1)
    c1_drifts = np.abs(c1_dists - bp_c1_tpl)
    hb_dists = np.linalg.norm(xyz_A[bp_hb_idx[:, 0]] - xyz_A[bp_hb_idx[:, 1]], axis=1)
    hb_drifts = np.abs(hb_dists - bp_hb_tpl)
    max_bp_drift = float(max(np.max(c1_drifts), np.max(hb_drifts)))
    pairing_violations = []
    for idx in np.flatnonzero((c1_drifts > 0.05) | (c1_dists < 9.5) | (c1_dists > 11.8))[:5]:
        pairing_violations.append(dict(frame=int(idx), type="c1_distance", observed_A=float(c1_dists[idx])))
    for idx in np.flatnonzero((hb_drifts > 0.05) | (hb_dists < 2.4) | (hb_dists > 3.5))[:5]:
        pairing_violations.append(dict(hbond_index=int(idx), type="wc_hbond", observed_A=float(hb_dists[idx])))

    c = xyz_A[chiral_idx[:, 0]]
    v1 = xyz_A[chiral_idx[:, 1]] - c
    v2 = xyz_A[chiral_idx[:, 2]] - c
    v3 = xyz_A[chiral_idx[:, 3]] - c
    vols = np.einsum("ij,ij->i", np.cross(v1, v2), v3)
    chiral_inversions = int(np.sum((vols * chiral_sign <= 0.0) | (np.abs(vols) < 0.2)))

    return dict(
        frames_valid=frames_valid,
        frame_orthogonality_error=gram_err,
        min_frame_determinant=min_det,
        base_pairing_ok=not pairing_violations,
        max_base_pair_drift_A=max_bp_drift,
        pairing_violations=pairing_violations,
        sugar_chirality_ok=chiral_inversions == 0,
        chiral_inversions=chiral_inversions,
    )


@dataclass
class FastDuplexEvaluator:
    """Exact precomputed-topology evaluator matching StructureGenerator + measure_open_chain_geometry."""

    sequence: str
    heavy_traj: Any
    bp_atom_indices: list[list[int]]
    template_bp_xyz_nm: list[np.ndarray]
    fixed_indexes: set[int]
    heavy_indexes: np.ndarray
    excluded_matrix: np.ndarray
    is_fixed_heavy: np.ndarray
    fixed_heavy_positions: np.ndarray
    link_meta: list[dict[str, Any]]
    link_atom_idx: np.ndarray
    atom_labels: list[dict[str, Any]]
    atom_frames: dict[int, int]
    residue_frames: dict[int, int]
    bp_c1_idx: np.ndarray
    bp_c1_tpl: np.ndarray
    bp_hb_idx: np.ndarray
    bp_hb_tpl: np.ndarray
    chiral_idx: np.ndarray
    chiral_sign: np.ndarray

    @classmethod
    def for_sequence(cls, sequence: str) -> "FastDuplexEvaluator":
        seq_gen = SequenceGenerator(sequence=sequence, circular=False)
        base_traj = seq_gen.traj
        phosphor_termini = base_traj.top.select(
            f"name P OP1 OP2 and resid 0 {base_traj.top.chain(0).n_residues}"
        )
        keep_all = [at for at in base_traj.top.select("all") if at not in phosphor_termini]
        trimmed = base_traj.atom_slice(keep_all)
        heavy_idx = [a.index for a in trimmed.topology.atoms if a.element.atomic_number > 1]
        heavy_traj = trimmed.atom_slice(heavy_idx)

        top = heavy_traj.topology
        atoms = list(top.atoms)
        neighbors: list[set[int]] = [set() for _ in atoms]
        for a, b in top.bonds:
            neighbors[a.index].add(b.index)
            neighbors[b.index].add(a.index)

        heavy_indexes = np.asarray(
            [a.index for a in atoms if a.element is not None and a.element.atomic_number > 1],
            dtype=int,
        )
        heavy_pos = {int(idx): pos for pos, idx in enumerate(heavy_indexes)}
        n_heavy = len(heavy_indexes)
        excluded_matrix = np.zeros((n_heavy, n_heavy), dtype=bool)
        for i in heavy_indexes:
            ii = int(i)
            pi = heavy_pos[ii]
            hop1 = neighbors[ii]
            hop2 = set().union(*(neighbors[k] for k in hop1)) if hop1 else set()
            hop3 = set().union(*(neighbors[k] for k in hop2)) if hop2 else set()
            for jj in hop1 | hop2 | hop3:
                pj = heavy_pos.get(jj)
                if pj is not None:
                    excluded_matrix[pi, pj] = True
                    excluded_matrix[pj, pi] = True

        chains = list(top.chains)
        sense_res = list(chains[0].residues)
        anti_res = list(chains[1].residues)[::-1]
        bp_atom_indices = [
            [a.index for a in s.atoms] + [a.index for a in a_r.atoms]
            for s, a_r in zip(sense_res, anti_res, strict=True)
        ]
        template_bp_xyz_nm = [heavy_traj.xyz[0, idx, :].copy() for idx in bp_atom_indices]
        fixed_indexes = fixed_heavy_indexes_from_topology(top)
        is_fixed_heavy = np.asarray([int(i) in fixed_indexes for i in heavy_indexes], dtype=bool)
        fixed_heavy_positions = np.flatnonzero(is_fixed_heavy)

        atom_frames = duplex_atom_frames(top)
        residue_frames = {atom.residue.index: atom_frames[atom.index] for atom in atoms}

        resseq_by_res = {}
        for chain in chains:
            for pos, res in enumerate(chain.residues, 1):
                resseq_by_res[res.index] = pos

        atom_labels = [
            dict(
                atom_index=atom.index,
                chain_index=atom.residue.chain.index,
                residue_index=atom.residue.index,
                residue_seq=resseq_by_res[atom.residue.index],
                residue_name=atom.residue.name,
                atom_name=atom.name,
            )
            for atom in atoms
        ]

        link_meta = []
        link_atom_rows = []
        for chain in chains:
            residues = list(chain.residues)
            maps = [{a.name: a.index for a in res.atoms} for res in residues]
            for left, right, lmap, rmap in zip(residues, residues[1:], maps, maps[1:]):
                bond_present = "O3'" in lmap and "P" in rmap and rmap["P"] in neighbors[lmap["O3'"]]
                link_meta.append(
                    dict(
                        chain_index=chain.index,
                        left_residue_index=left.index,
                        right_residue_index=right.index,
                        left_residue_seq=resseq_by_res[left.index],
                        right_residue_seq=resseq_by_res[right.index],
                        bond_present=bond_present,
                        left_residue_name=left.name,
                        right_residue_name=right.name,
                        atom_pair=["O3'", "P"],
                    )
                )
                link_atom_rows.append(
                    [lmap["C4'"], lmap["C3'"], lmap["O3'"], rmap["P"], rmap["O5'"], rmap["C5'"], rmap["C4'"]]
                )
        link_atom_idx = np.asarray(link_atom_rows, dtype=int)

        tpl_A = np.asarray(heavy_traj.xyz[0], dtype=float) * 10.0
        bp_c1_rows, bp_c1_tpl_rows = [], []
        bp_hb_rows, bp_hb_tpl_rows = [], []
        for frame_idx, (s_res, a_res) in enumerate(zip(sense_res, anti_res, strict=True)):
            s_map = {a.name: a.index for a in s_res.atoms}
            a_map = {a.name: a.index for a in a_res.atoms}
            pair_key = (s_res.name, a_res.name)
            if pair_key not in WC_HBOND_PAIRS:
                raise ValueError(f"Unsupported non-WC base pair {pair_key} at frame {frame_idx}")
            c1s, c1a = s_map["C1'"], a_map["C1'"]
            bp_c1_rows.append([c1s, c1a])
            bp_c1_tpl_rows.append(float(np.linalg.norm(tpl_A[c1s] - tpl_A[c1a])))
            for sa, aa in WC_HBOND_PAIRS[pair_key]:
                ia, ib = s_map[sa], a_map[aa]
                bp_hb_rows.append([ia, ib])
                bp_hb_tpl_rows.append(float(np.linalg.norm(tpl_A[ia] - tpl_A[ib])))

        chiral_rows, chiral_signs = [], []
        for res in top.residues:
            rmap = {a.name: a.index for a in res.atoms}
            gly_n = "N1" if res.name in {"DC", "DT"} else "N9"
            for center_name, (n1, n2, n3) in CHIRAL_CENTERS:
                n3_name = gly_n if n3 == "GLY_N" else n3
                c_i, a_i, b_i, d_i = rmap[center_name], rmap[n1], rmap[n2], rmap[n3_name]
                vol = _signed_tetrahedral_volume(tpl_A[c_i], tpl_A[a_i], tpl_A[b_i], tpl_A[d_i])
                chiral_rows.append([c_i, a_i, b_i, d_i])
                chiral_signs.append(1.0 if vol > 0 else -1.0)

        return cls(
            sequence=sequence,
            heavy_traj=heavy_traj,
            bp_atom_indices=bp_atom_indices,
            template_bp_xyz_nm=template_bp_xyz_nm,
            fixed_indexes=fixed_indexes,
            heavy_indexes=heavy_indexes,
            excluded_matrix=excluded_matrix,
            is_fixed_heavy=is_fixed_heavy,
            fixed_heavy_positions=fixed_heavy_positions,
            link_meta=link_meta,
            link_atom_idx=link_atom_idx,
            atom_labels=atom_labels,
            atom_frames=atom_frames,
            residue_frames=residue_frames,
            bp_c1_idx=np.asarray(bp_c1_rows, dtype=int),
            bp_c1_tpl=np.asarray(bp_c1_tpl_rows, dtype=float),
            bp_hb_idx=np.asarray(bp_hb_rows, dtype=int),
            bp_hb_tpl=np.asarray(bp_hb_tpl_rows, dtype=float),
            chiral_idx=np.asarray(chiral_rows, dtype=int),
            chiral_sign=np.asarray(chiral_signs, dtype=float),
        )

    def build_xyz_A(self, frames: np.ndarray) -> np.ndarray:
        xyz_nm = self.heavy_traj.xyz[0].copy()
        for frame, atom_idx, tpl in zip(frames, self.bp_atom_indices, self.template_bp_xyz_nm, strict=True):
            xyz_nm[atom_idx, :] = tpl @ frame[1:] + frame[0]
        return np.asarray(xyz_nm, dtype=float) * 10.0

    def evaluate(self, frames: np.ndarray, *, contact_cutoff_A: float = 2.0) -> dict[str, Any]:
        xyz_A = self.build_xyz_A(frames)
        centers = frames[:, 0]

        def placement(i: int, j: int) -> dict[str, Any]:
            return dict(
                frames=[int(i), int(j)],
                frame_span=int(abs(i - j)),
                center_distance_A=float(np.linalg.norm(centers[i] - centers[j]) * 10.0),
                tangent_change_deg=float(np.degrees(np.arccos(np.clip(frames[i, 3] @ frames[j, 3], -1.0, 1.0)))),
            )

        lc4, lc3, lo3, rp, ro5, rc5, rc4 = [xyz_A[self.link_atom_idx[:, k]] for k in range(7)]
        o3p_all = np.linalg.norm(lo3 - rp, axis=1)
        a_c3o3p = _vec_angles(lc3, lo3, rp)
        a_o3po5 = _vec_angles(lo3, rp, ro5)
        a_po5c5 = _vec_angles(rp, ro5, rc5)
        d_c4c3o3p = _vec_dihedrals(lc4, lc3, lo3, rp)
        d_c3o3po5 = _vec_dihedrals(lc3, lo3, rp, ro5)
        d_o3po5c5 = _vec_dihedrals(lo3, rp, ro5, rc5)
        d_po5c5c4 = _vec_dihedrals(rp, ro5, rc5, rc4)

        links = []
        for idx, meta in enumerate(self.link_meta):
            row = dict(meta)
            row["o3p_A"] = float(o3p_all[idx])
            row["c3_o3_p_deg"] = float(a_c3o3p[idx])
            row["o3_p_o5_deg"] = float(a_o3po5[idx])
            row["p_o5_c5_deg"] = float(a_po5c5[idx])
            row["c4_c3_o3_p_deg"] = float(d_c4c3o3p[idx])
            row["c3_o3_p_o5_deg"] = float(d_c3o3po5[idx])
            row["o3_p_o5_c5_deg"] = float(d_o3po5c5[idx])
            row["p_o5_c5_c4_deg"] = float(d_po5c5c4[idx])
            links.append(row)

        heavy_xyz = xyz_A[self.heavy_indexes]
        tree = cKDTree(heavy_xyz)
        raw = tree.query_pairs(contact_cutoff_A, output_type="ndarray")
        if len(raw):
            keep = ~self.excluded_matrix[raw[:, 0], raw[:, 1]]
            raw = raw[keep]
        if len(raw):
            dists = np.linalg.norm(heavy_xyz[raw[:, 0]] - heavy_xyz[raw[:, 1]], axis=1)
            mask = dists < contact_cutoff_A
            raw = raw[mask]
            dists = dists[mask]
        else:
            dists = np.empty(0, dtype=float)

        short_heavy_contacts = int(len(dists))
        min_short_heavy_distance_A = float(np.min(dists)) if len(dists) else None

        if len(raw):
            fixed_mask = self.is_fixed_heavy[raw[:, 0]] & self.is_fixed_heavy[raw[:, 1]]
            fixed_raw = raw[fixed_mask]
            fixed_dists = dists[fixed_mask]
        else:
            fixed_raw = np.empty((0, 2), dtype=int)
            fixed_dists = np.empty(0, dtype=float)

        fixed_contacts = int(len(fixed_dists))
        fixed_contacts_below_1A = int(np.sum(fixed_dists < 1.0)) if fixed_contacts else 0

        if fixed_contacts:
            order = np.argsort(fixed_dists)
            min_fixed_dist_A = float(fixed_dists[order[0]])
            closest_pairs = [
                (int(self.heavy_indexes[fixed_raw[k, 0]]), int(self.heavy_indexes[fixed_raw[k, 1]]), float(fixed_dists[k]))
                for k in order[:5]
            ]
        else:
            fxyz = heavy_xyz[self.fixed_heavy_positions]
            ftree = cKDTree(fxyz)
            wider_pairs: list[tuple[int, int, float]] = []
            for radius in (4.0, 8.0, 20.0):
                wraw = ftree.query_pairs(radius, output_type="ndarray")
                if len(wraw):
                    p0 = self.fixed_heavy_positions[wraw[:, 0]]
                    p1 = self.fixed_heavy_positions[wraw[:, 1]]
                    wkeep = ~self.excluded_matrix[p0, p1]
                    p0, p1 = p0[wkeep], p1[wkeep]
                    if len(p0):
                        wd = np.linalg.norm(heavy_xyz[p0] - heavy_xyz[p1], axis=1)
                        worder = np.argsort(wd)[:5]
                        wider_pairs = [
                            (int(self.heavy_indexes[p0[k]]), int(self.heavy_indexes[p1[k]]), float(wd[k]))
                            for k in worder
                        ]
                        break
            min_fixed_dist_A = wider_pairs[0][2] if wider_pairs else None
            closest_pairs = wider_pairs

        qc_summary = dict(
            links=links,
            missing_links=sum(not row["bond_present"] for row in links),
            contact_cutoff_A=contact_cutoff_A,
            short_heavy_contacts=short_heavy_contacts,
            min_short_heavy_distance_A=min_short_heavy_distance_A,
            atoms_without_element=0,
        )
        triage = screen_atomic_geometry(qc_summary)
        ang_outliers = angle_outliers(links)
        unmeasured_angles = sum(
            row[field] is None for row in links for field in LINK_ANGLE_WINDOWS_DEG
        )
        measured_links = [row for row in links if row["o3p_A"] is not None]
        longest = sorted(measured_links, key=lambda row: -row["o3p_A"])[:5]
        max_o3p_A = longest[0]["o3p_A"] if longest else None
        invariants = check_pairing_and_chirality(
            xyz_A,
            self.bp_c1_idx,
            self.bp_c1_tpl,
            self.bp_hb_idx,
            self.bp_hb_tpl,
            self.chiral_idx,
            self.chiral_sign,
            frames,
        )

        return dict(
            fixed_contacts=fixed_contacts,
            fixed_contacts_below_1A=fixed_contacts_below_1A,
            min_fixed_atom_dist_A=min_fixed_dist_A,
            short_heavy_contacts=short_heavy_contacts,
            min_short_heavy_distance_A=min_short_heavy_distance_A,
            closest_fixed_pairs=[
                dict(
                    atom_i=self.atom_labels[i],
                    atom_j=self.atom_labels[j],
                    distance_A=d,
                    **placement(self.atom_frames[i], self.atom_frames[j]),
                )
                for i, j, d in closest_pairs
            ],
            longest_links=[
                dict(
                    **row,
                    **placement(
                        self.residue_frames[row["left_residue_index"]],
                        self.residue_frames[row["right_residue_index"]],
                    ),
                )
                for row in longest
            ],
            max_o3p_A=max_o3p_A,
            links_above_5A=sum(row["o3p_A"] > 5.0 for row in measured_links),
            short_links=sum(c["short_links"] for c in triage["per_chain"]),
            long_links=sum(c["long_links"] for c in triage["per_chain"]),
            missing_links=qc_summary["missing_links"],
            unmeasured_links=sum(c["unmeasured_links"] for c in triage["per_chain"]),
            unmeasured_angles=unmeasured_angles,
            angle_outliers=ang_outliers,
            angle_outliers_total=sum(ang_outliers.values()),
            triage=triage,
            invariants=invariants,
            _links=links,
        )


def max_periodic_torsion_change(base_links: list[dict[str, Any]], cand_links: list[dict[str, Any]]) -> float:
    """Maximum periodic torsion change across all 4 backbone torsions in degrees."""
    changes = [
        periodic_change(a[field], b[field])
        for a, b in zip(base_links, cand_links, strict=True)
        for field in LINK_TORSION_FIELDS
        if a[field] is not None and b[field] is not None
    ]
    return max(changes, default=0.0)


def check_p03_gates(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    base_reference: dict[str, Any] | None = None,
    torsion_cap_deg: float | None = 60.0,
    require_joint_improvement: bool = True,
    require_any_improvement: bool = True,
) -> dict[str, Any]:
    """Evaluate PRD P0.3 strict non-worsening gates and improvement criteria."""
    failures: list[str] = []
    inv = candidate["invariants"]
    if not inv["frames_valid"]:
        failures.append("invalid_frames")
    if not inv["base_pairing_ok"]:
        failures.append("base_pairing_violation")
    if not inv["sugar_chirality_ok"]:
        failures.append("sugar_chirality_inversion")

    refs = (reference,) if base_reference is None or base_reference is reference else (reference, base_reference)
    for tag, ref in zip(("step", "base")[: len(refs)], refs, strict=True):
        prefix = "" if len(refs) == 1 or tag == "step" else "base_"
        if candidate["min_fixed_atom_dist_A"] is None or ref["min_fixed_atom_dist_A"] is None:
            failures.append(f"{prefix}missing_fixed_distance")
        elif candidate["min_fixed_atom_dist_A"] < ref["min_fixed_atom_dist_A"] - 1e-8:
            failures.append(f"{prefix}min_fixed_atom_dist_worse")
        if candidate["fixed_contacts_below_1A"] > ref["fixed_contacts_below_1A"]:
            failures.append(f"{prefix}fixed_contacts_below_1A_worse")
        if candidate["fixed_contacts"] > ref["fixed_contacts"]:
            failures.append(f"{prefix}fixed_contacts_worse")
        if candidate["short_heavy_contacts"] > ref["short_heavy_contacts"]:
            failures.append(f"{prefix}short_heavy_contacts_worse")
        if candidate["max_o3p_A"] is None or ref["max_o3p_A"] is None:
            failures.append(f"{prefix}missing_max_o3p")
        elif candidate["max_o3p_A"] > ref["max_o3p_A"] + 1e-8:
            failures.append(f"{prefix}max_o3p_worse")
        if candidate["links_above_5A"] > ref["links_above_5A"]:
            failures.append(f"{prefix}links_above_5A_worse")
        if candidate["missing_links"] > ref["missing_links"]:
            failures.append(f"{prefix}missing_links_worse")
        if candidate["unmeasured_links"] > ref["unmeasured_links"]:
            failures.append(f"{prefix}unmeasured_links_worse")
        if candidate["unmeasured_angles"] > ref["unmeasured_angles"]:
            failures.append(f"{prefix}unmeasured_angles_worse")
        for key in LINK_ANGLE_WINDOWS_DEG:
            if candidate["angle_outliers"][key] > ref["angle_outliers"][key]:
                failures.append(f"{prefix}angle_{key}_worse")

    anchor_ref = base_reference if base_reference is not None else reference
    max_tor = None
    if "_links" in candidate and "_links" in anchor_ref:
        max_tor = max_periodic_torsion_change(anchor_ref["_links"], candidate["_links"])
        if torsion_cap_deg is not None and max_tor > torsion_cap_deg + 1e-8:
            failures.append("torsion_cap_exceeded")

    collision_improved = (
        candidate["min_fixed_atom_dist_A"] is not None
        and anchor_ref["min_fixed_atom_dist_A"] is not None
        and candidate["min_fixed_atom_dist_A"] > anchor_ref["min_fixed_atom_dist_A"] + 1e-6
    ) or (
        candidate["fixed_contacts_below_1A"] < anchor_ref["fixed_contacts_below_1A"]
        or candidate["fixed_contacts"] < anchor_ref["fixed_contacts"]
        or candidate["short_heavy_contacts"] < anchor_ref["short_heavy_contacts"]
    )
    break_improved = (
        candidate["max_o3p_A"] is not None
        and anchor_ref["max_o3p_A"] is not None
        and candidate["max_o3p_A"] < anchor_ref["max_o3p_A"] - 1e-6
    ) or (candidate["links_above_5A"] < anchor_ref["links_above_5A"])

    if require_joint_improvement:
        if not collision_improved:
            failures.append("no_collision_improvement")
        if not break_improved:
            failures.append("no_break_improvement")
    elif require_any_improvement and not (collision_improved or break_improved):
        if candidate["angle_outliers_total"] >= anchor_ref["angle_outliers_total"]:
            failures.append("no_geometry_improvement")

    return dict(
        passed=not failures,
        failures=list(dict.fromkeys(failures)),
        collision_improved=collision_improved,
        break_improved=break_improved,
        max_torsion_change_deg=max_tor,
    )


def severity_rank(stats: dict[str, Any]) -> tuple[Any, ...]:
    """Severity-first lexicographic score: worst clash/break first, then counts and angles."""
    min_fix = stats["min_fixed_atom_dist_A"] if stats["min_fixed_atom_dist_A"] is not None else 0.0
    max_o3p = stats["max_o3p_A"] if stats["max_o3p_A"] is not None else 0.0
    return (
        stats["fixed_contacts_below_1A"],
        stats["links_above_5A"],
        round(-min_fix, 6),
        round(max_o3p, 6),
        stats["angle_outliers_total"],
        stats["fixed_contacts"],
        stats["short_heavy_contacts"],
    )


def public_metrics(stats: dict[str, Any], *, torsion_ref: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strip internal fields like `_links` and attach optional torsion summary."""
    out = {k: v for k, v in stats.items() if not k.startswith("_")}
    if torsion_ref is not None and "_links" in stats and "_links" in torsion_ref:
        out["torsion_changes_vs_baseline"] = torsion_changes(torsion_ref["_links"], stats["_links"])
        out["max_torsion_change_deg"] = max_periodic_torsion_change(torsion_ref["_links"], stats["_links"])
    return out
