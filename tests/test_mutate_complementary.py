import mdtraj as md
import numpy as np

import mdna
from mdna.utils import get_base_pair_dict


def resnames(dna):
    return [r.name for r in dna.get_traj().topology.residues]


def test_complementary_mutation_from_either_strand():
    dna = mdna.make(sequence="GACGTTCA")
    n = 8
    # residue 2 is on the leading strand; residue 2n-1-5 is the partner of bp 5, on the other strand
    dna.mutate(mutations={2: "A", 2 * n - 1 - 5: "G"}, complementary=True)
    names = resnames(dna)
    assert (names[2], names[2 * n - 1 - 2]) == ("DA", "DT")
    assert (names[2 * n - 1 - 5], names[5]) == ("DG", "DC")


def test_pairs_follow_chain_position_with_non_canonical_bases():
    dna = mdna.make(sequence="GBCZTA")
    residues = list(dna.get_traj().topology.residues)
    pairs = get_base_pair_dict(dna.get_traj())
    assert all(pairs[residues[i]] is residues[11 - i] and pairs[residues[11 - i]] is residues[i] for i in range(6))


def test_mutation_uses_chainids_when_dna_is_not_first():
    dna = mdna.make(sequence="GACGTTCA").get_traj()
    top = md.Topology()
    chain = top.add_chain()
    for _ in range(5):
        top.add_atom("CA", md.element.carbon, top.add_residue("ALA", chain))
    complex_ = mdna.load(traj=md.Trajectory(np.zeros((1, 5, 3)), top).stack(dna), chainids=[1, 2])
    before = resnames(complex_)
    complex_.mutate({5 + 2: "A"})  # third base of the leading strand, after the 5 protein residues
    changed = {i: new for i, (old, new) in enumerate(zip(before, resnames(complex_))) if old != new}
    assert changed == {5 + 2: "DA", 5 + 13: "DT"}
