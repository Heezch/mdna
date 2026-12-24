# Software module for DNA structure generation and analysis

A Python toolkit for generation and analysis of double-stranded DNA structures.

---

## What is MDNA?

MDNA enables the construction of arbitrarily shaped DNA using spline-based mapping, supports canonical and non-canonical nucleotides, and integrates Monte Carlo relaxation to obtain physically consistent configurations. In addition, it implements rigid base parameter analysis and linking number calculations, and exports directly to MDTraj and OpenMM compatible trajectories for molecular dynamics workflows.


## Example Gallery

Three examples that highlight the building of biomolecular assemblies with MDNA: extension of DNA structures, using proteins as scaffold to generate DNA structure, and connecting two DNA strands to form a DNA loop. Molecular representations are visualized with Mol* Viewer.

<div class="image-gallery">
  <a href="assets/gallery/image1.png" class="glightbox">
    <img src="assets/gallery/image1.png" alt="DNA Extension" />
  </a>
  <a href="assets/gallery/image2.png" class="glightbox">
    <img src="assets/gallery/image2.png" alt="Protein-Scaffolded DNA" />
  </a>
  <a href="assets/gallery/image3.png" class="glightbox">
    <img src="assets/gallery/image3.png" alt="DNA Loop Connection" />
  </a>
</div>

## Quick Example

```python
import mdna

# Generate a 100-bp DNA minicircle
dna = mdna.make(n_bp=100, circular=True)

# Relax the structure
dna.minimize()

# Compute rigid base parameters
params, names = dna.get_parameters()

# Export to PDB
dna.save_pdb('minicircle.pdb')
```

## Key Features

- **Arbitrary DNA shapes** via spline control points
- **Sequence-driven construction** with canonical and non-canonical bases (hachimoji, fluorescent, hydrophobic UBPs)
- **Hoogsteen base flipping** and **methylation** editing
- **Circular DNA** generation with linking number control ($\Delta Lk$)
- **Monte Carlo relaxation** for physically consistent configurations
- **Rigid base parameter analysis**: shear, stretch, stagger, buckle, propeller, opening, shift, slide, rise, tilt, roll, twist
- **MDTraj interoperability** for seamless MD workflows

---

## Documentation

| Section | Description |
|---------|-------------|
| **[Getting Started](getting-started/installation.md)** | Install MDNA and generate your first DNA in 5 minutes |
| **[User Guide](guide/overview.md)** | Task-oriented guides: [Build](guide/building.md) · [Modify](guide/modifying.md) · [Analyse](guide/analyzing.md) |
| **[Concepts](concepts/architecture.md)** | Architecture, splines, rigid base formalism |
| **[Jupyter Notebooks](index-notebooks.md)** | Interactive tutorials from basic to advanced |
| **[API Reference](api/index.md)** | Complete reference for all classes and functions |



## Community projects

Projects by others that build on MDNA:

- [knotty](https://github.com/adukhan99/knotty): generates DNA knots from standard knot notations, with control points or circular structures ready for MDNA.
- [SketchDNA (SDNA)](https://github.com/sudhishgupta/SDNA): sketch 3D paths and turn them into all-atom and Martini coarse-grained DNA models.
- [MDNA4scDNA](https://github.com/DiLiuLab/MDNA4scDNA): teaching GUI for building supercoiled DNA minicircles, which writes a commented, standalone Python script for every run.

These projects are maintained by their own authors. Built something with MDNA? Open a pull request on [GitHub](https://github.com/heezch/mdna) to add it here.

## Citation

If you use MDNA in your research, please cite:

> Link to the [publication](https://doi.org/10.1093/nar/gkag549) at Nucleic Acids Research, Volume 54, Issue 10, 10 June 2026, gkag549.

If you use the Monte Carlo simulation / minimization features, please also cite the underlying PMCpy work:

> Enrico Skoruppa, Helmut Schiessel,
> **Systematic coarse-graining of sequence-dependent structure and elasticity of double-stranded DNA**,
> *Physical Review Research* **7**, 013044 (2025).
> DOI: [10.1103/PhysRevResearch.7.013044](https://doi.org/10.1103/PhysRevResearch.7.013044)

> Willem Vanderlinden, Enrico Skoruppa, Pauline J. Kolbeck, Enrico Carlon, Jan Lipfert,
> **DNA fluctuations reveal the size and dynamics of topological domains**,
> *PNAS Nexus* **1**(5), pgac268 (2022).
> DOI: [10.1093/pnasnexus/pgac268](https://doi.org/10.1093/pnasnexus/pgac268)

## Acknowledgements

This project is supported by the NWO Klein grant.
