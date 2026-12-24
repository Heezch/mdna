# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning.

## [Unreleased]

## [0.3.0] - 2026-12-24

### Added
- `mdna.Nucleic`, `mdna.SplineFrames` and `mdna.BP_MAP` are public; `get_frames()` and `minimize()` document the frame layout and the Monte Carlo trace (`minimizer.out`).
- `make(circular=True)` prints a note when the two ends of the structure are apart; `minimize(simple=True, exvol_rad=0)` can close the gap.
- `minimize()` warns when no Monte Carlo move was accepted, for example on a circular structure whose control points do not close; it was returned unchanged without notice.

### Changed
- Rescaling a spline to `n_bp` scales about the control points' centroid instead of the origin, so the structure stays where its control points are. The default straight DNA of `make()` is now centred on the origin rather than starting at it, so its coordinates shift: 100 bp now runs from x = -16.3 to 17.3 nm instead of 0 to 33.7 nm. Shapes that repeat their first point, such as `Shapes.circle()`, shift slightly.

### Fixed
- `mutate(complementary=True)` raised a KeyError for residues on the second strand, and pairs shifted after non-canonical or methylated bases; residues now pair by chain position, within the strands given by `chainids`.
- `connect()` no longer depends on where the DNA sits: away from the origin the linker's base pairs were pulled apart (up to 80 A at 50 nm).
- `connect()` spaces the linker evenly between the two strands; the steps at both joins were longer than the rest (5.4 against 3.0 A in a 14 bp linker).
- NumPy 2 support (`np.NaN` in `GrooveAnalysis`).
- A debug print in `Mutate`.
- `minimize(simple=True)` ran full equilibration unless `equilibrate_writhe=True` was also given; it now runs simple equilibration.
- Simple equilibration never ended when no move was accepted, for example on a circular structure whose control points do not close.
- Simple equilibration now returns its energy trace as `minimizer.out["energies"]`, one (cycle, energy) row per snapshot; it was collected but dropped.
- The last base-pair step of a spline (for a circle, the step that closes it) was too long, 3.4 × (1 + n/999) A, so 6.8 A at 1000 bp: the arc length missed the spline's last segment. Every step is now 3.4 A. A spline built without `n_bp` can come out one base pair longer, because its length is now measured in full.

## [0.1.1] - 2026-02-28

### Fixed
- Excluded accidental platform-specific compiled extension artifacts (`*.so`, `*.pyd`) and generated Cython build outputs from release artifacts.

## [0.1.0] - 2026-02-28

### Added
-

### Changed
- Major documentation refresh and structure cleanup for MkDocs content.
- Archived orphaned legacy pages and removed duplicate URL generation warnings.

### Fixed
- Resolved multiple primary URL warnings in site build output.
