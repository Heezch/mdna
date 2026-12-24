# Monte Carlo Minimization

MDNA uses Monte Carlo (MC) simulations to relax DNA structures into physically
consistent configurations.  The minimization engine is powered by vendored
simulation code (originally from [PMCpy](https://github.com/eskoruppa/PMCpy)),
now integrated as `mdna.simulate`.

## Why Minimization?

When DNA is built from spline control points, the resulting structure captures
the desired global shape but may contain local strain — overlapping atoms,
unrealistic backbone geometries, or violated steric constraints.  MC
minimization resolves these issues by sampling thermal fluctuations around the
reference configuration while respecting an elastic energy model.

## The Rigid Base-Pair Model

The simulation engine treats each base-pair step as a rigid body connected to its neighbors
through a harmonic elastic potential parameterized by the six rigid base-pair
step parameters (shift, slide, rise, tilt, roll, twist).  The stiffness
matrices are sequence-dependent and derived from atomistic MD simulations.

```mermaid
graph LR
    A["BP i"] -- "elastic<br/>potential" --> B["BP i+1"]
    B -- "elastic<br/>potential" --> C["BP i+2"]
    C -- "..." --> D["BP n"]
    style A fill:#4051b5,color:#fff
    style B fill:#4051b5,color:#fff
    style C fill:#4051b5,color:#fff
    style D fill:#4051b5,color:#fff
```

Each MC move proposes a small random perturbation to a base-pair step, computes
the energy change, and accepts or rejects the move using the Metropolis
criterion at the specified temperature.

## Equilibration Modes

The `minimize()` method supports three equilibration strategies:

### Full Equilibration (default)

```python
dna.minimize()
```

Runs the full equilibration protocol.  This iteratively adjusts both the
step parameters and global configuration until convergence is reached.  The
equilibration monitors the energy trace and terminates when fluctuations
stabilize.

### Simple Equilibration

```python
dna.minimize(simple=True)
```

A lighter-weight equilibration that runs MC sweeps until the energy stops
drifting and fluctuates around a fixed value, instead of fitting an exponential
decay.  Faster but may not fully relax highly strained configurations.

### Writhe Equilibration

```python
dna.minimize(equilibrate_writhe=True)
```

Special mode for **circular DNA** that additionally equilibrates the writhe
($Wr$) while maintaining the target linking number ($Lk$).  It always uses
simple equilibration, so `simple=True` is implied, and uses the PyLk Cython
extensions for efficient writhe computation.

!!! note "Writhe equilibration requires compiled PyLk"
    See [Building PyLk Cython Extensions](../getting-started/installation.md#building-pylk-cython-extensions) for compilation instructions.

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `frame` | `-1` | Which stored frame to minimize (index into the frames array) |
| `exvol_rad` | `2.0` | Excluded-volume radius in nm — prevents base-pair overlap |
| `temperature` | `300` | Temperature in Kelvin for the Metropolis criterion |
| `simple` | `False` | Use simple (fixed-sweep) equilibration |
| `equilibrate_writhe` | `False` | Equilibrate writhe for circular DNA |
| `endpoints_fixed` | `False` | Keep the first and last base pairs fixed |
| `fixed` | `[]` | List of base-pair indices to keep fixed during minimization |
| `dump_every` | `5` | Save a snapshot every *n* MC sweeps |
| `plot` | `False` | Plot the energy trace during equilibration |

If no Monte Carlo move is accepted, the structure is returned unchanged and
`minimize()` warns.  This usually means the excluded volume is too large for
the shape, for example a circular structure whose ends do not meet.  Try a
smaller `exvol_rad`, or `0`.

## Energy Trace

After minimization, `dna.minimizer.out` holds the MC trace:

- `out["confs"]`: shape `(n_snapshots, n_bp, 4, 4)`, base-pair frames as
  homogeneous matrices (position in `[:, :, :3, 3]`, nm).  The first snapshot
  is the starting structure.
- `out["energies"]`: the energy trace in $k_B T$.  Full equilibration gives one
  row per 5 sweeps, whatever `dump_every` is: (sweep, energy, fitted decay).
  Simple equilibration gives one row per snapshot: (sweep, energy).

```python
dna.minimize(simple=True)
sweeps, energy = dna.minimizer.out["energies"].T
```

## Accessing the MC Trajectory

After minimization you can retrieve the full MC trajectory as an MDTraj
`Trajectory` object:

```python
dna.minimize()
traj = dna.get_MC_traj()
traj.save_pdb('mc_trajectory.pdb')
```

Each frame in the trajectory contains:

- **Argon atoms** at the base-pair center positions
- **Helium (dummy) atoms** offset along the major-groove vector

This encoding lets you visualize the MC sampling path and inspect how the
structure relaxes over the course of the simulation.

## Architecture

```mermaid
flowchart TD
    N["Nucleic"] -->|".minimize()"| M["Minimizer"]
    M -->|"copies frames"| MC["MC Run engine"]
    MC -->|"MC sweeps"| OUT["positions + triads"]
    OUT -->|"update"| N
    MC -->|"snapshots"| TRAJ["get_MC_traj() → MDTraj"]
    style N fill:#4051b5,color:#fff
    style M fill:#7c4dff,color:#fff
    style MC fill:#00897b,color:#fff
    style OUT fill:#00897b,color:#fff
    style TRAJ fill:#ff6d00,color:#fff
```

## See Also

- [API Reference — Minimizer](../api/minimizer.md)
- [User Guide — Building DNA](../guide/building.md) (includes minimization examples)
- [Concepts — Architecture](architecture.md) for how Minimizer fits into the overall pipeline
