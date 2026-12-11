# FLAPJAX — FLexible Adjoint-enabled Panel code in JAX

*nonlinear · differentiable · adjoint-enabled*

![Tests](https://github.com/ben-l-p/flapjax/actions/workflows/python_package.yml/badge.svg)
[![cov](https://ben-l-p.github.io/flapjax/badges/coverage.svg)](https://github.com/ben-l-p/flapjax/actions)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://ben-l-p.github.io/flapjax/)
[![PyPI](https://img.shields.io/pypi/v/flapjax)](https://pypi.org/project/flapjax/)
![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/ben-l-p/flapjax/main/pyproject.toml)

FLAPJAX is a differentiable nonlinear aeroelastic analysis framework which couples a nonlinear structural model with
unsteady vortex lattice method (UVLM) aerodynamics. This allows for a range of structural, aerodynamic and coupled
analyses, with gradients available using the adjoint method. The full codebase is implemented in JAX, which allows for
efficient automatic differentiation, GPU acceleration and multi-case parallelisation.

Full documentation, including tutorials, API reference and theory, is available at
[ben-l-p.github.io/flapjax](https://ben-l-p.github.io/flapjax/).

## Capabilities

**Analysis**

- **Static** — nonlinear static equilibrium of the coupled system with `static_solve()`, and `trim()` for free-flying
  aircraft, solving for thrust, control-surface deflections and free hinge angles.
- **Dynamic** — time-domain response to gusts, control-surface inputs and prescribed manoeuvres using `dynamic_solve()`
  for clamped or free-flying configurations.
- **Linear** — linearisation of the aeroelastic system about a deformed equilibrium using `linearise()`. Postprocessed
  to obtain aeroelastic modes and their stability (for flutter and flight dynamics stability problems) with `modal()`,
  and gust frequency response using `frf()`.

**Adjoint gradients**

- `static_adjoint()` and `dynamic_adjoint()` for sensitivities of static and time-domain quantities of interest, such as
  the peak wing root bending moment during a gust encounter.
- `stability_adjoint()` and `gust_frf_adjoint()` for sensitivities of aeroelastic eigenvalues and frequency response
  functions.
- `trim_sensitivity` and `initial_state_sensitivity` to chain the trim solution and initial condition sensitivity into
  the above.

**Modelling**

- Geometrically exact nonlinear beam formulated on the Special Euclidian SE(3) group. Supports multibody constraints
  (`MultibodyHinge`, `GroundedHinge`) for hinged wingtips and jointed structures.
- UVLM with multiple lifting surfaces, mirror symmetry planes, variable wake discretisation, control-surface
  deflection, and optional airfoil polar corrections.

**Implementation**

- Modular Python implementation to allow for flexible workflows.
- JIT compilation, allowing for batching multiple cases. Execution on CPU or GPU.
- Solution export to ParaView files (`.vtu` / `.pvd`) for visualisation.

## Installation

### Github

For the latest version from git, clone the repository and install with pip:

```bash
git clone https://github.com/ben-l-p/flapjax/
cd flapjax
pip install .
```

### PyPI

Two PyPI distributions are provided:

| Package        | Contents                                  |
|----------------|-------------------------------------------|
| `flapjax`      | Library only                              |
| `flapjax-full` | Library + test suite + tutorial notebooks |

Install one distribution, as both provide the same `flapjax` import path.

```bash
pip install flapjax        # minimal
pip install flapjax-full   # includes tests and tutorial notebooks
```

## Quickstart

Example case for a cantilever wing subject to a one-minus-cosine discrete gust. The wing is first solved for its static
aeroelastic equilibrium, and that deformed state is then used as the initial condition for the time-domain gust
encounter.

```python
import jax.numpy as jnp

from flapjax.aero.data_structures import GridDiscretisation
from flapjax.aero.flowfields import OneMinusCosineFlowField
from flapjax.aero.utils import make_rectangular_grid
from flapjax.aero.uvlm import UVLM
from flapjax.coupled import CoupledAeroelastic
from flapjax.structure import BeamStructure

m, n, m_star = 8, 16, 20  # chordwise, spanwise and wake panel counts
c_ref, b_ref = 1.0, 6.0  # chord and semi-span, m
u_inf = jnp.array((20.0, 0.0, 2.0))  # freestream velocity, m/s
dt = c_ref / (m * jnp.linalg.norm(u_inf))  # time step length

# structural model; a uniform beam running along the span
conn = jnp.stack((jnp.arange(n), jnp.arange(1, n + 1)), axis=1)
beam = BeamStructure(
    num_nodes=n + 1, connectivity=conn, y_vector=jnp.array((0.0, 0.0, 1.0))
)

# aerodynamic model; a single rectangular surface, with aerodynamic symmetry about the root
uvlm = UVLM(
    grid_shapes=[GridDiscretisation(m=m, n=n, m_star=m_star)],
    dof_mapping=jnp.arange(n + 1),  # strip 0 maps to beam node 0, strip 1 to node 1, etc. 
    mirror_point=jnp.zeros(3),  # mirror point (the root) is the origin
    mirror_normal=jnp.array((0.0, 1.0, 0.0)),  # mirror in the y-direction
)

# couple the beam and aerodynamics into a single object
wing = CoupledAeroelastic(beam, uvlm)

# set the design variables that describe the system
wing.set_design_variables(
    coords=jnp.zeros((n + 1, 3)).at[:, 1].set(jnp.linspace(0.0, b_ref, n + 1)),  # beam coordinates
    k_cs=jnp.diag(jnp.array((1e7, 1e7, 1e7, 1e5, 1e7, 2e4))),  # cross-sectional stiffness
    m_cs=jnp.diag(jnp.full(6, 10.0)),  # cross-sectional mass
    m_lumped=None,  # no lumped masses
    dt=dt,
    flowfield=OneMinusCosineFlowField(  # flowfield object describes the freestrewam
        u_inf=u_inf,
        rho=1.225,  # freestream density
        relative_motion=True,  # relative motion True means the gust moves (False freezes it in place)
        gust_length=20.0,
        gust_amplitude=4.0,
        gust_x0=jnp.array((-25.0, 0.0, 0.0)),  # gust starts 25 m upstream of the wing
    ),
    delta_w=None,
    zeta_b0=make_rectangular_grid(m, n, c_ref, ea=0.2),  # elastic axis at 20% chord
)

# static aeroelastic equilibrium
# we clamp the wing by eliminating the six root degrees of freedom (degrees of freedom are in increasing node order)
static_sol = wing.static_solve(prescribed_dofs=jnp.arange(6))

# fly the deformed wing through the gust for 400 timesteps
gust_sol = wing.dynamic_solve(
    init_case=static_sol, prescribed_dofs=jnp.arange(6), n_tstep=400
)

# extract the wing root bending moment (element load) from the solution object
wrbm = gust_sol.structure.f_elem[:, 0, 5]
print(f"peak wing root bending moment: {float(jnp.max(jnp.abs(wrbm))):.1f} Nm")

gust_sol.plot("./gust_outputs")  # write .vtu/.pvd files for ParaView
```

## Testing

An extensive suite of over 300 tests is included to verify the correctness of the code. This checks the numerics, and
takes over 40 minutes to run on an M2 MacBook Air. Tests can be run with pytest, either against a `flapjax-full`
install (`pytest --pyargs flapjax`) or from a repository clone (`uv run pytest`).
