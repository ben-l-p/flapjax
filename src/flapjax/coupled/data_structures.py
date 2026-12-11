from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self, cast

from jax import Array
from jax import numpy as jnp

from flapjax.aero.data_structures import AeroCase
from flapjax.aero.gradients.data_structures import AeroDesignVariables
from flapjax.algebra.array_utils import ArrayList
from flapjax.coupled.gradients.data_structures import AeroelasticGradsToCompute
from flapjax.structure.data_structures import (
    AeroelasticCase,
    AeroelasticFullStates,
    AeroelasticMinimalStates,
    StructureCase,
)
from flapjax.structure.gradients.data_structures import StructureDesignVariables
from flapjax.utils.data_structures import DesignVariableEntries, DesignVariables
from flapjax.utils.utils import make_pytree

if TYPE_CHECKING:
    from flapjax.coupled.coupled import BaseCoupledAeroelastic

# re-export for API stability
__all__ = [
    "AeroelasticCase",
    "AeroelasticDesignVariables",
    "AeroelasticFullStates",
    "AeroelasticMinimalStates",
]


@make_pytree
class AeroelasticDesignVariables(DesignVariables):
    _static: ClassVar[tuple[str, ...]] = ("shapes", "n_x")

    def __init__(
            self,
            structure_dv: StructureDesignVariables,
            aero_dv: AeroDesignVariables,
    ):
        super().__init__()
        self.structure: StructureDesignVariables = structure_dv
        self.aero: AeroDesignVariables = aero_dv

        self.shapes = self.get_shapes()
        self.mapping, self.n_x = self.make_index_mapping()

    def to_dict(self) -> DesignVariableEntries:
        return {
            **(self.structure.to_dict() if self.structure is not None else {}),
            **(self.aero.to_dict() if self.aero is not None else {}),
        }

    def split_adjoint(
            self,
            d_f_d_x: DesignVariableEntries,
            f_shape: tuple[int, ...],
    ) -> AeroelasticDesignVariables:
        struct_dv = StructureDesignVariables(
            **{k: v for k, v in d_f_d_x.items() if k in self.structure.to_dict()},
            f_shape=f_shape,
        )
        aero_dv = AeroDesignVariables(
            **{k: v for k, v in d_f_d_x.items() if k in self.aero.to_dict()},
            f_shape=f_shape,
        )
        return AeroelasticDesignVariables(structure_dv=struct_dv, aero_dv=aero_dv)

    def premultiply_adj(self, adj: Array) -> AeroelasticDesignVariables:
        return AeroelasticDesignVariables(
            structure_dv=self.structure.premultiply_adj(adj),
            aero_dv=self.aero.premultiply_adj(adj),
        )

    def __iadd__(self, other: AeroelasticDesignVariables) -> Self:
        self.structure += other.structure
        self.aero += other.aero
        return self

    @staticmethod
    def zeros(
            system: BaseCoupledAeroelastic,
            case: AeroelasticCase,
            grads_to_compute: AeroelasticGradsToCompute | None,
            j_shape: tuple[int, ...],
    ) -> AeroelasticDesignVariables:
        return AeroelasticDesignVariables(
            structure_dv=StructureDesignVariables(
                x0=jnp.zeros((*j_shape, *system.structure.x0.shape))
                if grads_to_compute is None or grads_to_compute.structure.x0
                else None,
                orientation_euler=jnp.zeros((*j_shape, 3))
                if grads_to_compute is None
                   or grads_to_compute.structure.orientation_euler
                else None,
                k_cs=jnp.zeros((*j_shape, *system.structure.k_cs.shape))
                if grads_to_compute is None or grads_to_compute.structure.k_cs
                else None,
                m_cs=jnp.zeros((*j_shape, *system.structure.m_cs.shape))
                if grads_to_compute is None or grads_to_compute.structure.m_cs
                else None,
                m_lumped=jnp.zeros((*j_shape, *system.structure.m_lumped.shape))
                if system.structure.use_lumped_mass
                   and (grads_to_compute is None or grads_to_compute.structure.m_lumped)
                else None,
                f_ext_dead=jnp.zeros((*j_shape, *case.structure.f_ext_dead.shape))
                if case.structure.f_ext_dead is not None
                   and (grads_to_compute is None or grads_to_compute.structure.f_ext_dead)
                else None,
                f_ext_follower=jnp.zeros(
                    (*j_shape, *case.structure.f_ext_follower.shape)
                )
                if case.structure.f_ext_follower is not None
                   and (
                           grads_to_compute is None
                           or grads_to_compute.structure.f_ext_follower
                   )
                else None,
                thrust_t={
                    k: jnp.zeros((*j_shape, *v.shape))
                    for k, v in case.structure.thrust.items()
                }
                if grads_to_compute is None or grads_to_compute.structure.thrust_t
                else None,
                f_shape=j_shape,
            ),
            aero_dv=AeroDesignVariables(
                zeta_b0=ArrayList(
                    [jnp.zeros((*j_shape, *arr.shape)) for arr in system.aero.zeta_b0]
                )
                if (grads_to_compute is None or grads_to_compute.aero.zeta_b0)
                else None,
                flowfield={
                    k: jnp.zeros((*j_shape, *v.shape))
                    for k, v in system.aero.flowfield.to_design_variables().items()
                }
                if (grads_to_compute is None or grads_to_compute.aero.flowfield)
                else None,
                cs_ang_t={
                    k: jnp.zeros((*j_shape, *v.shape))
                    for k, v in case.aero.cs_ang.items()
                }
                if (grads_to_compute is None or grads_to_compute.aero.cs_ang_t)
                else None,
                cs_vel_t={
                    k: jnp.zeros((*j_shape, *v.shape))
                    for k, v in case.aero.cs_vel.items()
                }
                if (grads_to_compute is None or grads_to_compute.aero.cs_vel_t)
                else None,
                f_shape=j_shape,
            ),
        )

    @classmethod
    def concatenate(cls, *dvs: DesignVariables) -> Self:
        ae_dvs = cast(tuple[AeroelasticDesignVariables, ...], dvs)
        aero_dv = AeroDesignVariables.concatenate(*[dv.aero for dv in ae_dvs])
        structure_dv = StructureDesignVariables.concatenate(
            *[dv.structure for dv in ae_dvs]
        )
        return cls(aero_dv=aero_dv, structure_dv=structure_dv)

    def plot(
            self,
            case: AeroelasticCase,
            i_ts: int | None,
            directory: os.PathLike | str,
    ) -> Sequence[Path]:
        paths = []

        if case.is_batched:
            if i_ts is None:
                raise ValueError("Time step index must be specified")
            struct_snapshot: StructureCase = case.structure[i_ts]
            aero_snapshot: AeroCase = case.aero[i_ts]
        else:
            struct_snapshot = case.structure
            aero_snapshot = case.aero

        if self.structure is not None:
            paths.append(
                self.structure.plot(
                    case=struct_snapshot, directory=directory, n_interp=0
                )
            )
        if self.aero is not None:
            rmat_nodal = ArrayList(
                [struct_snapshot.hg[mp, :3, :3] for mp in case.aero.dof_mapping]
            )
            paths.extend(
                self.aero.plot(
                    aero_snapshot, directory=directory, rmat_nodal=rmat_nodal
                )
            )
        return paths
