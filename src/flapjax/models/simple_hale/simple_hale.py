from collections.abc import Sequence

from jax import Array
from jax import numpy as jnp

from flapjax.aero.data_structures import GridDiscretisation
from flapjax.aero.flowfields import ConstantFlowField, FlowField
from flapjax.aero.utils import add_control_surface, make_rectangular_grid
from flapjax.aero.uvlm import UVLM
from flapjax.algebra.array_utils import ArrayList
from flapjax.algebra.so3 import exp_so3
from flapjax.coupled import CoupledAeroelastic
from flapjax.structure import BeamStructure
from flapjax.structure.constraints import (
    HardConstraint,
    MultibodyHinge,
    SoftConstraint,
)
from flapjax.structure.data_structures import OptionalJacobians


def generate_simple_hale(
        sigma_wing: float = 1.5,
        sigma_fuselage: float = 10.0,
        sigma_tail: float = 100.0,
        flowfield: FlowField | None = None,
        half_model: bool = False,
        m_wing: int = 4,
        m_tail: int = 4,
        n_half_wing: int = 16,
        n_fuselage: int = 8,
        n_fin: int = 4,
        n_half_tail: int = 4,
        m_star: int = 20,
        alpha: Array | float = 0.0,
        roll: Array | float = 0.0,
        beta: Array | float = 0.0,
        flare_angle: Array | float | None = None,
        hinge_spring_stiffness: float = 0.0,
        hinge_damping: float = 0.0,
        dihedral_ang: Array | float = 20.0 / 180.0 * jnp.pi,
        gravity: Array | Sequence[float] | None = (0.0, 0.0, -9.81),
) -> CoupledAeroelastic:
    r"""
    Generate the simple HALE aircraft. Reference parameters are derived from the SHARPy case.
    :param sigma_wing: Stiffness multiplier for the wing structure.
    :param sigma_fuselage: Stiffness multiplier for the fuselage structure.
    :param sigma_tail: Stiffness multiplier for the tail structure.
    :param flowfield: FlowField object. If None, a fresh default ``ConstantFlowField`` is constructed.
    :param half_model: If True, build a right-half-span model only.
    :param m_wing: Number of chordwise aerodynamic panels for the wing.
    :param m_tail: Number of chordwise aerodynamic panels for the tail.
    :param n_half_wing: Number of spanwise panels for each wing.
    :param n_fuselage: Number of beam elements in the fuselage.
    :param n_fin: Number of height-wise panels in the tail fin.
    :param n_half_tail: Number of spanwise panels for each horizontal stabiliser half.
    :param m_star: Number of trailing wake panels.
    :param alpha: Reference angle of attack.
    :param roll: Reference roll angle.
    :param beta: Reference sideslip angle.
    :param flare_angle: If set, free-hinging wingtips will be used, where this sets the angle of the hinge axis relative
    to the wing plane. If None, no free-hinging wingtips are used.
    :param hinge_spring_stiffness: Rotational spring stiffness for the hinge joints (N·m/rad).
    :param hinge_damping: Rotational damping for the hinge joints (N·m·s/rad).
    :param dihedral_ang: Dihedral angle of the outer wing segment.
    :param gravity: Gravity vector in the global reference frame, or None to disable gravity.
    :return: HALE aircraft object.
    """
    if flowfield is None:
        flowfield = ConstantFlowField(
            rho=1.225,
            u_inf=jnp.array((10.0, 0.0, 0.0)),
            relative_motion=True,
        )

    if half_model and flare_angle is not None:
        raise ValueError("half_model is not supported together with flare_angle")

    # geometry
    c_wing: float = 1.0
    c_tail: float = 0.5
    b_tail: float = 2.5
    b_wing: float = 16.0
    l_fuselage: float = 10.0
    height_tail: float = 2.5
    elastic_axis_wing: float = 0.3
    elastic_axis_tail: float = 0.5
    dihedral_fraction: float = 0.25

    # structural properties
    m_payload: float = 50.0
    m_bar_wing: float = 0.75
    m_bar_tail: float = 0.3
    m_bar_fuselage: float = 0.2
    j_bar_wing: float = 0.075
    j_bar_tail: float = 0.08
    j_bar_fuselage: float = 0.08
    gj: float = 1e4
    ea: float = 1e7
    ga: float = 1e5
    eiy = 2e4  # out-of-plane
    eiz = 4e6  # in-plane

    # discretisation
    n_outer_wing: int = int(n_half_wing * dihedral_fraction)
    n_inner_wing: int = n_half_wing - n_outer_wing

    # other variables
    dt: float = c_wing / (m_wing * float(jnp.linalg.norm(flowfield.u_inf)))

    multibody: bool = flare_angle is not None

    # dihedral folds about the hinge's own axis (misaligned from pure x by the flare angle) so that the
    # reference geometry is consistent with the hinge; falls back to the pure chordwise axis if unhinged
    left_hinge_axis = (
        jnp.array((jnp.cos(flare_angle), -jnp.sin(flare_angle), 0.0))
        if flare_angle is not None
        else jnp.array((1.0, 0.0, 0.0))
    )

    # useful reference coordinates
    left_wing_junction_coord = jnp.array((0.0, (1.0 - dihedral_fraction) * b_wing, 0.0))
    left_wing_tip_coord = left_wing_junction_coord + exp_so3(
        left_hinge_axis * dihedral_ang
    ) @ jnp.array((0.0, dihedral_fraction * b_wing, 0.0))
    tail_base_coord = jnp.array((l_fuselage, 0.0, 0.0))
    tail_root_coord = jnp.array((l_fuselage, 0.0, height_tail))
    left_tail_tip_coord = tail_root_coord + jnp.array((0.0, b_tail, 0.0))

    # create beam coordinates
    left_wing_coords: Array = jnp.zeros((n_half_wing + 1, 3))  # includes zero node
    left_wing_coords = left_wing_coords.at[
        : n_inner_wing + 1, :
    ].set(  # inner straight wing
        jnp.outer(jnp.linspace(0.0, 1.0, n_inner_wing + 1), left_wing_junction_coord)
    )
    left_wing_coords = left_wing_coords.at[n_inner_wing:, :].set(  # add outer dihedral
        jnp.outer(
            jnp.linspace(0.0, 1.0, n_outer_wing + 1),
            left_wing_tip_coord - left_wing_junction_coord,
        )
        + left_wing_junction_coord[None, :]
    )

    right_wing_coords: Array = left_wing_coords[1:, :].at[:, 1].mul(-1.0)  # mirror wing

    fuselage_coords: Array = jnp.outer(
        jnp.linspace(0.0, 1.0, n_fuselage + 1)[1:], tail_base_coord
    )

    fin_coords: Array = tail_base_coord[None, :] + jnp.outer(
        jnp.linspace(0.0, 1.0, n_fin + 1)[1:], (tail_root_coord - tail_base_coord)
    )

    left_tail_coords: Array = tail_root_coord[None, :] + jnp.outer(
        jnp.linspace(0.0, 1.0, n_half_tail + 1)[1:],
        (left_tail_tip_coord - tail_root_coord),
    )

    right_tail_coords: Array = left_tail_coords[...].at[:, 1].mul(-1.0)  # mirror tail

    # index of components in full coordinates
    if half_model:
        coords = jnp.concatenate(
            (
                left_wing_coords[0:1],  # root node only
                right_wing_coords,
                fuselage_coords,
                fin_coords,
                right_tail_coords,
            )
        )

        left_wing_coord_index = None
        right_wing_coord_index = jnp.arange(n_half_wing + 1)  # root + right wing
        fuselage_coord_index = jnp.array(
            (0, *jnp.arange(n_fuselage) + right_wing_coord_index[-1] + 1)
        )
        fin_coord_index = jnp.arange(n_fin + 1) + fuselage_coord_index[-1]
        left_tail_coord_index = None
        right_tail_coord_index = jnp.arange(n_half_tail + 1) + fin_coord_index[-1]

        conn_right_wing = jnp.stack(
            (right_wing_coord_index[:-1], right_wing_coord_index[1:]), axis=1
        )
        conn_fuselage = jnp.stack(
            (fuselage_coord_index[:-1], fuselage_coord_index[1:]), axis=1
        )
        conn_fin = jnp.stack((fin_coord_index[:-1], fin_coord_index[1:]), axis=1)
        conn_right_tail = jnp.stack(
            (right_tail_coord_index[:-1], right_tail_coord_index[1:]), axis=1
        )
        conn = jnp.concatenate(
            (conn_right_wing, conn_fuselage, conn_fin, conn_right_tail), axis=0
        )
    else:
        coords = jnp.concatenate(
            (
                left_wing_coords,
                right_wing_coords,
                fuselage_coords,
                fin_coords,
                left_tail_coords,
                right_tail_coords,
            )
        )

        left_wing_coord_index = jnp.arange(n_half_wing + 1)
        right_wing_coord_index = jnp.array(
            (0, *jnp.arange(n_half_wing) + left_wing_coord_index[-1] + 1)
        )
        fuselage_coord_index = jnp.array(
            (0, *jnp.arange(n_fuselage) + right_wing_coord_index[-1] + 1)
        )
        fin_coord_index = jnp.arange(n_fin + 1) + fuselage_coord_index[-1]
        left_tail_coord_index = jnp.arange(n_half_tail + 1) + fin_coord_index[-1]
        right_tail_coord_index = jnp.array(
            (fin_coord_index[-1], *(jnp.arange(n_fin) + left_tail_coord_index[-1] + 1))
        )

        conn_left_wing = jnp.stack(
            (left_wing_coord_index[:-1], left_wing_coord_index[1:]), axis=1
        )
        conn_right_wing = jnp.stack(
            (right_wing_coord_index[:-1], right_wing_coord_index[1:]), axis=1
        )
        conn_fuselage = jnp.stack(
            (fuselage_coord_index[:-1], fuselage_coord_index[1:]), axis=1
        )
        conn_fin = jnp.stack((fin_coord_index[:-1], fin_coord_index[1:]), axis=1)
        conn_left_tail = jnp.stack(
            (left_tail_coord_index[:-1], left_tail_coord_index[1:]), axis=1
        )
        conn_right_tail = jnp.stack(
            (right_tail_coord_index[:-1], right_tail_coord_index[1:]), axis=1
        )
        conn = jnp.concatenate(
            (
                conn_left_wing,
                conn_right_wing,
                conn_fuselage,
                conn_fin,
                conn_left_tail,
                conn_right_tail,
            ),
            axis=0,
        )

    # mass and stiffness matrices
    m_cs_wing = jnp.diag(
        jnp.array(
            (
                m_bar_wing,
                m_bar_wing,
                m_bar_wing,
                j_bar_wing,
                0.5 * j_bar_wing,
                0.5 * j_bar_wing,
            )
        )
    )
    m_cs_fuselage = jnp.diag(
        jnp.array(
            (
                m_bar_fuselage,
                m_bar_fuselage,
                m_bar_fuselage,
                j_bar_fuselage,
                0.5 * j_bar_fuselage,
                0.5 * j_bar_fuselage,
            )
        )
    )
    m_cs_tail = jnp.diag(
        jnp.array(
            (
                m_bar_tail,
                m_bar_tail,
                m_bar_tail,
                j_bar_tail,
                0.5 * j_bar_tail,
                0.5 * j_bar_tail,
            )
        )
    )

    sigma_fuselage_total = sigma_wing * sigma_fuselage
    sigma_tail_total = sigma_wing * sigma_tail
    k_cs_wing = sigma_wing * jnp.diag(jnp.array((ea, ga, ga, gj, eiy, eiz)))
    k_cs_fuselage = sigma_fuselage_total * jnp.diag(
        jnp.array((ea, ga, ga, gj, eiz, eiz))
    )
    k_cs_tail = sigma_tail_total * jnp.diag(jnp.array((ea, ga, ga, gj, eiz, eiz)))
    m_lump = (
        jnp.zeros((6, 6))
        .at[:3, :3]
        .set(jnp.diag(jnp.array((m_payload, m_payload, m_payload))))
    )[None, :]

    if half_model:
        m_lump = 0.5 * m_lump

        elem_type_index_k = jnp.concatenate(
            (
                jnp.zeros(n_half_wing, dtype=int),  # wing -> k type 0
                jnp.full(n_fuselage, 1, dtype=int),  # fuselage -> k type 1
                jnp.full(n_fin, 2, dtype=int),  # fin -> k type 2, same as tail
                jnp.full(n_half_tail, 2, dtype=int),  # tail -> k type 2
            )
        )
        elem_type_index_m = jnp.concatenate(
            (
                jnp.zeros(n_half_wing, dtype=int),  # wing -> m type 0
                jnp.full(n_fuselage, 1, dtype=int),  # fuselage -> m type 1 (halved)
                jnp.full(n_fin, 3, dtype=int),  # fin -> m type 3 (new, halved-tail)
                jnp.full(n_half_tail, 2, dtype=int),  # tail -> m type 2 (unhalved)
            )
        )

        y_vectors = jnp.concatenate(
            (
                jnp.broadcast_to(jnp.array((1.0, 0.0, 0.0)), (n_half_wing, 3)),
                jnp.broadcast_to(jnp.array((0.0, 1.0, 0.0)), (n_fuselage, 3)),
                jnp.broadcast_to(jnp.array((0.0, 1.0, 0.0)), (n_fin, 3)),
                jnp.broadcast_to(jnp.array((1.0, 0.0, 0.0)), (n_half_tail, 3)),
            ),
            axis=0,
        )
    else:
        # index of 0 for wing, 1 for fuselage and 2 for tail, shared between k_cs and m_cs
        elem_type_index_k = elem_type_index_m = jnp.concatenate(
            (
                jnp.zeros(2 * n_half_wing, dtype=int),
                jnp.full(n_fuselage, 1, dtype=int),
                jnp.full(n_fin + 2 * n_half_tail, 2, dtype=int),
            )
        )

        # columns are the y vector for the wing, fuselage and tails
        y_vectors = jnp.concatenate(
            (
                jnp.broadcast_to(jnp.array((1.0, 0.0, 0.0)), (2 * n_half_wing, 3)),
                jnp.broadcast_to(jnp.array((0.0, 1.0, 0.0)), (n_fuselage, 3)),
                jnp.broadcast_to(jnp.array((0.0, 1.0, 0.0)), (n_fin, 3)),
                jnp.broadcast_to(jnp.array((1.0, 0.0, 0.0)), (2 * n_half_tail, 3)),
            ),
            axis=0,
        )

    # multibody constraints for free-hinging wingtips
    constraints: dict[str, SoftConstraint | HardConstraint] | None
    if multibody:
        # the wingtip hinges need both wings, so the half model cannot carry them
        assert left_wing_coord_index is not None, "multibody requires the full model"

        # add hinges at the wingtip base
        left_hinge: SoftConstraint | HardConstraint = MultibodyHinge(
            node_i=int(left_wing_coord_index[n_inner_wing]),
            axis=left_hinge_axis,
            spring_stiffness=hinge_spring_stiffness,
            damping=hinge_damping,
        )
        right_hinge: SoftConstraint | HardConstraint = MultibodyHinge(
            node_i=int(right_wing_coord_index[n_inner_wing]),
            axis=left_hinge_axis * jnp.array((1.0, -1.0, 1.0)),
            spring_stiffness=hinge_spring_stiffness,
            damping=hinge_damping,
        )
        constraints = {"left_hinge": left_hinge, "right_hinge": right_hinge}
    else:
        constraints = None

    structure = BeamStructure(
        num_nodes=coords.shape[0],
        connectivity=conn,
        y_vector=y_vectors,
        m_cs_index=elem_type_index_m,
        k_cs_index=elem_type_index_k,
        m_lumped_index=jnp.array(0, dtype=int),
        thrust_nodes={"thrust": 0},
        thrust_direction={"thrust": jnp.array((-1.0, 0.0, 0.0))},
        relaxation_factor=0.7,
        spectral_radius=0.5,
        constraints=constraints,
        gravity=gravity,
        optional_jacobians=OptionalJacobians(
            d_f_ext_dead_d_n=multibody,
            d_f_grav_d_n=multibody,
        )
        if multibody
        else None,
    )

    # aerodynamic_grids
    # wing
    wing_x0 = make_rectangular_grid(
        m=m_wing,
        n=(n_half_wing if half_model else 2 * n_half_wing),
        chord=c_wing,
        ea=elastic_axis_wing,
    )

    # add aerodynamic changes for flare angle
    if flare_angle is not None:
        idx_hinge = n_outer_wing
        hinge_strip = wing_x0[:, idx_hinge, :]

        delta_hinge = jnp.tan(flare_angle) * hinge_strip[:, 0]

        left_hinge_strip = hinge_strip.at[:, 1].set(-delta_hinge)
        right_hinge_strip = hinge_strip.at[:, 1].set(delta_hinge)

        wing_x0 = wing_x0.at[:, idx_hinge, :].set(left_hinge_strip)
        wing_x0 = wing_x0.at[:, -idx_hinge - 1, :].set(right_hinge_strip)

    if half_model:
        # right wing only, starting from the shared root node -- no left-wing prefix needed
        wing_mapping = right_wing_coord_index
        wing_grid_shape = GridDiscretisation(m=m_wing, n=n_half_wing, m_star=m_star)

        tail_x0 = make_rectangular_grid(
            m=m_tail, n=n_half_tail, chord=c_tail, ea=elastic_axis_tail
        )
        tail_mapping = right_tail_coord_index
        tail_grid_shape = GridDiscretisation(m=m_tail, n=n_half_tail, m_star=m_star)

        grid_shapes = (wing_grid_shape, tail_grid_shape)
        dof_mapping = (wing_mapping, tail_mapping)
        zeta_b0 = [wing_x0, tail_x0]
    else:
        assert (
                left_wing_coord_index is not None and left_tail_coord_index is not None
        ), "the full model must have left-hand coordinate indices"

        wing_mapping = jnp.concatenate(
            (left_wing_coord_index[::-1], right_wing_coord_index[1:])
        )
        wing_grid_shape = GridDiscretisation(m=m_wing, n=2 * n_half_wing, m_star=m_star)

        fin_x0 = make_rectangular_grid(
            m=m_tail, n=n_fin, chord=c_tail, ea=elastic_axis_tail
        )
        fin_mapping = fin_coord_index
        fin_grid_shape = GridDiscretisation(m=m_tail, n=n_fin, m_star=m_star)

        tail_x0 = make_rectangular_grid(
            m=m_tail, n=2 * n_half_tail, chord=c_tail, ea=elastic_axis_tail
        )
        tail_mapping = jnp.concatenate(
            (left_tail_coord_index[::-1], right_tail_coord_index[1:])
        )
        tail_grid_shape = GridDiscretisation(m=m_tail, n=2 * n_half_tail, m_star=m_star)

        grid_shapes = (wing_grid_shape, fin_grid_shape, tail_grid_shape)
        dof_mapping = (wing_mapping, fin_mapping, tail_mapping)
        zeta_b0 = [wing_x0, fin_x0, tail_x0]

    # control surface spanwise extents
    n_left_aileron_grid = n_outer_wing + 1
    n_right_aileron_grid = n_outer_wing + 1

    # control surface chordwise extents
    elevator_m_slice = slice(0, None)
    rudder_m_slice = slice(m_tail - 1, None)
    aileron_m_slice = slice(int(0.75 * m_wing), None)

    fin_grid_rotation = exp_so3(jnp.array((jnp.pi / 2, 0.0, 0.0)))

    def aero_grid_func(
            x0: ArrayList,
            *,
            left_aileron: Array,
            right_aileron: Array,
            elevator: Array,
            rudder: Array,
    ) -> ArrayList:
        if half_model:
            del left_aileron, rudder
            wing_grid = add_control_surface(
                grid=x0[0],
                angle=right_aileron,
                m_slice=aileron_m_slice,
                n_slice=slice(-n_right_aileron_grid, None),
            )
            tail_grid = add_control_surface(
                grid=x0[1],
                angle=elevator,
                m_slice=elevator_m_slice,
                n_slice=slice(None),
            )
            return ArrayList([wing_grid, tail_grid])

        wing_grid = add_control_surface(
            grid=x0[0],
            angle=left_aileron,
            m_slice=aileron_m_slice,
            n_slice=slice(0, n_left_aileron_grid),
        )
        wing_grid = add_control_surface(
            grid=wing_grid,
            angle=right_aileron,
            m_slice=aileron_m_slice,
            n_slice=slice(-n_right_aileron_grid, None),
        )
        fin_grid = add_control_surface(
            grid=x0[1],
            angle=rudder,
            m_slice=rudder_m_slice,
            n_slice=slice(None),
        )
        fin_grid = jnp.einsum("ij,mnj->mni", fin_grid_rotation, fin_grid)
        tail_grid = add_control_surface(
            grid=x0[2],
            angle=elevator,
            m_slice=elevator_m_slice,
            n_slice=slice(None),
        )

        shared_edge = 0.5 * (fin_grid[:, -1, :] + tail_grid[:, n_half_tail, :])
        fin_grid = fin_grid.at[:, -1, :].set(shared_edge)
        tail_grid = tail_grid.at[:, n_half_tail, :].set(shared_edge)

        return ArrayList([wing_grid, fin_grid, tail_grid])

    aero = UVLM(
        grid_shapes=grid_shapes,
        dof_mapping=dof_mapping,
        grid_func=aero_grid_func,  # type: ignore
        gamma_dot_relaxation=0.5,
        mirror_point=jnp.zeros(3) if half_model else None,
        mirror_normal=jnp.array((0.0, 1.0, 0.0)) if half_model else None,
    )
    wing = CoupledAeroelastic(aero=aero, structure=structure)
    wing.set_design_variables(
        coords=coords,
        k_cs=jnp.stack([k_cs_wing, k_cs_fuselage, k_cs_tail], axis=0),
        m_cs=(
            jnp.stack(
                [m_cs_wing, 0.5 * m_cs_fuselage, m_cs_tail, 0.5 * m_cs_tail], axis=0
            )
            if half_model
            else jnp.stack([m_cs_wing, m_cs_fuselage, m_cs_tail], axis=0)
        ),
        m_lumped=m_lump,
        dt=dt,
        flowfield=flowfield,
        delta_w=None,
        zeta_b0=zeta_b0,
        thrust_reference={"thrust": jnp.zeros(())},
        cs_angles_reference={
            "left_aileron": jnp.zeros(()),
            "right_aileron": jnp.zeros(()),
            "elevator": jnp.zeros(()),
            "rudder": jnp.zeros(()),
        },
        orientation_euler=jnp.array((roll, alpha, beta)),
    )

    return wing
