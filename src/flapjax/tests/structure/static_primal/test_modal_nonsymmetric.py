from jax import numpy as jnp

from flapjax.structure import BeamStructure


class TestModalNonsymmetric:
    r"""
    Modal analysis of a cantilever beam loaded by a dead tip force. The resulting tangent
    stiffness is non-symmetric.
    """

    length = jnp.array(2.0)
    n_nodes = 30
    n_elem = n_nodes - 1
    conn = jnp.zeros((n_elem, 2), dtype=int)
    conn = conn.at[:, 0].set(jnp.arange(n_elem))
    conn = conn.at[:, 1].set(jnp.arange(1, n_elem + 1))

    coords = jnp.zeros((n_nodes, 3)).at[:, 0].set(jnp.linspace(0, length, n_nodes))
    y_vect = jnp.zeros((n_elem, 3)).at[:, 1].set(1.0)
    struct = BeamStructure(num_nodes=n_nodes, connectivity=conn, y_vector=y_vect)

    ea, ga, gj, eiy, eiz = 1e5, 1e5, 1e3, 1e3, 1e2
    m_bar, j_bar = 1.0, 1e-4
    k_cs = jnp.diag(jnp.array((ea, ga, ga, gj, eiy, eiz)))

    m_cs = jnp.zeros((6, 6))
    m_cs = m_cs.at[:3, :3].set(m_bar * jnp.eye(3))
    m_cs = m_cs.at[3:, 3:].set(j_bar * jnp.eye(3))

    struct.set_design_variables(coords=coords, k_cs=k_cs, m_cs=m_cs)

    @classmethod
    def test_biorthogonal_modes_decouple_reduced_system(cls):
        tip_force = jnp.zeros((cls.n_nodes, 6)).at[-1, 2].set(5.0)
        case = cls.struct.static_solve(
            prescribed_dofs=tuple(range(6)), f_ext_dead=tip_force
        )

        n_modes = 10
        freqs, _, modes_r, modes_l, m_nodal, k_nodal = cls.struct.base_modal(
            case=case, remove_complex_conjugate=True, n_modes=n_modes
        )

        m_modal = modes_l @ m_nodal @ modes_r.T
        k_modal = modes_l @ k_nodal @ modes_r.T

        off_m = m_modal - jnp.diag(jnp.diag(m_modal))
        off_k = k_modal - jnp.diag(jnp.diag(k_modal))

        assert jnp.max(jnp.abs(off_m)) < 1e-6, (
            "Bi-orthogonal basis should decouple M_modal (phi_L^T M phi_R off-diagonal "
            f"max {jnp.max(jnp.abs(off_m))})"
        )
        assert jnp.max(jnp.abs(off_k)) / jnp.max(jnp.abs(jnp.diag(k_modal))) < 1e-6, (
            "Bi-orthogonal basis should decouple K_modal (phi_L^T K phi_R relative "
            f"off-diagonal max {jnp.max(jnp.abs(off_k)) / jnp.max(jnp.abs(jnp.diag(k_modal)))})"
        )

        recovered_freq_hz = jnp.sqrt(jnp.abs(jnp.diag(k_modal) / jnp.diag(m_modal))) / (
                2.0 * jnp.pi
        )
        assert jnp.allclose(recovered_freq_hz, freqs, rtol=1e-3), (
            "Diagonal of the reduced system should reproduce the reported frequencies, got "
            f"{recovered_freq_hz} vs {freqs}"
        )
