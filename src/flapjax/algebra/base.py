from __future__ import annotations

from collections.abc import Callable, Sequence
from math import factorial
from typing import Any, Literal

import jax
from jax import Array, jacfwd, jacrev
from jax import numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.lax import cond
from jax.scipy.special import bernoulli

from flapjax.utils.constants import BASE_SUMMATION_ORDER

ADMode = Literal["reverse", "forward"]

type JacOptions = dict[str, Callable[[dict[str, Any]], Array] | None]


def matrix2(mat: Array) -> Array:
    r"""
    Computes the square of a matrix.
    :param mat: Matrix, ``(n, n)``.
    :return: Matrix squared, ``(n, n)``.
    """
    return mat @ mat


def clip_to_pi(val: float | Array):
    r"""
    Clips an angle value to be within `[-pi, pi]`.
    :param val: Scalar to bound.
    :return: Bounded scalar within `[-pi, pi]`.
    """
    return jnp.arctan2(jnp.sin(val), jnp.cos(val))


def chi(rmat: Array) -> Array:
    r"""
    Converts a 3x3 rotation matrix to a 6x6 matrix used in spatial transformations.
    :param rmat: Rotation matrix, ``(a, b)``.
    :return: Block matrix with diagonal rotation matrices, ``(2a, 2b)``.
    """
    return jnp.block([[rmat, jnp.zeros_like(rmat)], [jnp.zeros_like(rmat), rmat]])


def finite_difference(
        i_: int, data: Array, delta: Array, axis: int, order: int = 1
) -> Array:
    r"""
    Compute the finite difference of the data at a given time step. This assumes that ``data[:i_+1]`` is available.
    :param i_: Index of derivative to obtain.
    :param data: Data to compute the finite difference on, (...).
    :param delta: Small perturbation value for finite difference, which divides the difference.
    :param axis: Axis along which to compute the finite difference.
    :param order: Order of the finite difference (1 or 2).
    :return: Finite difference of the data at the specified time step.
    """

    if order not in (0, 1, 2):
        raise ValueError("Order must be 0, 1, or 2.")

    def _slice_order(shift_: int) -> tuple[slice | int, ...]:
        sl: list[slice | int] = [slice(None)] * data.ndim
        sl[axis] = i_ - shift_
        return tuple(sl)

    def _order0() -> Array:
        return jnp.zeros([n for i, n in enumerate(data.shape) if i != axis])

    def _order1() -> Array:
        return (data[_slice_order(0)] - data[_slice_order(1)]) / delta

    def _order2() -> Array:
        return (
                3.0 * data[_slice_order(0)]
                - 4.0 * data[_slice_order(1)]
                + data[_slice_order(2)]
        ) / (2.0 * delta)

    def _err() -> Array:
        return jnp.full([n for i, n in enumerate(data.shape) if i != axis], jnp.nan)

    # use lower int_order when not enough data is available
    # for the instance where only a single data point is available, gradient is set to zero
    order_ = jnp.array((order, i_)).min()
    return cond(
        order_ == 0,
        _order0,
        lambda: cond(order_ == 1, _order1, lambda: cond(order_ == 2, _order2, _err)),
    )


def exp_sum(a: Array, order: int = BASE_SUMMATION_ORDER) -> Array:
    r"""
    Computes the matrix exponential using truncated summation.
    :param a: Algebra matrix to exponentiate, ``(n, n)``.
    :param order: Order of summation.
    :return: Exponential of matrix, ``(n, n)``
    """

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Input must be a square matrix")

    result = jnp.eye(a.shape[0])
    for i in range(1, order + 1):
        result += jnp.linalg.matrix_power(a, i) / factorial(i)
    return result


def log_sum(g: Array, order: int = BASE_SUMMATION_ORDER) -> Array:
    r"""
    Computes the matrix logarithm using truncated summation.
    :param g: Group matrix to exponentiate, ``(n, n)``.
    :param order: Order of summation.
    :return: Logarithm of matrix, ``(n, n)``
    """

    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError("Input must be a square matrix")

    g_e = g - jnp.eye(g.shape[0])
    result = g_e

    for i in range(2, order + 1):
        result += (-1.0) ** (i + 1) * jnp.linalg.matrix_power(g_e, i) / i
    return result


def t_sum(a: Array, order: int = BASE_SUMMATION_ORDER) -> Array:
    r"""
    Computes the tangent operator truncated summation. This is used to validate other implementations.
    :param a: Adjoint action matrix, ``(n, n)``
    :param order: Order of summation.
    :return: Tangent operator, ``(n, n)``
    """

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Input must be a square matrix")

    result = jnp.eye(a.shape[0])
    for i in range(1, order + 1):
        result += (-1.0) ** i * jnp.linalg.matrix_power(a, i) / factorial(i + 1)
    return result


def t_inv_sum(a: Array, order: int = BASE_SUMMATION_ORDER) -> Array:
    r"""
    Computes the inverse tangent operator truncated summation.
    :param a: Adjoint action matrix, ``(n, n)``
    :param order: Order of summation.
    :return: Inverse tangent operator, ``(n, n)``
    """

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Input must be a square matrix")

    b = bernoulli(order)

    result = jnp.eye(a.shape[0])
    for i in range(1, order + 1):
        result += (-1.0) ** i * b[i] * jnp.linalg.matrix_power(a, i) / factorial(i)
    return result


def jacrev_kwargs(
        func: Callable[..., Array],
        argnames: str | Sequence[str],
        allow_int: bool = True,
) -> Callable[..., dict[str, Any]]:
    r"""
    Custom reverse Jacobian routine which allows for keyword arguments.
    :param func: Function for which to obtain Jacobians. Must be callable with the keyword arguments later passed to
    the returned function.
    :param argnames: Argument names of variables for which to obtain Jacobians. These must be a subset of the keyword
    argument names provided to the returned function.
    :param allow_int: As `jax.jacrev`.
    :return: Function that accepts keyword arguments and returns a dictionary of argname: Jacobian pairs.
    """
    return _jac_kwargs(func, argnames=argnames, mode="reverse", allow_int=allow_int)


def jacfwd_kwargs(
        func: Callable[..., Array],
        argnames: str | Sequence[str],
) -> Callable[..., dict[str, Any]]:
    r"""
    Forward-mode counterpart of :func:`jacrev_kwargs`. Prefer this when the input dimension for the selected
    arguments is smaller than the output dimension of ``func``, which happens for design-variable Jacobians and for
    dynamic-adjoint residual blocks whose input state size is smaller than the residual dimension.
    :param func: Function for which to obtain Jacobians.
    :param argnames: Argument names of variables for which to obtain Jacobians.
    :return: Function that accepts keyword arguments and returns a dictionary of argname: Jacobian pairs.
    """
    return _jac_kwargs(func, argnames=argnames, mode="forward", allow_int=False)


def _jac_kwargs(
        func: Callable[..., Array],
        argnames: str | Sequence[str],
        mode: ADMode,
        allow_int: bool,
) -> Callable[..., dict[str, Any]]:
    argnames = (argnames,) if isinstance(argnames, str) else tuple(argnames)

    def inner_func(**kwargs: Any) -> dict[str, Array]:
        full_argnames = list(kwargs.keys())
        argvals = list(kwargs.values())
        argnums = tuple(full_argnames.index(name) for name in argnames)

        def positional_adapter(*args: Any) -> Array:
            return func(**dict(zip(full_argnames, args)))

        if mode == "reverse":
            out_jacs = jacrev(positional_adapter, argnums=argnums, allow_int=allow_int)(
                *argvals
            )
        else:
            out_jacs = _jacfwd_allow_int(
                positional_adapter, argnums=argnums, args=argvals
            )
        return dict(zip(argnames, out_jacs))

    return inner_func


def _jacrev_via_map_kwargs(
        func: Callable[..., Array],
        argnames: str | Sequence[str],
        map_batch_size: int | None,
) -> Callable[..., dict[str, Any]]:
    r"""
    Reverse-mode Jacobian assembly that uses map to reduce memory usage compared to jax.jacrev.
    """
    argnames = (argnames,) if isinstance(argnames, str) else tuple(argnames)

    def inner_func(**kwargs: Any) -> dict[str, Array]:
        full_argnames = list(kwargs.keys())
        argvals = list(kwargs.values())
        argnums = tuple(full_argnames.index(name) for name in argnames)
        dyn_vals = tuple(argvals[i] for i in argnums)

        def positional_adapter(*dyn_args_: Any) -> Array:
            merged = list(argvals)
            for i, val in zip(argnums, dyn_args_):
                merged[i] = val
            return func(**dict(zip(full_argnames, merged)))

        y, pullback = jax.vjp(positional_adapter, *dyn_vals)
        assert isinstance(y, jax.Array), (
            "_jacrev_via_map_kwargs currently only supports Array-valued outputs"
        )
        m = int(y.size)
        basis = jnp.eye(m, dtype=y.dtype).reshape((m,) + y.shape)

        # account for case where these are zero-size arguments as these break map
        keep_idxs = tuple(
            i
            for i, v in enumerate(dyn_vals)
            if sum(int(leaf.size) for leaf in jax.tree.leaves(v)) > 0
        )

        def filtered_pullback(cotan: Any) -> tuple[Any, ...]:
            return tuple(pullback(cotan)[i] for i in keep_idxs)

        kept = (
            jax.lax.map(filtered_pullback, basis, batch_size=map_batch_size)
            if keep_idxs
            else ()
        )

        kept_iter = iter(kept)
        cotangents = tuple(
            next(kept_iter)
            if i in keep_idxs
            else jax.tree.map(
                lambda leaf: jnp.zeros(
                    (m,) + jnp.shape(leaf), dtype=jnp.result_type(leaf)
                ),
                v,
            )
            for i, v in enumerate(dyn_vals)
        )
        return dict(zip(argnames, cotangents))

    return inner_func


def _jacfwd_via_map_kwargs(
        func: Callable[..., Array],
        argnames: str | Sequence[str],
        map_batch_size: int | None,
) -> Callable[..., dict[str, Any]]:
    r"""
    Forward-mode Jacobian assembly that uses map to reduce memory usage compared to jax.jacfwd by allowing for an
    input batch size.
    """
    argnames = (argnames,) if isinstance(argnames, str) else tuple(argnames)

    def inner_func(**kwargs: Any) -> dict[str, Any]:
        full_argnames = list(kwargs.keys())
        argvals = list(kwargs.values())

        jacs: dict[str, Any] = {}
        for name in argnames:
            arg_idx = full_argnames.index(name)
            v = argvals[arg_idx]
            leaves, treedef = jax.tree.flatten(v)
            leaf_sizes = [int(leaf.size) for leaf in leaves]
            v_size = sum(leaf_sizes)

            def single_arg_adapter(dyn_arg: Any, _arg_idx: int = arg_idx) -> Array:
                merged = list(argvals)
                merged[_arg_idx] = dyn_arg
                return func(**dict(zip(full_argnames, merged)))

            if v_size == 0:
                y_struct = jax.eval_shape(single_arg_adapter, v)
                jacs[name] = jax.tree.unflatten(
                    treedef,
                    [
                        jnp.zeros(y_struct.shape + leaf.shape, dtype=leaf.dtype)
                        for leaf in leaves
                    ],
                )
                continue

            flat_v, unravel = ravel_pytree(v)
            flat_basis = jnp.eye(v_size, dtype=flat_v.dtype)

            def single_jvp(
                    flat_tangent: Array,
                    _adapter: Callable[..., Array] = single_arg_adapter,
                    _primal: Any = v,
                    _unravel: Callable[[Array], Any] = unravel,
            ) -> Array:
                _, out_tan = jax.jvp(_adapter, (_primal,), (_unravel(flat_tangent),))
                return out_tan

            stacked = jax.lax.map(single_jvp, flat_basis, batch_size=map_batch_size)
            y_shape = stacked.shape[1:]
            n_y = len(y_shape)

            split_points: list[int] = []
            running = 0
            for s in leaf_sizes[:-1]:
                running += s
                split_points.append(running)
            pieces = (
                jnp.split(stacked, split_points, axis=0) if split_points else [stacked]
            )

            leaf_jacs = []
            for piece, leaf in zip(pieces, leaves):
                reshaped = piece.reshape(leaf.shape + y_shape)
                n_leaf = len(leaf.shape)
                perm = tuple(range(n_leaf, n_leaf + n_y)) + tuple(range(n_leaf))
                leaf_jacs.append(jnp.transpose(reshaped, perm))

            jacs[name] = jax.tree.unflatten(treedef, leaf_jacs)

        return jacs

    return inner_func


def _jacfwd_allow_int(
        func: Callable[..., Array], argnums: Sequence[int], args: Sequence[Any]
) -> tuple[Any, ...]:
    r"""
    Forward-mode Jacobian that tolerates integer leaves in the argnums-selected pytrees, matching the semantics of
    :func:`jax.jacrev` with ``allow_int=True`` (integer leaves receive zero Jacobian columns).
    """
    # Splits: for each argnum, (leaves, treedef, float_mask)
    splits = []
    for arg_i in argnums:
        leaves, treedef = jax.tree_util.tree_flatten(args[arg_i])
        float_mask = [jnp.issubdtype(leaf.dtype, jnp.floating) for leaf in leaves]
        splits.append((leaves, treedef, float_mask))

    def call_from_float_leaves(*float_leaves_per_arg_: tuple[Any, ...]) -> Array:
        new_args = list(args)
        for arg_i_, (leaves_, treedef_, mask), float_leaves in zip(
                argnums, splits, float_leaves_per_arg_
        ):
            it = iter(float_leaves)
            merged = [next(it) if m else leaf for leaf, m in zip(leaves_, mask)]
            new_args[arg_i_] = jax.tree_util.tree_unflatten(treedef_, merged)
        return func(*new_args)

    float_leaves_per_arg = tuple(
        tuple(leaf for leaf, m in zip(leaves, mask) if m)
        for (leaves, _, mask) in splits
    )

    # jacfwd across the flat tuple of tuples of float leaves
    jac_float = jacfwd(call_from_float_leaves, argnums=tuple(range(len(argnums))))(
        *float_leaves_per_arg
    )

    # Recover output_shape from any produced Jacobian slab by stripping the trailing leaf-shape dims.
    out_shape: tuple[int, ...] | None = None
    for arg_i, float_jacs in enumerate(jac_float):
        for slab, leaf in zip(float_jacs, float_leaves_per_arg[arg_i]):
            out_shape = slab.shape[: slab.ndim - leaf.ndim]
            break
        if out_shape is not None:
            break
    assert out_shape is not None, (
        "cannot compute jacfwd Jacobian shape with no floating-point leaves"
    )

    # Splice zeros in for int leaves
    output = []
    for (leaves, treedef, mask), float_jacs in zip(splits, jac_float):
        merged_jacs: list[Array] = []
        float_iter = iter(float_jacs)
        for leaf, m in zip(leaves, mask):
            if m:
                merged_jacs.append(next(float_iter))
            else:
                merged_jacs.append(jnp.zeros(out_shape + leaf.shape, dtype=leaf.dtype))
        output.append(jax.tree_util.tree_unflatten(treedef, merged_jacs))
    return tuple(output)


def resolve_adjoint_i_ts_range(
        n_tstep: int,
        i_ts_adjoint_range: tuple[int | None, int | None],
        get_full_states: Callable[[Array], Any],
        objective: Callable[[Any, Any, Array], Array],
        dv: Any,
) -> tuple[int, int | Array]:
    r"""
    Resolve a dynamic adjoint sweep's ``(start, end)`` time-step range, auto-detecting ``end``.
    :param n_tstep: Number of time steps in the trajectory.
    :param i_ts_adjoint_range: ``(start, end)`` as passed to ``dynamic_adjoint``; either may be ``None``.
    :param get_full_states: Callable returning the full states at a given time step index.
    :param objective: Objective function ``(full_states, dv, i_ts) -> Array``, as passed to ``dynamic_adjoint``.
    :param dv: Design variables obtained via ``get_design_variables`` for the same ``grads_to_compute`` that will
    be used by the adjoint sweep.
    :return: Resolved ``(i_ts_start_adj, i_ts_end_adj)``.
    """
    i_ts_start_adj, i_ts_end_adj = i_ts_adjoint_range
    i_ts_start_adj_: int = 1 if i_ts_start_adj is None else i_ts_start_adj
    if i_ts_start_adj_ < 1:
        raise ValueError(f"i_ts_adjoint_range start must be >= 1, got {i_ts_start_adj_}")

    if i_ts_end_adj is not None:
        if i_ts_end_adj > n_tstep - 1:
            raise ValueError(
                f"i_ts_adjoint_range end must be <= n_tstep - 1 = {n_tstep - 1}, got "
                f"{i_ts_end_adj}"
            )
        if i_ts_end_adj < i_ts_start_adj_:
            raise ValueError(
                f"i_ts_adjoint_range end ({i_ts_end_adj}) must be >= start "
                f"({i_ts_start_adj_})"
            )
        return i_ts_start_adj_, i_ts_end_adj

    def _step_has_nonzero_grad(i_ts: Array) -> Array:
        full_states_i = get_full_states(i_ts)
        p_j_p_q, p_j_p_x = jacrev(
            lambda fs, dv_: jnp.atleast_1d(objective(fs, dv_, i_ts)),
            argnums=(0, 1),
            allow_int=True,
        )(full_states_i, dv)
        leaves = jax.tree_util.tree_leaves((p_j_p_q, p_j_p_x))
        if not leaves:
            return jnp.array(False)
        return jnp.any(jnp.array([jnp.any(leaf != 0) for leaf in leaves]))

    nonzero = jax.vmap(_step_has_nonzero_grad)(jnp.arange(n_tstep))
    step_idx = jnp.arange(n_tstep)
    last_nonzero_idx = jnp.max(jnp.where(nonzero, step_idx, -1))
    i_ts_end_adj_resolved = jnp.maximum(
        jnp.where(last_nonzero_idx < 0, n_tstep - 1, last_nonzero_idx),
        i_ts_start_adj_,
    )
    try:
        # concretise eagerly when possible
        return i_ts_start_adj_, int(i_ts_end_adj_resolved)
    except jax.errors.ConcretizationTypeError:
        return i_ts_start_adj_, i_ts_end_adj_resolved


def jacrev_custom(
        func: Callable[..., Array],
        jac_options: JacOptions,
        mode: ADMode = "reverse",
        map_batch_size: int | None = None,
) -> Callable[..., dict[str, Any]]:
    r"""
    Obtain the Jacobians of the function `func` with respect to a chosen set of arguments.

    :param func: Function for which to obtain the Jacobians.
    :param jac_options: Dictionary with variable names as keys, with values being a tuple of the argument number in
    `func`, and an optional function which can be used to compute the given Jacobian. If this is None, the Jacobian is
    computed by applying AD with no approximations.
    :param mode: ``"reverse"`` (default) or ``"forward"``.
    :param map_batch_size: When set, batch passes to obtain Jacobian rather than vmapping, reducing memory at the
    expense of computation time.
    :return: Function to obtain the dictionary of Jacobians.
    """

    if mode == "reverse":
        if map_batch_size is not None:

            def _build_jac(argnames):
                return _jacrev_via_map_kwargs(
                    func, argnames=argnames, map_batch_size=map_batch_size
                )
        else:

            def _build_jac(argnames):
                return jacrev_kwargs(func, argnames=argnames, allow_int=True)
    elif mode == "forward":
        if map_batch_size is not None:

            def _build_jac(argnames):
                return _jacfwd_via_map_kwargs(
                    func, argnames=argnames, map_batch_size=map_batch_size
                )
        else:

            def _build_jac(argnames):
                return jacfwd_kwargs(func, argnames=argnames)
    else:
        raise ValueError('Invalid mode, use "forward" or "reverse"')

    def inner_func(**args: Any) -> dict[str, Any]:
        jacobians: dict[str, Any] = {}
        ad_args: list[str] = []  # accumulate list of argument names that we will use for AD

        # compute cases which have a passed approximation function for finding the Jacobian
        for arg, jac_func in jac_options.items():
            if jac_func is not None:
                jacobians[arg] = jac_func(args)  # evaluate function
            else:
                ad_args.append(arg)  # indicate that we will use AD to compute

        # compute cases where we perform AD directly
        if ad_args:
            jacobians.update(_build_jac(ad_args)(**args))

        return jacobians

    return inner_func
