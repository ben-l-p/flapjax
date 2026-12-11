from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from typing import Any, Protocol, TypeVar

from jax import Array, tree_util
from jax import numpy as jnp


class SupportsPytree(Protocol):
    def _dynamic_names(self) -> Sequence[str]: ...

    def _static_names(self) -> Sequence[str]: ...


T = TypeVar("T", bound=SupportsPytree)


def make_pytree[T](cls: type[T]) -> type[T]:
    """
    Register a class as a JAX pytree.

    When applying to classes, define ``_static: ClassVar[tuple[str, ...]]``, listing
    field names whose values are hashable / non-traced. Dynamic children are
    auto-derived from ``vars(self)`` at flatten time. Instance attributes set
    outside ``__init__`` become part of the pytree structure.

    """
    static_attr = getattr(cls, "_static", None)

    if isinstance(static_attr, tuple):
        static_names: tuple[str, ...] = tuple(static_attr)  # type: ignore[arg-type]
        static_set = frozenset(static_names)

        def flatten_func(self: T) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            state = vars(self)
            dynamic_names = tuple(k for k in state if k not in static_set)
            children = tuple(state[k] for k in dynamic_names)
            static_vals = tuple(state[k] for k in static_names)
            return children, (dynamic_names, static_vals)

        def unflatten_func(aux_data: tuple[Any, ...], children: tuple[Any, ...]) -> T:
            dynamic_names, static_vals = aux_data
            obj = cls.__new__(cls)
            for name, val in zip(dynamic_names, children):
                setattr(obj, name, val)
            for name, val in zip(static_names, static_vals):
                setattr(obj, name, val)
            return obj

    else:
        raise TypeError(
            f"@make_pytree on {cls.__name__}: needs a `_static: "
            f"ClassVar[tuple[str, ...]]` class attribute"
        )

    tree_util.register_pytree_node(cls, flatten_func, unflatten_func)
    return cls


def check_type(obj: Any, type_: type) -> None:
    if not isinstance(obj, type_):
        raise TypeError(f"Expected {type_}, but got {obj}.")


def dv_or[V](dv_val: V | None, fallback: V) -> V:
    r"""
    Return``dv_val`` if it is not None, otherwise return ``fallback``. Used to collapse the
    ``dv.x if dv.x is not None else self.x`` calls when combining two classes of design variables.
    """
    return dv_val if dv_val is not None else fallback


def pytree_clone[V](obj: V) -> V:
    r"""
    Cheap clone of a pytree-registered object
    """
    leaves, treedef = tree_util.tree_flatten(obj)
    return tree_util.tree_unflatten(treedef, leaves)


def shallow_as_dict(obj: Any) -> dict[str, Any]:
    if not is_dataclass(obj):
        raise TypeError("object must be a dataclass")
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def index_to_arr(
        index: int | Array | Sequence[int] | slice | None, n_entries: int
) -> Array:
    r"""
    Convert an input index to an Array index.
    :param index: Index to apply to a sequence
    :param n_entries: Number of entries in the full un-indexed sequence
    :return: Array index corresponding to the input index
    """
    if isinstance(index, slice):
        return jnp.arange(n_entries)[index]
    elif isinstance(index, Sequence):
        return jnp.array(index)
    elif isinstance(index, Array):
        return index
    elif isinstance(index, int):
        return jnp.array([index])
    elif index is None:
        return jnp.arange(n_entries)
    else:
        raise TypeError("index must be a slices, sequence of ints, or Array")


def nested_list_to_tuple(a: list[Any]) -> tuple[Any, ...]:
    r"""
    Convert nested lists to nested tuples.
    """

    def inner_func(a_: Any) -> Any:
        try:
            return tuple(nested_list_to_tuple(i) for i in a_)
        except TypeError:
            return a_

    return inner_func(a)
