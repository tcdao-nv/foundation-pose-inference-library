# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own host buffers for symmetry settings queued before group creation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def host_array(value: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    with np.errstate(over="ignore"):
        array = array.astype(np.float32, order="C", copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite float32 values")
    return array


def _vector(value: ArrayLike | None, name: str) -> np.ndarray | None:
    if value is None:
        return None
    vector = host_array(value, name)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    return vector


@dataclass(frozen=True)
class SymmetryPolicy:
    """Native code parses strings and validates rotations in both forms."""

    axes: tuple[bytes, ...] = ()
    transforms: np.ndarray | None = None
    axis: np.ndarray | None = None
    point: np.ndarray | None = None

    @classmethod
    def from_axes(cls, axes: Sequence[str], point: ArrayLike | None) -> SymmetryPolicy | None:
        if isinstance(axes, (str, bytes)) or not isinstance(axes, Sequence):
            raise TypeError("axes must be a sequence of strings")
        if any(not isinstance(s, str) or "\0" in s for s in axes):
            raise ValueError("Each axis must be a string without embedded NULs")
        if not axes:
            if point is not None:
                raise ValueError("axis_point_m requires an axis")
            return None
        return cls(axes=tuple(s.encode() for s in axes), point=_vector(point, "axis_point_m"))

    @classmethod
    def from_transforms(
        cls, transforms: ArrayLike, axis: ArrayLike | None, point: ArrayLike | None
    ) -> SymmetryPolicy | None:
        matrices = host_array(transforms, "symmetry_transforms")
        if matrices.shape != (0,) and (matrices.ndim != 3 or matrices.shape[1:] != (4, 4)):
            raise ValueError("symmetry_transforms must have shape (N, 4, 4)")
        if point is not None and axis is None:
            raise ValueError("axis_point_m requires a continuous axis")
        if not len(matrices) and axis is None:
            return None
        return cls(
            transforms=matrices,
            axis=_vector(axis, "continuous_axis"),
            point=_vector(point, "axis_point_m"),
        )
