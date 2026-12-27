# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed wrapper around the FoundationPose C ABI (ctypes)."""

from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from foundation_pose_nvidia.bindings._ctypes_types import (
    Config,
    CreateOptions,
    ImageView,
    PoseResult,
    ReferenceImageView,
)
from foundation_pose_nvidia.bindings._loader import resolve_library_path
from foundation_pose_nvidia.bindings._symmetry import SymmetryPolicy, host_array
from foundation_pose_nvidia.exceptions import FoundationPoseError


class FPLibrary:
    """Low-level bindings to libfoundation_pose_nvidia.so."""

    def __init__(self, path: Path | str | None = None, *, print_build_info: bool = True):
        self.path = resolve_library_path(path)
        self._lib = C.CDLL(str(self.path))
        self._bind_core()
        if print_build_info:
            print(self.build_info)

    @property
    def cdll(self) -> C.CDLL:
        """Raw ctypes handle for advanced callers (e.g. group API tests)."""
        return self._lib

    @property
    def build_info(self) -> str:
        return self._lib.fp_build_info().decode("utf-8")

    def default_config(self) -> Config:
        config = Config()
        self._lib.fp_default_config(C.byref(config))
        return config

    def synchronize(self, err_size: int = 1024) -> None:
        err = C.create_string_buffer(err_size)
        if self._lib.fp_synchronize_device(err, len(err)) != 0:
            raise FoundationPoseError(err.value.decode("utf-8"))

    def _call(self, name: str, handle: int, *args: object) -> None:
        if not handle:
            raise FoundationPoseError("A valid estimator handle is required")
        fn = getattr(self._lib, name, None)
        if fn is None:
            raise FoundationPoseError(f"Rebuild the native library to use {name}")
        err = C.create_string_buffer(4096)
        if fn(handle, *args, err, len(err)) != 0:
            raise FoundationPoseError(err.value.decode(errors="replace"))

    def set_symmetry_policy(self, handle: int, policy: SymmetryPolicy | None) -> None:
        """Configure one estimator or borrowed group handle, checking support before enabling."""
        if not hasattr(self._lib, "fp_get_raw_pose"):
            if policy is None and handle:
                return
            raise FoundationPoseError("Rebuild the native library to use fp_get_raw_pose")
        if policy is None:
            self._call("fp_set_symmetry_policy", handle, None, 0, None, None)
            return
        ptr = C.POINTER(C.c_float)
        point = policy.point.ctypes.data_as(ptr) if policy.point is not None else None
        if policy.axes:
            count = len(policy.axes)
            strings = (C.c_char_p * count)(*policy.axes)
            if point is None:
                self._call("fp_set_symmetry_axes", handle, strings, count)
            else:
                self._call("fp_set_symmetry_axes_at", handle, strings, count, point)
            return
        matrices = policy.transforms
        count = 0 if matrices is None else len(matrices)
        self._call(
            "fp_set_symmetry_policy",
            handle,
            matrices.ctypes.data_as(ptr) if matrices is not None and count else None,
            count,
            policy.axis.ctypes.data_as(ptr) if policy.axis is not None else None,
            point,
        )

    def reset_tracking(self, handle: int, pose: ArrayLike | None = None) -> None:
        """Clear history or restore an accepted pose in the original mesh frame."""
        reference = None
        if pose is not None:
            matrix = host_array(pose, "pose")
            if matrix.shape != (4, 4):
                raise ValueError("pose must have shape (4, 4)")
            reference = matrix.ctypes.data_as(C.POINTER(C.c_float))
        self._call("fp_reset_tracking", handle, reference)

    def get_raw_pose(self, handle: int) -> np.ndarray:
        pose = np.empty((4, 4), np.float32)
        self._call("fp_get_raw_pose", handle, pose.ctypes.data_as(C.POINTER(C.c_float)))
        return pose

    def bind_group_api(self, object_count: int) -> None:
        mask_array = C.POINTER(C.c_uint8) * object_count
        lib = self._lib
        lib.fp_group_create.restype = C.c_void_p
        lib.fp_group_create.argtypes = [
            C.POINTER(CreateOptions),
            C.c_size_t,
            C.POINTER(Config),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_group_size.restype = C.c_size_t
        lib.fp_group_size.argtypes = [C.c_void_p]
        lib.fp_group_handle.restype = C.c_void_p
        lib.fp_group_handle.argtypes = [C.c_void_p, C.c_size_t]
        lib.fp_group_prepare.restype = C.c_int
        lib.fp_group_prepare.argtypes = [C.c_void_p, C.c_int, C.c_char_p, C.c_size_t]
        lib.fp_group_register_frame.restype = C.c_int
        lib.fp_group_register_frame.argtypes = [
            C.c_void_p,
            C.POINTER(ImageView),
            mask_array,
            C.c_int,
            C.c_int,
            C.POINTER(PoseResult),
            C.POINTER(C.c_int),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_group_track_frame.restype = C.c_int
        lib.fp_group_track_frame.argtypes = [
            C.c_void_p,
            C.POINTER(ImageView),
            C.POINTER(C.c_int),
            C.c_int,
            C.POINTER(PoseResult),
            C.POINTER(C.c_int),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_group_destroy.restype = None
        lib.fp_group_destroy.argtypes = [C.c_void_p]

    def _bind_core(self) -> None:
        lib = self._lib
        lib.fp_default_config.argtypes = [C.POINTER(Config)]
        lib.fp_default_config.restype = None
        lib.fp_create.argtypes = [C.POINTER(CreateOptions), C.POINTER(Config), C.c_char_p, C.c_size_t]
        lib.fp_create.restype = C.c_void_p
        lib.fp_create_model_free.argtypes = [
            C.POINTER(ReferenceImageView),
            C.c_size_t,
            C.POINTER(CreateOptions),
            C.POINTER(Config),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_create_model_free.restype = C.c_void_p
        lib.fp_prepare.argtypes = [C.c_void_p, C.c_int, C.c_char_p, C.c_size_t]
        lib.fp_prepare.restype = C.c_int
        ptr = C.POINTER(C.c_float)
        for name, args in (
            ("fp_set_symmetry_axes", [C.POINTER(C.c_char_p), C.c_size_t]),
            ("fp_set_symmetry_axes_at", [C.POINTER(C.c_char_p), C.c_size_t, ptr]),
            ("fp_set_symmetry_policy", [ptr, C.c_size_t, ptr, ptr]),
            ("fp_reset_tracking", [ptr]),
            ("fp_get_raw_pose", [ptr]),
        ):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = [C.c_void_p, *args, C.c_char_p, C.c_size_t]
                fn.restype = C.c_int
        lib.fp_destroy.argtypes = [C.c_void_p]
        lib.fp_destroy.restype = None
        lib.fp_register_frame.argtypes = [
            C.c_void_p,
            C.POINTER(ImageView),
            C.c_int,
            C.c_int,
            C.POINTER(PoseResult),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_register_frame.restype = C.c_int
        lib.fp_track_frame.argtypes = [
            C.c_void_p,
            C.POINTER(ImageView),
            C.c_int,
            C.POINTER(PoseResult),
            C.c_char_p,
            C.c_size_t,
        ]
        lib.fp_track_frame.restype = C.c_int
        lib.fp_synchronize_device.argtypes = [C.c_char_p, C.c_size_t]
        lib.fp_synchronize_device.restype = C.c_int
        lib.fp_build_info.argtypes = []
        lib.fp_build_info.restype = C.c_char_p


def load_library(path: Path | str | None = None, *, print_build_info: bool = True) -> FPLibrary:
    return FPLibrary(path, print_build_info=print_build_info)
