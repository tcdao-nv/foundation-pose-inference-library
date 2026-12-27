# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Symmetry policy and raw pose API tests. Set FP_TEST_GPU=1 for real inference."""

import ctypes as C
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from foundation_pose_nvidia import (
    Estimator,
    EstimatorOptions,
    FPLibrary,
    FoundationPoseError,
    GroupInferenceError,
    MultiObjectEstimator,
    ObjectSpec,
    RegisterOptions,
    RuntimeConfig,
)


def inputs():
    """One synthetic RGB-D observation, with an instance at 0.7 m."""
    frame = SimpleNamespace(
        rgb=np.full((160, 160, 3), 128, np.uint8),
        k=np.array([[250, 0, 80], [0, 250, 80], [0, 0, 1]], np.float32),
    )
    mask = np.zeros((160, 160), np.uint8)
    mask[50:110, 60:100] = 1
    return frame, mask, np.full(mask.shape, 0.7, np.float32)


class TestSymmetryBindings(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__)
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 0x1_0000_0001
        self.lib.fp_group_create.return_value = 11
        self.lib.fp_group_size.return_value = 2
        self.lib.fp_group_handle.side_effect = lambda group, i: 100 + i
        for key in ("synchronize_device", "register_frame", "track_frame", "group_register_frame",
                    "group_track_frame", "set_symmetry_policy", "reset_tracking",
                    "set_symmetry_axes", "set_symmetry_axes_at"):
            getattr(self.lib, "fp_" + key).return_value = 0

        def get_raw(handle, output, err, size):
            np.ctypeslib.as_array(output, (16,))[:] = np.eye(4).ravel()
            output[3] = 0.25
            return 0

        self.lib.fp_get_raw_pose.side_effect = get_raw
        self.frame, self.mask, self.depth = inputs()
        self.objects = [ObjectSpec(name, self.path) for name in ("left", "right")]
        self.single = self.frame.rgb, self.depth, self.mask, self.frame.k
        self.multi = self.frame, self.objects, {o.name: self.mask for o in self.objects}, self.depth
        mock = patch("ctypes.CDLL", return_value=self.lib)
        mock.start()
        self.addCleanup(mock.stop)

    def estimator(self):
        opts = EstimatorOptions(self.path, self.path, self.path, self.path.parent)
        library = FPLibrary(self.path, print_build_info=False)
        return Estimator(opts, RuntimeConfig(), library=library)

    def group(self):
        opts = RegisterOptions(self.path, self.path, self.path, self.path.parent, prepare=False)
        return MultiObjectEstimator(opts)

    def test_native_axis_strings_and_raw_output(self):
        with self.estimator() as est:
            first = est.register(self.single)
            np.testing.assert_array_equal(first.pose, first.raw_pose)
            self.lib.fp_get_raw_pose.assert_not_called()
            est.set_symmetry_axes(["x_180", "y_180", "z_90"])
            handle, axes, count, *_ = self.lib.fp_set_symmetry_axes.call_args.args
            self.assertEqual((handle, count), (est.handle, 3))
            self.assertEqual(list(axes), [b"x_180", b"y_180", b"z_90"])
            self.assertEqual(self.lib.fp_set_symmetry_axes.argtypes[0], C.c_void_p)
            est.set_symmetry_axes(["z_full"], axis_point_m=[0.01, 0, 0])
            _, axes, count, point, *_ = self.lib.fp_set_symmetry_axes_at.call_args.args
            self.assertEqual((list(axes), count), ([b"z_full"], 1))
            self.assertAlmostEqual(point[0], 0.01)
            tracked = est.track((self.frame.rgb, self.depth, self.frame.k))
            self.assertEqual(tracked.raw_pose[0, 3], 0.25)
            self.assertEqual(tracked.pose[0, 3], 0)
            est.set_symmetry_axes([])
            est.register(self.single)
            self.lib.fp_get_raw_pose.assert_called_once()
        with self.assertRaises(FoundationPoseError):
            est.reset_tracking()

    def test_reset_copies_host_pose_in_row_major_order_or_clears(self):
        with self.estimator() as est:
            pose = np.eye(4).T
            pose[2, 3] = 0.5
            est.reset_tracking(pose)
            handle, reference, *_ = self.lib.fp_reset_tracking.call_args.args
            self.assertEqual(handle, est.handle)
            np.testing.assert_array_equal(reference[:16], pose.ravel())
            est.reset_tracking()
            self.assertIsNone(self.lib.fp_reset_tracking.call_args.args[1])

    def test_rejects_malformed_buffers_before_calling_native(self):
        with self.estimator() as est:
            for axes in ("z_180", b"z_180", [1], ["z_180\0x"]):
                with self.assertRaises((TypeError, ValueError)):
                    est.set_symmetry_axes(axes)
            for kwargs in (
                dict(symmetry_transforms=np.eye(4)), dict(continuous_axis=[0, 1]),
                dict(axis_point_m=[0, 0, 0]), dict(continuous_axis=[0, np.inf, 1]),
            ):
                with self.assertRaises(ValueError):
                    est.set_symmetry_policy(**kwargs)
            for pose in (np.eye(3), np.full((4, 4), np.nan)):
                with self.assertRaises(ValueError):
                    est.reset_tracking(pose)
            self.lib.fp_set_symmetry_axes.assert_not_called()
            self.lib.fp_set_symmetry_policy.assert_not_called()
            self.lib.fp_reset_tracking.assert_not_called()

    def test_legacy_library_and_failed_activation(self):
        with self.estimator() as est:
            self.lib.fp_set_symmetry_axes.return_value = 1
            with self.assertRaises(FoundationPoseError):
                est.set_symmetry_axes(["bad"])
            est.register(self.single)
            self.lib.fp_get_raw_pose.assert_not_called()
        del self.lib.fp_get_raw_pose, self.lib.fp_reset_tracking
        with self.estimator() as est:
            est.set_symmetry_axes([])
            est.register(self.single)
            with self.assertRaisesRegex(FoundationPoseError, "fp_get_raw_pose"):
                est.set_symmetry_axes(["z_180"])
            with self.assertRaisesRegex(FoundationPoseError, "fp_reset_tracking"):
                est.reset_tracking()

    def test_bad_pending_name_fails_before_group_creation(self):
        with self.group() as group:
            for name in ("missing", "left"):
                group.set_symmetry_axes(name, ["x_180"])
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    group.register(self.frame, [self.objects[0]] * 2, {}, self.depth)
                group.set_symmetry_axes(name, [])
            self.lib.fp_group_create.assert_not_called()

    def test_group_identity_is_independent_of_input_and_returned_specs(self):
        self.lib.fp_group_register_frame.side_effect = self.complete_batch
        self.lib.fp_group_track_frame.side_effect = self.complete_batch
        with self.group() as group:
            group.set_symmetry_axes("left", ["z_180"])
            results = group.register(*self.multi)
            self.objects[0].mesh_unit_scale = 0.1
            results[0].object_spec.name = "right"
            group.objects[0].name = "other"
            with self.assertRaisesRegex(ValueError, "different objects"):
                group.register(*self.multi)
            group.reset_tracking("left")
            self.assertEqual(self.lib.fp_reset_tracking.call_args.args[0], 100)
            left, right = group.track(self.frame, self.depth)
            self.assertEqual(left.object_spec.name, "left")
            self.assertEqual(left.raw_pose[0, 3], 0.25)
            self.assertEqual(right.raw_pose[0, 3], 0)

    def test_queued_bop_policy_owns_data_and_retries_setup(self):
        transforms = np.array([np.diag([1., -1., -1., 1.])])
        setter = self.lib.fp_set_symmetry_policy
        setter.side_effect = [1, 0]
        with self.group() as group:
            group.set_symmetry_policy("right", symmetry_transforms=transforms,
                                      continuous_axis=[2, 0, 0], axis_point_m=[0, .02, 0])
            transforms[:] = 0
            with self.assertRaises(FoundationPoseError):
                group.register(*self.multi)
            self.lib.fp_group_destroy.assert_called_once_with(11)
            self.lib.fp_group_register_frame.side_effect = self.complete_batch
            results = group.register(*self.multi)
            handle, ptr, count, axis, point, *_ = setter.call_args.args
            self.assertEqual((handle, count), (101, 1))
            self.assertEqual(ptr[5], -1)
            self.assertEqual(axis[:3], [2, 0, 0])
            self.assertAlmostEqual(point[1], .02)
            self.assertEqual(results[1].raw_pose[0, 3], 0.25)
            group.reset_tracking("right")
            self.assertEqual(self.lib.fp_reset_tracking.call_args.args[0], 101)
            with self.assertRaises(ValueError):
                group.reset_tracking("unknown")

    @staticmethod
    def complete_batch(*args):
        args[-3][:] = [0, 0]
        return 0

    def test_group_failures_publish_each_committed_result(self):
        def partial(*args):
            results, statuses, err, _ = args[-4:]
            statuses[:] = [0, 1]
            results[0].pose_row_major[:] = np.eye(4).ravel()
            results[0].score = 0.75
            err.value = b"object 1 failed"
            return 1

        self.lib.fp_group_register_frame.side_effect = partial
        self.lib.fp_group_track_frame.side_effect = partial
        with self.group() as group:
            for name in ("left", "right"):
                group.set_symmetry_axes(name, ["z_full"])
            for call in (lambda: group.register(*self.multi),
                         lambda: group.track(self.frame, self.depth)):
                with self.assertRaisesRegex(GroupInferenceError, "object 1 failed") as failure:
                    call()
                left, right = failure.exception.results
                self.assertEqual((left.status_name, right.status_name), ("OK", "FAILED"))
                np.testing.assert_array_equal(left.pose, np.eye(4))
                self.assertEqual(left.score, 0.75)
                self.assertEqual(left.raw_pose[0, 3], 0.25)
                self.assertIsNone(right.raw_pose)
            handles = [c.args[0] for c in self.lib.fp_get_raw_pose.call_args_list]
            self.assertEqual(handles, [100, 100])

    def test_failure_before_dispatch_never_reports_success(self):
        self.lib.fp_group_register_frame.return_value = 2
        with self.group() as group:
            group.set_symmetry_axes("left", ["x_180"])
            with self.assertRaises(GroupInferenceError) as failure:
                group.register(*self.multi)
            self.assertEqual([r.status_name for r in failure.exception.results], ["FAILED"] * 2)
            self.lib.fp_get_raw_pose.assert_not_called()


@unittest.skipUnless(os.environ.get("FP_TEST_GPU") == "1", "requires GPU and FP models")
class TestSymmetryGPU(unittest.TestCase):
    def setUp(self):
        self.frame, self.mask, self.depth = inputs()
        self.options = EstimatorOptions.from_env(os.environ["FP_CAD_PATH"], mesh_unit_scale=.001)
        self.library = FPLibrary(os.environ["FP_LIBRARY"])

    def test_raw_tracking_seed_and_anchor(self):
        masked = self.frame.rgb, self.depth, self.mask, self.frame.k
        unmasked = self.frame.rgb, self.depth, self.frame.k
        cfg = RuntimeConfig(n_hypotheses=252, batch_size=252, capture_cuda_graph=False)
        with Estimator(self.options, cfg, library=self.library) as est:
            first = est.register(masked, n_refine=5)
            tracked = est.track(unmasked, n_refine=2)
            est.set_symmetry_axes(["z_180"])
            anchor = first.pose @ np.diag([-1., -1., 1., 1.])
            est.reset_tracking(anchor)
            np.testing.assert_allclose(est.track(unmasked, n_refine=0).pose, anchor, atol=1e-6)
            with self.assertRaises(FoundationPoseError):
                est.set_symmetry_axes(["z_180junk"])
            with self.assertRaises(FoundationPoseError):
                est.reset_tracking(anchor @ np.diag([-1., 1., 1., 1.]))
            result = est.register(masked, n_refine=5)
            np.testing.assert_array_equal(result.raw_pose, first.pose)
            np.testing.assert_allclose(result.pose[:3, :3], anchor[:3, :3], atol=1e-6)
            self.assertEqual(result.score, first.score)
            np.testing.assert_array_equal(est.track(unmasked, n_refine=2).raw_pose, tracked.pose)
            est.reset_tracking()
            with self.assertRaises(FoundationPoseError):
                self.library.get_raw_pose(est.handle)
            with self.assertRaises(FoundationPoseError):
                est.track(unmasked)

    def test_group_failure_exposes_the_next_tracking_seed(self):
        opts = self.options
        options = RegisterOptions(self.library.path, opts.refine_model_path,
                                  opts.score_model_path, opts.engine_cache_dir, n_hypotheses=252)
        objects = [ObjectSpec(name, opts.cad_path, .001) for name in ("left", "right")]
        with MultiObjectEstimator(options) as group:
            group.set_symmetry_axes("left", ["z_180"], axis_point_m=[0, 0, 0])
            masks = {o.name: self.mask for o in objects}
            first = group.register(self.frame, objects, masks, self.depth)
            half = np.diag([-1., -1., 1., 1.])
            group.reset_tracking("left", first[0].pose @ half)
            second = group.register(self.frame, objects, masks, self.depth)
            np.testing.assert_allclose(second[0].pose, first[0].pose @ half, atol=1e-6)
            group.reset_tracking("right")
            with self.assertRaises(GroupInferenceError) as failure:
                group.track(self.frame, self.depth, n_refine=1)
            left, right = failure.exception.results
            self.assertEqual((left.status_name, right.status_name), ("OK", "FAILED"))
            np.testing.assert_allclose(left.pose, left.raw_pose @ half, atol=1e-6)
            self.assertIsNone(right.raw_pose)
            again, skipped = group.track(self.frame, self.depth, active=[True, False], n_refine=0)
            np.testing.assert_allclose(again.raw_pose, left.raw_pose, atol=1e-6)
            np.testing.assert_allclose(again.pose, left.pose, atol=1e-6)
            self.assertEqual(skipped.status_name, "SKIPPED")
            self.assertIsNone(skipped.raw_pose)
            group.reset_tracking("right", first[1].pose)
            restored = group.track(self.frame, self.depth, n_refine=0)
            np.testing.assert_allclose(restored[1].pose, first[1].pose, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
