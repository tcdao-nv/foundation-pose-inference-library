# Stable orientations for symmetric objects

Enable this per instance when several orientations are equivalent for your
application. A plain cylinder may allow any rotation around its axis. A keyed
slot, a label or a required grasp direction can make the same choice unsafe.
The library does not infer symmetry. The default is off.

## One instance

```python
est.set_symmetry_axes(["z_180"])
first = est.register(masked_frame)
tracked = est.track(next_frame)
refresh = est.register(later_masked_frame)  # Same physical instance.
print(refresh.pose)       # Reported object-to-camera transform.
print(refresh.raw_pose)   # Estimate used by the tracker.
```

1. The first valid pose establishes the output orientation.
2. On each new registration, choose the allowed object-local transform `S`
   that makes the rotation of `raw_pose @ S` closest to the last **reported**
   rotation. Apply the entire transform, including its translation.
3. While tracking, hold `S` fixed and update the reported pose from the
   current raw pose. Real motion between registrations is preserved.

The selection minimizes rotation distance. For each discrete alternative the
continuous spin, if any, is solved analytically. The raw estimate alone seeds
the next refinement. Confidence scores always describe the raw estimate.
Changing the reporting convention cannot correct a bad track or recover the
true initial orientation. A large real turn between registrations can still
look like an equivalent orientation.

Both Python poses use the original mesh frame and metres. Treat the arrays as
read-only since they can share storage when disabled.

## Choose the equivalents

The native parser uses the [Isaac ROS angle convention](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_pose_estimation/blob/main/isaac_ros_foundationpose/src/foundationpose_impl/pose_sampler.cpp#L101-L153)
in C, C++ and Python. Zero is implicit on each axis.

| Axis strings | Allowed rotations |
|---|---|
| `[]` | Disable stabilization |
| `["z_90"]` | 0° and 90° only |
| `["z_90", "z_180", "z_270"]` | All four quarter turns |
| `["x_180", "y_180"]` | Identity and the three half turns of a rectangular box |
| `["z_full"]` | Any spin about local Z, including angles between samples |
| `["x_180", "z_full"]` | Continuous spin with interchangeable ends |

Numbers specify individual alternatives. Combinations use `Rz @ Ry @ Rx`.
Up to 64 strings and 4,096 combinations are accepted. At most one distinct
axis can be continuous. Multiple independent `full` axes raise an error.

By default the axis passes through the bounding-box center of the scaled
mesh. For a rotation `R` around point `p`, the translation is `p - R @ p`.
This keeps the center fixed even when the CAD origin is at a corner. Supply
the actual axis point if the bounding-box center is unsuitable.

```python
est.set_symmetry_axes(["z_180"], axis_point_m=[0.01, 0.0, 0.0])
```

### Explicit BOP symmetries

Supply up to 256 complete 4×4 matrices and optionally a single continuous
axis. Each discrete transform is used as given. The solver composes
continuous times discrete, following the [BOP convention](https://github.com/thodan/bop_toolkit/blob/master/bop_toolkit_lib/misc.py#L40-L83).
Convert BOP millimetres to metres, including offsets. The default continuous
axis point is the scaled mesh center, so pass a zero offset explicitly for
a spin around the mesh origin.

```python
import numpy as np

# info is this object's entry in models_info.json.
transforms = np.array(info.get("symmetries_discrete", []), dtype=float).reshape(-1, 4, 4)
transforms[:, :3, 3] *= 1e-3
kwargs = {}
if info.get("symmetries_continuous"):
    (spin,) = info["symmetries_continuous"]
    kwargs = dict(continuous_axis=spin["axis"],
                  axis_point_m=np.asarray(spin["offset"]) * 1e-3)
est.set_symmetry_policy(symmetry_transforms=transforms, **kwargs)
```

## State and errors

- Configure once per instance. Replacing or disabling a policy clears the
  output history and keeps the current raw seed. Invalid settings leave the
  prior policy in place.
- Call `est.reset_tracking()` after a long gap or a change of instance.
  Register again before tracking. The policy survives a reset.
- Use `est.reset_tracking(saved_pose)` to restore a known pose as both the
  output anchor and raw seed. This explicit operation can change the tracking
  trajectory. Supply a finite, rigid 4×4 pose with positive depth.
- With stabilization enabled, a nonfinite, nonrigid or nonpositive-depth
  raw or adjusted pose raises an error. The tracking center must also have
  finite coordinates and positive depth. The last good seed and output history
  remain available. Float32 rotations allow a small orthogonality and
  determinant tolerance (0.01) for accumulation during tracking.

## Groups

```python
from foundation_pose_nvidia import GroupInferenceError

group.set_symmetry_axes("plate", ["z_180"])  # Before or after group creation.
try:
    results = group.register(frame, objects, masks, depth)
except GroupInferenceError as exc:
    results = exc.results  # Includes successful results in object order.
    print(exc)
for result in results:
    if result.status_name == "OK":
        print(result.object_spec.name, result.pose, result.raw_pose)
```

Only successful objects advance. Failed and skipped entries have no valid
pose and `raw_pose` is `None`. The same exception applies to `group.track`.
After a partial failure, process successful objects once. Use
`group.reset_tracking("plate", saved_pose)` on an existing group to restore
one instance, or clear it by omitting the pose. Skip a cleared instance in
`track` until it has a seed. Configured names must be unique. Reuse the same
object names, mesh paths, scales and ordering for the lifetime of the group.

## Native callers

| C++ on `FoundationPose` | C function |
|---|---|
| `setSymmetryAxes({"z_180"})` | `fp_set_symmetry_axes` |
| `setSymmetryAxes({"z_180"}, point)` | `fp_set_symmetry_axes_at` |
| `setSymmetryPolicy(discrete, axis, point)` | `fp_set_symmetry_policy` |
| `rawPose()` | `fp_get_raw_pose` |
| `resetTracking()` or `resetTracking(pose)` | `fp_reset_tracking` with NULL or a pose |

Use a borrowed `fp_group_handle` for a single group member. Read statuses
even if a group call reports failures. Configure, reset and read raw poses
between calls on the same handle. Select its CUDA device before restoring
a seed. C arrays use host floats and row-major transforms. Existing C result
and configuration layouts are unchanged. Rebuild C++ clients and use the
matching Python bindings. See [tests](../tests/README.md#symmetry-stabilization).
