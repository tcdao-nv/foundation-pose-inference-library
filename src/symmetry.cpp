/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "symmetry.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <string_view>

#include "foundation_pose_nvidia/exception.hpp"
#include "math_utils.hpp"

namespace foundation_pose_nvidia::detail {
namespace {

void validatePoint(Vec3f point) {
  if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
    throw FoundationPoseError("Symmetry axis point must be finite and in metres");
  }
}

bool rigid(const Mat4f& t, float tolerance) {
  for (float v : t.values) {
    if (!std::isfinite(v)) return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (std::abs(t(3, i) - (i == 3 ? 1.0f : 0.0f)) > 1e-6f) return false;
  }
  const Vec3f x{t(0, 0), t(1, 0), t(2, 0)};
  const Vec3f y{t(0, 1), t(1, 1), t(2, 1)};
  const Vec3f z{t(0, 2), t(1, 2), t(2, 2)};
  return std::abs(dot(x, x) - 1) <= tolerance && std::abs(dot(y, y) - 1) <= tolerance &&
         std::abs(dot(z, z) - 1) <= tolerance && std::abs(dot(x, y)) <= tolerance &&
         std::abs(dot(x, z)) <= tolerance && std::abs(dot(y, z)) <= tolerance &&
         std::abs(dot(cross(x, y), z) - 1) <= tolerance;
}

// The inner product with a rotation about a is constant + x cos(t) + y sin(t).
// Its maximum gives the nearest spin without enumerating angular samples.
Mat4f nearestSpin(const Mat3f& target, Vec3f a, Vec3f point) {
  const float x = target(0, 0) + target(1, 1) + target(2, 2) - dot(a, multiply(target, a));
  const float y = a.x * (target(2, 1) - target(1, 2)) +
                  a.y * (target(0, 2) - target(2, 0)) +
                  a.z * (target(1, 0) - target(0, 1));
  if (x * x + y * y <= 1e-12f) return Mat4f::identity();
  const Mat3f r = so3Exp(a * std::atan2(y, x));
  return makeTransform(r, point - multiply(r, point));
}

Mat3f axisRotation(int axis, double degrees) {
  const auto t = degrees * std::numbers::pi / 180;
  const int i = (axis + 1) % 3;
  const int j = (axis + 2) % 3;
  Mat3f r = Mat3f::identity();
  r(i, i) = r(j, j) = static_cast<float>(std::cos(t));
  r(j, i) = static_cast<float>(std::sin(t));
  r(i, j) = -r(j, i);
  return r;
}

}  // namespace

SymmetryStabilizer::SymmetryStabilizer(std::span<const Mat4f> discrete,
                                       std::optional<Vec3f> axis,
                                       std::optional<Vec3f> point) {
  if (discrete.size() > kMaxDiscrete) {
    throw FoundationPoseError("Too many discrete symmetry transforms");
  }
  if (point && !axis) {
    throw FoundationPoseError("A symmetry axis point requires a continuous axis");
  }
  if (axis) {
    const auto [x, y, z] = *axis;
    const double length = std::hypot(double(x), double(y), double(z));
    if (!std::isfinite(length) || length == 0) {
      throw FoundationPoseError("Continuous symmetry axis must be finite and nonzero");
    }
    axis = Vec3f{float(x / length), float(y / length), float(z / length)};
    point_ = point.value_or(Vec3f{});
    validatePoint(point_);
  }
  if (!axis && discrete.empty()) return;
  candidates_.reserve(discrete.size() + 1);
  candidates_.push_back({Mat4f::identity(), axis});
  for (const auto& transform : discrete) {
    if (!rigid(transform, 1e-4f)) {
      throw FoundationPoseError("Expected a finite, proper rigid symmetry transform");
    }
    candidates_.push_back({transform, axis});
  }
}

SymmetryStabilizer SymmetryStabilizer::fromAxes(std::span<const std::string> axes, Vec3f point) {
  if (axes.size() > kMaxAxes) throw FoundationPoseError("Too many symmetry axes");
  validatePoint(point);
  std::array<std::vector<double>, 3> angles{{{0}, {0}, {0}}};
  int full = -1;
  for (std::string_view spec : axes) {
    if (spec.size() < 3 || spec[0] < 'x' || spec[0] > 'z' || spec[1] != '_') {
      throw FoundationPoseError("Expected a symmetry axis such as x_180 or z_full");
    }
    const int axis = spec[0] - 'x';
    if (spec.substr(2) == "full") {
      if (full >= 0 && full != axis) {
        throw FoundationPoseError("Only one continuous symmetry axis is supported");
      }
      full = axis;
      continue;
    }
    double degrees = 0;
    const char* end = spec.data() + spec.size();
    const auto [ptr, ec] = std::from_chars(spec.data() + 2, end, degrees);
    if (ec != std::errc{} || ptr != end || !std::isfinite(degrees)) {
      throw FoundationPoseError("Symmetry angle must be a finite number or full");
    }
    degrees = std::fmod(degrees, 360.0);
    if (degrees < 0) degrees += 360.0;
    auto& values = angles[axis];
    if (std::find(values.begin(), values.end(), degrees) == values.end()) {
      values.push_back(degrees);
    }
  }
  if (full >= 0) angles[full] = {0};
  const auto count = angles[0].size() * angles[1].size() * angles[2].size();
  if (count > 4096) throw FoundationPoseError("Too many symmetry axis combinations");
  if (count == 1 && full < 0) return {};

  SymmetryStabilizer result;
  result.point_ = point;
  result.candidates_.reserve(count);
  constexpr Vec3f unit[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (double x : angles[0]) {
    for (double y : angles[1]) {
      for (double z : angles[2]) {
        const double degrees[] = {x, y, z};
        Mat3f r = Mat3f::identity();
        std::optional<Vec3f> spin;
        // Rz Ry Rx, moving the free spin to the left using R C(a) = C(R a) R.
        for (int i = 2; i >= 0; --i) {
          if (i == full) spin = multiply(r, unit[i]);
          else if (degrees[i] != 0) r = multiply(r, axisRotation(i, degrees[i]));
        }
        const Vec3f translation = point - multiply(r, point);
        validatePoint(translation);
        result.candidates_.push_back({makeTransform(r, translation), spin});
      }
    }
  }
  return result;
}

void SymmetryStabilizer::validatePose(const Mat4f& pose) {
  // Allow small drift from repeated float32 updates of a tracking seed.
  if (!rigid(pose, 0.01f) || pose(2, 3) <= 0) {
    throw FoundationPoseError("Expected a finite rigid pose with positive depth");
  }
}

void SymmetryStabilizer::reset(std::optional<Mat4f> reference) {
  if (reference) {
    validatePose(*reference);
    previous_ = Preview{*reference, Mat4f::identity()};
  } else {
    previous_.reset();
  }
}

Mat4f SymmetryStabilizer::nearest(const Mat3f& target) const {
  double best = std::numeric_limits<double>::infinity();
  Mat4f selected = Mat4f::identity();
  for (const auto& [d, axis] : candidates_) {
    Mat4f candidate = d;
    if (axis) {
      // BOP composes continuous and discrete symmetries as C * D.
      const auto spin_target = multiply(target, transpose(rotationPart(d)));
      candidate = multiply(nearestSpin(spin_target, *axis, point_), d);
    }
    // Squared Frobenius distance equals 6 - 2 trace(target^T * candidate)
    // for rotations. Direct subtraction resolves even very small angles.
    double distance = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double delta = double(target(i, j)) - candidate(i, j);
        distance += delta * delta;
      }
    }
    // Keep identity on discrete ties, including roundoff at a quarter turn.
    if (distance < best * (1 - 2 * std::numeric_limits<float>::epsilon())) {
      selected = candidate;
      best = distance;
    }
  }
  return selected;
}

SymmetryStabilizer::Preview SymmetryStabilizer::preview(const Mat4f& raw, bool registration) const {
  if (!enabled()) return {raw, Mat4f::identity()};
  validatePose(raw);
  if (!previous_) return {raw, Mat4f::identity()};
  // Always apply the fixed transform to the current raw pose. This preserves
  // real motion between registrations and never feeds a correction into FP.
  const auto selected = registration
      ? nearest(multiply(transpose(rotationPart(raw)), rotationPart(previous_->pose)))
      : previous_->selected;
  const auto reported = multiply(raw, selected);
  validatePose(reported);
  return {reported, selected};
}

}  // namespace foundation_pose_nvidia::detail
