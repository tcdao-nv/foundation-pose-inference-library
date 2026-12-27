/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "foundation_pose_nvidia/types.hpp"

namespace foundation_pose_nvidia::detail {

// Object-local transforms in the original mesh frame, after conversion to metres.
class SymmetryStabilizer {
 public:
  static constexpr std::size_t kMaxDiscrete = 256;
  static constexpr std::size_t kMaxAxes = 64;

  SymmetryStabilizer() = default;
  SymmetryStabilizer(std::span<const Mat4f> discrete,
                     std::optional<Vec3f> axis,
                     std::optional<Vec3f> point);

  static SymmetryStabilizer fromAxes(std::span<const std::string> axes, Vec3f point);
  static void validatePose(const Mat4f& pose);
  bool enabled() const { return !candidates_.empty(); }
  void reset(std::optional<Mat4f> reference = std::nullopt);

  // Publish history only after the caller successfully stores its raw tracking seed.
  struct Preview {
    Mat4f pose;
    Mat4f selected;
  };
  Preview preview(const Mat4f& raw, bool registration) const;
  void commit(const Preview& next) noexcept {
    if (enabled()) previous_ = next;
  }
  Mat4f report(const Mat4f& raw, bool registration) {
    const auto next = preview(raw, registration);
    commit(next);
    return next.pose;
  }

 private:
  struct Candidate {
    Mat4f discrete;
    std::optional<Vec3f> spin_axis;
  };

  Mat4f nearest(const Mat3f& target) const;

  std::vector<Candidate> candidates_;
  Vec3f point_{};
  std::optional<Preview> previous_;
};

}  // namespace foundation_pose_nvidia::detail
