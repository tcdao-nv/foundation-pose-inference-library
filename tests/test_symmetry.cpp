/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "foundation_pose_nvidia/exception.hpp"
#include "math_utils.hpp"
#include "symmetry.hpp"

namespace {
using namespace foundation_pose_nvidia;
using namespace foundation_pose_nvidia::detail;

void expectPose(const Mat4f& actual, const Mat4f& expected) {
  for (std::size_t i = 0; i < actual.values.size(); ++i) {
    if (!(std::abs(actual.values[i] - expected.values[i]) < 1e-5f)) {
      throw std::runtime_error("Unexpected pose or non-finite value");
    }
  }
}

Mat4f spin(Vec3f axis, float angle, Vec3f point = {}) {
  const auto r = so3Exp(normalize(axis) * angle);
  return makeTransform(r, point - multiply(r, point));
}

void rejects(auto call) {
  try {
    call();
  } catch (const FoundationPoseError&) {
    return;
  }
  throw std::runtime_error("Invalid symmetry or pose was accepted");
}

SymmetryStabilizer axes(std::vector<std::string> specs, Vec3f center = {}) {
  return SymmetryStabilizer::fromAxes(specs, center);
}

void testCarryAndReset() {
  const Vec3f z{0, 0, 1};
  const Vec3f center{0.01f, -0.02f, 0};
  const Mat4f first = makeTransform(rotationZ(0.2f), {0, 0.1f, 1});
  const std::array turns{spin(z, kPi / 2, center), spin(z, kPi, center),
                         spin(z, -kPi / 2, center)};
  SymmetryStabilizer filter(turns, {}, {});
  expectPose(filter.report(first, true), first);
  const auto other = multiply(first, turns[0]);
  expectPose(filter.report(other, true), first);
  // A real 90-degree turn during tracking must survive the chosen convention.
  expectPose(filter.report(multiply(other, turns[0]), false), other);
  // Re-register against the *latest* output, not the first observation.
  expectPose(filter.report(first, true), other);
  for (int i = 0; i < 500; ++i) expectPose(filter.report(first, false), other);
  filter.reset();
  expectPose(filter.report(first, true), first);
  expectPose(filter.report(other, true), first);
  auto invalid = first;
  invalid(2, 3) = 0;
  rejects([&] { filter.report(invalid, false); });
  rejects([&] { filter.reset(invalid); });
  invalid = first;
  invalid(0, 0) = 2;
  rejects([&] { filter.report(invalid, true); });
  // Discard a valid preview as though storing its GPU seed failed.
  expectPose(filter.preview(first, true).pose, first);
  expectPose(filter.report(other, false), first);
  expectPose(filter.report(other, true), first);
  filter.reset(other);
  expectPose(filter.report(first, false), first);
  filter.reset(other);
  expectPose(filter.report(first, true), other);
  SymmetryStabilizer disabled;
  expectPose(disabled.report(first, true), first);
  expectPose(disabled.report(other, true), other);
}

void testAxisStrings() {
  const auto first = makeTransform(Mat3f::identity(), {0, 0, 1});
  const Vec3f center{0.1f, -0.2f, 0.03f};
  const Vec3f x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
  auto box = axes({"x_180", "y_180"}, center);
  box.reset(first);
  for (Vec3f a : {x, y, z}) {
    expectPose(box.report(multiply(first, spin(a, kPi, center)), true), first);
  }
  // z_90 is a single +90 degree alternative around the supplied point.
  const auto turn = spin(z, kPi / 2, center);
  auto quarter = axes({"z_90", "z_-270", "z_450"}, center);
  quarter.reset(first);
  expectPose(quarter.report(multiply(first, inverseRigid(turn)), true), first);
  const auto forward = multiply(first, turn);
  expectPose(quarter.report(forward, true), forward);
  auto full_set = axes({"z_90", "z_180", "z_270"}, center);
  full_set.reset(first);
  expectPose(full_set.report(forward, true), first);
  auto half = axes({"z_180"}, center);
  for (float angle : {kPi / 2, -kPi / 2}) {
    half.reset(first);
    auto tied = makeTransform(rotationZ(angle), {0, 0, 1});
    expectPose(half.report(tied, true), tied);
  }
  auto fine = axes({"z_0.01"}, center);
  fine.reset(first);
  expectPose(fine.report(multiply(first, spin(z, -kPi / 18000, center)), true), first);

  // Exercise all placements of the free spin in Rz Ry Rx at off-grid angles.
  for (int i = 0; i < 3; ++i) {
    std::vector<std::string> specs{"x_90", "y_90", "z_90"};
    specs[i].replace(2, 2, "full");
    auto mixed = axes(specs, center);
    mixed.reset(first);
    const auto rx = spin(x, i == 0 ? 0.24f : kPi / 2, center);
    const auto ry = spin(y, i == 1 ? 0.24f : kPi / 2, center);
    const auto rz = spin(z, i == 2 ? 0.24f : kPi / 2, center);
    const auto s = multiply(rz, multiply(ry, rx));
    expectPose(mixed.report(multiply(first, inverseRigid(s)), true), first);
  }
  if (axes({}).enabled() || axes({"y_360"}).enabled()) {
    throw std::runtime_error("Identity-only shorthand should disable stabilization");
  }
}

void testInvalidAdjustedPose() {
  const auto first = makeTransform(Mat3f::identity(), {0, 0, 1});
  const auto flipped = spin({0, 1, 0}, kPi, {0, 0, 0.1f});
  auto filter = axes({"y_180"}, {0, 0, 0.1f});
  filter.reset(first);
  auto raw = multiply(first, flipped);
  raw(2, 3) = 0.1f;  // The selected correction would put the origin behind the camera.
  rejects([&] { filter.report(raw, true); });
  expectPose(filter.report(first, false), first);
  expectPose(filter.report(multiply(first, flipped), true), first);
}

void testContinuousAndCombined() {
  const Vec3f axis{1, -2, 3};
  const Vec3f point{0.03f, 0.01f, -0.02f};
  const auto first = makeTransform(so3Exp({0.1f, -0.2f, 1.0f}), {0.1f, 0.2f, 1.5f});
  SymmetryStabilizer continuous({}, axis, point);
  expectPose(continuous.report(first, true), first);
  for (float a : {0.0f, -1.4f, 0.123f, kPi, -0.4f}) {
    expectPose(continuous.report(multiply(first, spin(axis, a, point)), true), first);
  }
  // A spinning cylinder with interchangeable ends has both a flip and free spin.
  const Vec3f z{0, 0, 3};
  const std::array flip{spin({1, 0, 0}, kPi, point)};
  SymmetryStabilizer combined(flip, z, point);
  const auto s = multiply(spin(z, 0.7f, point), flip[0]);
  expectPose(combined.report(first, true), first);
  expectPose(combined.report(multiply(first, inverseRigid(s)), true), first);
  // When the axis is reversed, all spin angles tie and identity wins.
  SymmetryStabilizer axial({}, z, point);
  expectPose(axial.report(first, true), first);
  const auto reversed = multiply(first, flip[0]);
  expectPose(axial.report(reversed, true), reversed);
}

void testInvalidInputs() {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  for (auto spec : {"z", "y_", "z_fullx", "Z_90", "w_90", "x_10x", "x_nan", "z_inf"}) {
    rejects([&] { axes({spec}); });
  }
  rejects([] { axes({"z_full", "x_full"}); });
  rejects([&] { axes({"x_180"}, {nan, 0, 0}); });
  rejects([] { axes(std::vector<std::string>(65, "z_180")); });
  rejects([] {
    std::vector<std::string> specs;
    for (std::string prefix : {"x_", "y_", "z_"}) {
      for (int angle = 1; angle <= 16; ++angle) specs.push_back(prefix + std::to_string(angle));
    }
    axes(specs);
  });
  rejects([] { SymmetryStabilizer({}, Vec3f{}, {}); });
  rejects([] { SymmetryStabilizer({}, {}, Vec3f{}); });
  rejects([&] { SymmetryStabilizer({}, Vec3f{nan, 0, 0}, {}); });
  rejects([&] { SymmetryStabilizer({}, Vec3f{1, 0, 0}, Vec3f{0, 0, nan}); });
  std::array transforms{Mat4f::identity()};
  auto construct = [&] { SymmetryStabilizer(transforms, {}, {}); };
  transforms[0](0, 0) = -1;
  rejects(construct);
  transforms[0](0, 0) = 1.5f;
  rejects(construct);
  transforms[0](0, 0) = 1;
  transforms[0](3, 1) = 0.1f;
  rejects(construct);
  transforms[0](3, 1) = 0;
  transforms[0](1, 3) = nan;
  rejects(construct);
}
}  // namespace

int main() {
  try {
    testCarryAndReset();
    testAxisStrings();
    testInvalidAdjustedPose();
    testContinuousAndCombined();
    testInvalidInputs();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
