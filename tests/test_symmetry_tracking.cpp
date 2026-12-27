/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Exercise the real centered CUDA seed with deterministic network outputs.
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

#include "foundation_pose_nvidia/exception.hpp"
#include "foundation_pose_nvidia/foundation_pose.hpp"

namespace {
namespace fp = foundation_pose_nvidia;

void expect(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void rejects(auto call) {
  try {
    call();
  } catch (const fp::FoundationPoseError&) {
    return;
  }
  throw std::runtime_error("Expected a pose or configuration error");
}

void near(const fp::Mat4f& a, const fp::Mat4f& b) {
  for (int i = 0; i < 16; ++i) {
    expect(std::abs(a.values[i] - b.values[i]) < 3e-6f, "Unexpected pose or seed");
  }
}

struct Runner final : fp::IInferenceRunner {
  std::array<float, 3> shift{};
  float score = 0.75f;

  void enqueueRefine(const float*, const float*, float* dt, float* dr, int batch,
                     cudaStream_t stream) override {
    expect(batch == 1, "Expected one hypothesis");
    fp::checkCuda(cudaMemcpyAsync(dt, shift.data(), 3 * sizeof(float), cudaMemcpyHostToDevice,
                                  stream), "test translation");
    fp::checkCuda(cudaMemsetAsync(dr, 0, 3 * sizeof(float), stream), "test rotation");
  }

  void enqueueScore(const float*, const float*, float* out, int batch,
                    cudaStream_t stream) override {
    expect(batch == 1, "Expected one hypothesis");
    fp::checkCuda(cudaMemcpyAsync(out, &score, sizeof(score), cudaMemcpyHostToDevice,
                                  stream), "test score");
  }
};

struct Renderer final : fp::IRenderer {
  // The mock runner ignores both network inputs.
  void render(const fp::DeviceMesh&, const float*, const float*, int batch,
              fp::CameraIntrinsics, int, int, float3* rgb, float3* xyz,
              cudaStream_t stream) override {
    const auto bytes = batch * 160 * 160 * sizeof(float3);
    fp::checkCuda(cudaMemsetAsync(rgb, 0, bytes, stream), "test RGB");
    fp::checkCuda(cudaMemsetAsync(xyz, 0, bytes, stream), "test XYZ");
  }
};

void testTracking() {
  fp::Config config;
  config.n_hypotheses = config.batch_size = 1;
  config.max_image_width = config.max_image_height = 64;
  config.input_width = config.input_height = 160;
  fp::Mesh mesh;
  mesh.vertices = {{0, 0, -.2f}, {.1f, 0, -.2f}, {.1f, .08f, -.2f}, {0, .08f, -.2f}};
  mesh.faces = {{0, 1, 2}, {0, 2, 3}};
  const auto model = fp::preprocessMesh(mesh, config);
  auto runner = std::make_unique<Runner>();
  auto& network = *runner;
  fp::FoundationPose est(model, {}, std::move(runner), std::make_unique<Renderer>(), config);
  const fp::CameraIntrinsics camera{192, 192, 31.5f, 31.5f};
  const std::vector<std::uint8_t> rgb(64 * 64 * 3, 127), mask(64 * 64, 255);
  const std::vector<float> depth(64 * 64, 1.0f);
  auto registerFrame = [&](int n = 0) {
    return est.registerFrame(rgb.data(), depth.data(), mask.data(), 64, 64, camera, n);
  };
  auto track = [&](int n = 0) {
    return est.trackFrame(rgb.data(), depth.data(), 64, 64, camera, n);
  };

  rejects([&] { est.rawPose(); });
  const auto raw = registerFrame().pose;
  near(est.rawPose(), raw);

  // A half turn about the center of a plate with an off-axis CAD origin.
  auto anchor = raw;
  for (int r = 0; r < 3; ++r) {
    anchor(r, 3) += .1f * raw(r, 0) + .08f * raw(r, 1);
    anchor(r, 0) *= -1;
    anchor(r, 1) *= -1;
  }
  est.setSymmetryAxes({"z_180"});
  est.resetTracking(anchor);
  near(track().pose, anchor);
  near(est.rawPose(), anchor);
  const auto result = registerFrame();
  near(result.pose, anchor);
  expect(result.score == network.score, "Score changed");
  near(est.rawPose(), raw);
  fp::FoundationPose moved(std::move(est));
  est = std::move(moved);
  near(track().pose, anchor);
  near(est.rawPose(), raw);  // Zero refinements read the actual device seed.

  rejects([&] { est.setSymmetryAxes({"z_180oops"}); });
  rejects([&] { est.resetTracking(fp::Mat4f{}); });
  network.shift[2] = -100;  // Put the origin behind the camera.
  rejects([&] { track(1); });
  rejects([&] { registerFrame(1); });
  near(est.rawPose(), raw);
  near(track().pose, anchor);
  near(est.rawPose(), raw);
  near(registerFrame().pose, anchor);

  // After a 0.9 m shift the origin would be 0.1 m in front of the camera
  // while the plate itself would be 0.1 m behind it. Reject this seed too.
  auto reference = fp::Mat4f::identity();
  reference(2, 3) = 1;
  est.resetTracking(reference);
  network.shift[2] = -0.9f / (model.diameter * 0.5f);
  rejects([&] { track(1); });
  near(track().pose, reference);
  near(est.rawPose(), reference);
  est.resetTracking(anchor);
  near(registerFrame().pose, anchor);
  est.setSymmetryAxes({});
  near(track().pose, raw);
  est.resetTracking();
  rejects([&] { track(); });
  rejects([&] { est.rawPose(); });
  near(registerFrame().pose, raw);
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  try {
    testTracking();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
