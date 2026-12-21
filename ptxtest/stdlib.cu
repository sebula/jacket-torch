// what PyTorch's kernels use from the host's C++ library: std types in kernel names, numeric_limits, cmath,
// half and bfloat16
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <array>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T, typename Shape>
__global__ void scale(T* p, int64_t n, Shape s) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = static_cast<float>(p[i]) * std::get<1>(s) + std::get<0>(s);
  v = std::isfinite(v) ? std::fmin(std::exp(v), std::numeric_limits<float>::max()) : 0.f;
  p[i] = static_cast<T>(v);
}

template <typename T, size_t N>
__global__ void sum(const std::array<T, N> a, float* out) {
  float s = 0;
  for (size_t k = 0; k < N; ++k) s += static_cast<float>(a[k]);
  out[threadIdx.x] = std::is_same<T, __half>::value ? -s : s;
}

template __global__ void scale<float, std::tuple<int, float>>(float*, int64_t, std::tuple<int, float>);
template __global__ void scale<__half, std::tuple<int, float>>(__half*, int64_t, std::tuple<int, float>);
template __global__ void scale<__nv_bfloat16, std::tuple<int, float>>(__nv_bfloat16*, int64_t, std::tuple<int, float>);
template __global__ void sum<__half, 4>(const std::array<__half, 4>, float*);
template __global__ void sum<double, 3>(const std::array<double, 3>, float*);
