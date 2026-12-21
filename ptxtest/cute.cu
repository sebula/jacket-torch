// CUTLASS's CuTe, as PyTorch's attention and GEMM kernels use it: a tiled copy through shared memory
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>
using namespace cute;

template <class T>
__global__ void tile_copy(T const* in, T* out) {
  __shared__ T smem[32 * 8];
  auto g_in = make_tensor(make_gmem_ptr(in), make_layout(make_shape(Int<32>{}, Int<8>{})));
  auto g_out = make_tensor(make_gmem_ptr(out), make_layout(make_shape(Int<32>{}, Int<8>{})));
  auto s = make_tensor(make_smem_ptr(smem), make_layout(make_shape(Int<32>{}, Int<8>{})));
  for (int i = threadIdx.x; i < size(s); i += blockDim.x) s(i) = g_in(i);
  __syncthreads();
  for (int i = threadIdx.x; i < size(s); i += blockDim.x) g_out(i) = s(i) * T(2);
}
template __global__ void tile_copy<cutlass::half_t>(cutlass::half_t const*, cutlass::half_t*);
template __global__ void tile_copy<cutlass::bfloat16_t>(cutlass::bfloat16_t const*, cutlass::bfloat16_t*);
template __global__ void tile_copy<float>(float const*, float*);
