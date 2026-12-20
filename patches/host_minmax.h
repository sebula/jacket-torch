/* nvcc gives host code min() and max() without a namespace; clang's CUDA mode has them for device code only.
   These are the host ones, for sources that count on nvcc's (bitsandbytes' gemm_4bit_simt.cu: switch (min(M, 8))).
   Given to the compiler with -include. Written here, from that description of nvcc's behaviour. */
#if defined(__cplusplus) && defined(__CUDA__)
#define JACKET_HOST_MINMAX(T) \
  __attribute__((host)) static inline T min(T a, T b) { return b < a ? b : a; } \
  __attribute__((host)) static inline T max(T a, T b) { return a < b ? b : a; }
JACKET_HOST_MINMAX(int)
JACKET_HOST_MINMAX(unsigned int)
JACKET_HOST_MINMAX(long)
JACKET_HOST_MINMAX(unsigned long)
JACKET_HOST_MINMAX(long long)
JACKET_HOST_MINMAX(unsigned long long)
JACKET_HOST_MINMAX(float)
JACKET_HOST_MINMAX(double)
#undef JACKET_HOST_MINMAX
#endif
