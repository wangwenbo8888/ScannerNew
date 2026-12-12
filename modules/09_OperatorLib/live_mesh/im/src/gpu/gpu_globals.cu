// gpu_globals.cu -- single definition of the constant-memory parameter
// block shared by all kernels (one __constant__ per module; must live in
// exactly one translation unit).
#include "im_gpu_types.h"

namespace imgpu {
__device__ __constant__ HashParams c_hashParams;

void UploadHashParams(const HashParams& hp) {
    cudaMemcpyToSymbol(c_hashParams, &hp, sizeof(HashParams));
}
}  // namespace imgpu
