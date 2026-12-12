// reset_kernels.cu -- clean-room reimplementation of the 10 trivial
// reset/correct kernels (PTX e00/e01/e02/e03/e05/e08/e11; 261207 decode).
// Every bound, stride and stored value is copied verbatim from PTX.
#include "im_gpu_types.h"

namespace imgpu {

// e00: mutex array -> -2 over c_hashParams.bucketsMutex
__global__ void ResetBucketMutexKernel(int* p) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         i < c_hashParams.bucketsMutex;
         i += (int)(gridDim.x * blockDim.x))
        p[i] = -2;
}

// e00: per-bucket {cnt@0 = 0, head@+4 = -1}; thread 0 also zeroes p0[0].
// Note: only the first 8 bytes of each 128-byte bucket are written
// (PTX stores one v2.u32) -- copy exactly, do not "complete" it.
__global__ void ResetRemoveDumpHashBucketKernel(HashBucket* b, int* p0,
                                                int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) *p0 = 0;
    for (; i < n; i += (int)(gridDim.x * blockDim.x)) {
        b[i].cnt = 0;
        b[i].head = -1;
    }
}

// e01: CubeVertex[i].idx = -1 (20-byte stride, first word only)
__global__ void ResetCubeVerticesKernel(CubeVertex* cv, int n) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(gridDim.x * blockDim.x))
        cv[i].idx = -1;
}

// e01: HashEntry reset over c_hashParams.bucketsMain * 10 entries (40B):
// {key=0(8B), cnt(+8)=0, m2(+12)=-2, v(+16..+32) = -3 x5}
__global__ void ResetTriHashEntryKernel(HashEntry* he) {
    const int n = c_hashParams.bucketsMain * 10;
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(gridDim.x * blockDim.x)) {
        he[i].key = 0ull;
        he[i].cnt = 0;
        he[i].m2 = -2;
        he[i].v[0] = he[i].v[1] = he[i].v[2] = he[i].v[3] = he[i].v[4] = -3;
    }
}

// e02: literal 100000 counters -> 0
__global__ void ResetTriCubesKernel(int* p) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < 100000;
         i += (int)(gridDim.x * blockDim.x))
        p[i] = 0;
}

// e02: thread 0 zeroes p0[0]; array p1 -> 0 over n
__global__ void ResetVertexCounterKernel(int* p0, int* p1, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) *p0 = 0;
    for (; i < n; i += (int)(gridDim.x * blockDim.x)) p1[i] = 0;
}

// e03: VertexEntry array (n buckets x 20 slots, 16B each) -> {key=0,-1,-1}
__global__ void ResetVertexHashKernel(VertexEntry* ve, int n) {
    const int total = n * 20;
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += (int)(gridDim.x * blockDim.x)) {
        ve[i].key = 0ull;
        ve[i].idxA = -1;
        ve[i].idxB = -1;
    }
}

// e08: seed the card's sd slots from the w pair:
// vp[i].w1(+8) = src[2i]; vp[i].w2(+28) = src[2i+1]
__global__ void ResetSDKernel(PointRecord* vp, const float* src, int n) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(gridDim.x * blockDim.x)) {
        vp[i].w1 = src[2 * i];
        vp[i].w2 = src[2 * i + 1];
    }
}

// e11: int array -> -1 over n
__global__ void ResetNbrEntriesKernel(int* p, int n) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(gridDim.x * blockDim.x))
        p[i] = -1;
}

// e05: one thread only. PTX guard: (ntid.x*ctaid.x) == (-tid.x), which
// holds iff blockIdx.x == 0 && threadIdx.x == 0 (sign argument).
__global__ void CorrectTriangleCounterKernel(int* p) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (p[0] > c_hashParams.capB) p[0] = c_hashParams.capB;
    }
}

}  // namespace imgpu
