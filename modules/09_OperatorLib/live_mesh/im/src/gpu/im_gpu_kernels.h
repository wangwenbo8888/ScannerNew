// im_gpu_kernels.h -- kernel prototypes for the clean-room GPU rebuild
// (261207). Include from host code / tests; definitions live in the
// per-family .cu files. Layouts in im_gpu_types.h.
#pragma once
#include "im_gpu_types.h"

namespace imgpu {

// mc_shortv.cu device tables (uploaded by host at init)
// table upload implemented in mc_shortv.cu (same TU as the symbols)
void UploadHashParams(const HashParams& hp);  // gpu_globals.cu
void UploadMCTables(const unsigned int* edge, const int tri[256][16]);

// forward decls of bucket structs defined in the family files
struct KeyBucket;     // 128B  (blur_insert_keys.cu)
struct KeyBucket20;   // 240B  (blur_insert_keys.cu)

// reset_kernels.cu
__global__ void ResetBucketMutexKernel(int* p);
__global__ void ResetRemoveDumpHashBucketKernel(struct HashBucket* b, int* p0,
                                                int n);
struct HashBucket;  // 128B opaque (reset_kernels.cu)
__global__ void ResetCubeVerticesKernel(CubeVertex* cv, int n);
__global__ void ResetTriHashEntryKernel(HashEntry* he);
__global__ void ResetTriCubesKernel(int* p);
__global__ void ResetVertexCounterKernel(int* p0, int* p1, int n);
__global__ void ResetVertexHashKernel(VertexEntry* ve, int n);
__global__ void ResetSDKernel(PointRecord* vp, const float* src, int n);
__global__ void ResetNbrEntriesKernel(int* p, int n);
__global__ void CorrectTriangleCounterKernel(int* p);

// insert_tri_cubes.cu
__global__ void InsertTriCubesKernel(CubeTriangles* ct, TriEntry* te, int* cnt,
                                     int n);
__global__ void InsertTriCubesExtendKernel(CubeTriangles* ct, TriEntry* te,
                                           int* cnt, int base, int n);

// mc_shortv.cu
__global__ void MarchingCubesShortVKernel(void* mc, const CubeVertex* cv,
                                          const PointRecord* vp,
                                          CubeTriangles* ct, int n, float iso);
__global__ void MarchingCubesShortVExtendKernel(void* mc, const CubeVertex* cv,
                                                const PointRecord* vp,
                                                CubeTriangles* ct, int n,
                                                float iso, int dx, int dy,
                                                int dz, int cvOff);

// find_neighbors.cu
__global__ void FindNeighborsKernel(VertexEntry* ve, int* bucketCnt,
                                    float3* pos, float3* nrm,
                                    const PointRecord* card, CubeVertex* cv,
                                    void* dead, int n, float grid, int srcOff);
__global__ void FindNeighborsExtendZKernel(VertexEntry* ve, int* bucketCnt,
                                           float3* pos, float3* nrm,
                                           const PointRecord* card,
                                           CubeVertex* cv, void* dead, int n,
                                           float grid, int srcOff);
__global__ void FindNeighborsExtendXKernel(VertexEntry* ve, int* bucketCnt,
                                           float3* pos, float3* nrm,
                                           const PointRecord* card,
                                           CubeVertex* cv, void* dead, int n,
                                           float grid, int srcOff,
                                           int anchorSlot);
__global__ void FindNeighborsExtendYKernel(VertexEntry* ve, int* bucketCnt,
                                           float3* pos, float3* nrm,
                                           const PointRecord* card,
                                           CubeVertex* cv, void* dead, int n,
                                           float grid, int srcOff,
                                           int anchorSlot);

// interp_sd.cu (KeyBucket/KeyBucket20 defined there)
__global__ void InterpSDKernel(PointRecord* card, struct KeyBucket* kb,
                               struct KeyBucket20* kb20, float* out, int n,
                               float grid);

// blur_insert_keys.cu
__global__ void BlurVoxelPointsKernel(const VertexEntry* ve, const int* cnt,
                                      const float* pos, const float* nrm,
                                      PointRecord* card, int n, float grid);
__global__ void InsertCubeKeysKernel(struct KeyBucket* kb,
                                     struct KeyBucket20* kb20, int* ovfCnt,
                                     PointRecord* card, int n);
__global__ void ClearDumpCubesKernel(const struct KeyBucket* kb,
                                     const struct KeyBucket20* kb20,
                                     PointRecord* card);

// insert_frame_points.cu
__global__ void InsertFramePointsKernel(VertexEntry* ve, int* bucketCnt,
                                        float* pool, float* nrm,
                                        VertexEntry* vtxCounterAsVe, int cap,
                                        PointRecord* card, CubeVertex* cv,
                                        int n, float grid);

// compact_count.cu
__global__ void UpdateBucketVertexEntryKernel(VertexEntry* ve, int* cnt,
                                              int* refCnt);
__global__ void CountTraingleNumInHashKernel(const HashEntry* he, int* out);

// compact_utils.cu
__global__ void GetValidIdxsBackKernel(const int* a, const int* startArr,
                                       int n, int* cnt, int* out);
__global__ void GetInvalidIdxsFrontKernel(const int* a, const int* nArr,
                                          int n, int* cnt, int* out);
__global__ void GetValidTrianglesKernel(int* p1, int* triData, int* p2arr,
                                        int* cnt, int* out);
__global__ void ReSetInvalidTrianglesKernel(const int* idxs, const int* nArr,
                                            int3* tris);
__global__ void CounterVertexLeftKernel(const int* flags, int* out, int n);
__global__ void GetInvalidTrianglesKernel(float3* out, int3* tris,
                                          float3* pos, int* ids, int n);

// delete_reorganize.cu
__global__ void DeleteVerticesByKeyKernel(const uint64_t* keys, int n,
                                          int* mark, VertexEntry* ve,
                                          int* bucketCnt, int* dead);
__global__ void ReorganizeVerticesKernel(float* posA, float* posB, int n,
                                         int* ref, const int* limitArr,
                                         int* p6);
__global__ void ReorganizeTriKernel(HashEntry* he, int* p1, int* p2,
                                    int3* tris, int* idxs, int* tailCnt,
                                    int* posArr, int);

// clear_offset_reorg.cu
__global__ void ClearInvalidCubeTrianglePtrsKernel(HashEntry* he, int* p1,
                                                   int* p2, int3* tris,
                                                   int* tailCnt, int* idxs,
                                                   int*);
__global__ void DeleteVerticesOffsetByKeyKernel(const uint64_t* keys, int n,
                                                int* mark, VertexEntry* ve,
                                                int* bucketCnt, int3 offset,
                                                int* dead);
__global__ void ReOrgnizeVertexIdxsKernel(float* posA, float* posB, int* ref,
                                          int* p1, int n);

// delete_cubes.cu
__global__ void DeleteEmptyCubeTrianglesByKeyKernel(const uint64_t* keys,
                                                    int n, HashEntry* he,
                                                    int* out, int* outCnt,
                                                    int*, int*);
__global__ void DeleteEmptyCubeTrianglesKernel2(CubeTriangles* ct, int n,
                                                HashEntry* he, int* out,
                                                int* outCnt, int*, int*);

// delete_invalid_ext.cu
__global__ void DeleteInvalidTrianglesKernel(const int* flags, HashEntry* he,
                                             int3* tris, int* outV,
                                             int* cursor);
__global__ void DeleteVerticesExtByKeyKernel(const uint64_t* keys, int n,
                                             int* mark, VertexEntry* ve,
                                             int* bucketCnt, int* dead);

// insert_occupied.cu
__global__ void InsertOccupiedCubeTrianglesKernel(CubeTriangles* ct, int n,
                                                  HashEntry* he, int3* tris,
                                                  int* triCursor,
                                                  int* evictOut, int* evictCnt,
                                                  int* ovfOut, int* ovfCnt,
                                                  int cap);

}  // namespace imgpu
