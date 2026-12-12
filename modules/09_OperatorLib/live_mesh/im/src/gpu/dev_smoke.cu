// dev_smoke.cu -- device execution smoke test: launches three
// representative kernels on the GTX 1060 and checks hand-computed
// expectations. Usage: dev_smoke.exe
#include "im_gpu_types.h"
#include "im_gpu_kernels.h"
// host tables from the CPU rebuild (verbatim DLL extract)
#include "../im_mc_tables.cpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace imgpu;

#define CUDAOK(x)                                                    \
    do {                                                             \
        cudaError_t e = (x);                                         \
        if (e != cudaSuccess) {                                      \
            std::printf("CUDA FAIL %s: %s\n", #x,                    \
                        cudaGetErrorString(e));                      \
            return 1;                                                \
        }                                                            \
    } while (0)

static int UploadHashParams() {
    // small test geometry: 4 buckets is enough for the ve hash tests
    HashParams hp{};
    hp.bucketsMain = 4;
    hp.bucketsMutex = 4;
    hp.grid = 1;
    hp.capA = 1000;
    hp.capB = 1000;
    hp.cntB = 0;
    hp.cntC = 0;
    hp.veBuckets = 4;
    hp.veBuckets2 = 4;
    UploadHashParams(hp);
    return 0;
}

// ---- test 1: InsertTriCubes registry ----
static int TestInsertTriCubes() {
    const int n = 3;
    CubeTriangles hct[n] = {};
    // cube (1,1,1): two A triangles, one B; cube (2,1,1): one A;
    // empty slot
    hct[0].key = PackCubeHost(1, 1, 1);
    hct[0].tri[0][0]=5; hct[0].tri[0][1]=6; hct[0].tri[0][2]=7;
    hct[0].tri[1][0]=8; hct[0].tri[1][1]=9; hct[0].tri[1][2]=10;
    hct[0].tri[3][0]=11; hct[0].tri[3][1]=12; hct[0].tri[3][2]=13;
    hct[1].key = PackCubeHost(2, 1, 1);
    hct[1].tri[0][0]=20; hct[1].tri[0][1]=21; hct[1].tri[0][2]=22;
    hct[2].key = 0;
    CubeTriangles* dct; CUDAOK(cudaMalloc(&dct, sizeof(hct)));
    CUDAOK(cudaMemcpy(dct, hct, sizeof(hct), cudaMemcpyHostToDevice));
    TriEntry* dte; CUDAOK(cudaMalloc(&dte, 100000 * 40 * sizeof(TriEntry)));
    int* dcnt; CUDAOK(cudaMalloc(&dcnt, 100000 * sizeof(int)));
    CUDAOK(cudaMemset(dcnt, 0, 100000 * sizeof(int)));
    InsertTriCubesKernel<<<1, 32>>>(dct, dte, dcnt, n);
    CUDAOK(cudaDeviceSynchronize());
    // verify: exactly 2 registered entries with the right keys/idx
    TriEntry* hte = (TriEntry*)malloc(100000 * 40 * sizeof(TriEntry));
    CUDAOK(cudaMemcpy(hte, dte, 100000 * 40 * sizeof(TriEntry),
                      cudaMemcpyDeviceToHost));
    int found = 0, okKeys = 0;
    for (int k = 0; k < 100000 * 40 && found < 2; ++k) {
        if ((int64_t)hte[k].key >= 1) {
            ++found;
            if ((hte[k].key == hct[0].key && hte[k].triIdx == 0) ||
                (hte[k].key == hct[1].key && hte[k].triIdx == 1))
                ++okKeys;
        }
    }
    cudaFree(dct); cudaFree(dte); cudaFree(dcnt); free(hte);
    std::printf("InsertTriCubes: found=%d okKeys=%d -> %s\n", found, okKeys,
                found == 2 && okKeys == 2 ? "PASS" : "FAIL");
    return (found == 2 && okKeys == 2) ? 0 : 1;
}

// ---- test 2: MC ShortV single cube with a sign-crossing plane ----
static int TestMC() {
    // one card at cube (0,0,0); the cv block carries sds with a crossing
    const int n = 1;
    PointRecord hvp[n] = {};
    hvp[0].key = PackCubeHost(3, 2, 1);
    hvp[0].w1 = -0.5f;  // valid A
    hvp[0].w2 = 1000000.0f;  // invalid B
    CubeVertex hcv[16] = {};
    // corner sds: slots 0..7 -> case with bits (slot order: c1 bit0,
    // c2 bit1, c3 bit2, c0 bit3, c5 bit4, c6 bit5, c7 bit6, c4 bit7):
    // make slots 0..3 negative (case = 1+2+4+8 = 15) -> classic MC case
    for (int s = 0; s < 4; ++s) { hcv[s].sd = -1.f; hcv[s].idx = 10 + s; }
    for (int s = 4; s < 8; ++s) { hcv[s].sd = 1.f; hcv[s].idx = 20 + s; }

    PointRecord* dvp; CUDAOK(cudaMalloc(&dvp, sizeof(hvp)));
    CubeVertex* dcv; CUDAOK(cudaMalloc(&dcv, sizeof(hcv)));
    CubeTriangles* dct; CUDAOK(cudaMalloc(&dct, sizeof(CubeTriangles)));
    CUDAOK(cudaMemcpy(dvp, hvp, sizeof(hvp), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dcv, hcv, sizeof(hcv), cudaMemcpyHostToDevice));
    MarchingCubesShortVKernel<<<1, 32>>>(nullptr, dcv, dvp, dct, n, 0.f);
    CUDAOK(cudaDeviceSynchronize());
    CubeTriangles hout;
    CUDAOK(cudaMemcpy(&hout, dct, sizeof(hout), cudaMemcpyDeviceToHost));
    // case 15 -> edges 0,3,8,9 cross (standard table row) -> triangle(s)
    int trisA = 0;
    for (int k = 0; k < 3; ++k)
        if (hout.tri[k][0] >= 0) ++trisA;
    bool bInvalid = hout.tri[3][0] == -1;
    cudaFree(dvp); cudaFree(dcv); cudaFree(dct);
    std::printf("MC case15: trisA=%d (expect >0), B-mark=%d -> %s\n", trisA,
                (int)bInvalid,
                trisA > 0 && bInvalid ? "PASS" : "FAIL(check)");
    return (trisA > 0 && bInvalid) ? 0 : 1;
}

// ---- test 3: FindNeighbors base on two stacked cards ----
static int TestFindNeighbors() {
    // card0 at (0,0,0) with n1 = +y; card1 at (0,1,0) (its corner-1
    // neighbor) registered in the ve hash with a vertex whose normal
    // aligns with n1 (dot > 1e-6) -> corner 1 must be fed from card1
    const int n = 2;
    PointRecord hcard[n] = {};
    hcard[0].key = PackCubeHost(3, 2, 1);
    hcard[0].w1 = -0.5f; hcard[0].n1[0] = 0.f; hcard[0].n1[1] = 1.f;
    hcard[0].n1[2] = 0.f;
    hcard[0].w2 = 1000000.f;
    hcard[1].key = PackCubeHost(3, 3, 1);
    hcard[1].w1 = 0.7f; hcard[1].n1[0] = 0.f; hcard[1].n1[1] = 1.f;
    hcard[1].n1[2] = 0.f;
    hcard[1].w2 = 1000000.f;

    // ve: bucket b = hash(0,1,0) mod 4, one entry {key, idxA=7, idxB=-1}
    VertexEntry hve[4 * 20];
    for (auto& e : hve) { e.key = 0; e.idxA = -1; e.idxB = -1; }
    int b1 = PosModBucketHost(HashCubeHost(3, 3, 1), 4);
    hve[b1 * 20 + 0].key = hcard[1].key;
    hve[b1 * 20 + 0].idxA = 7;
    int hcnt[4] = {0, 0, 0, 0};
    hcnt[b1] = 1;

    // pos/nrm vertex arrays: vertex 7 at (0, 1.05, 0) with +y normal
    float hpos[8 * 3] = {}, hnrm[8 * 3] = {};
    hpos[7 * 3 + 0] = 3.f; hpos[7 * 3 + 1] = 3.05f; hpos[7 * 3 + 2] = 1.f;
    hnrm[7 * 3 + 1] = 1.f;

    // cv: anchor copy source needs cv[0].idx >= 0 (source anchor valid)
    CubeVertex hcv[16 * 2] = {};
    hcv[0].idx = 5; hcv[0].sd = -0.5f;
    hcv[0].n[1] = 1.f;
    hcv[8].idx = -1;

    VertexEntry* dve; CUDAOK(cudaMalloc(&dve, sizeof(hve)));
    int* dcnt; CUDAOK(cudaMalloc(&dcnt, sizeof(hcnt)));
    float* dpos; CUDAOK(cudaMalloc(&dpos, sizeof(hpos)));
    float* dnrm; CUDAOK(cudaMalloc(&dnrm, sizeof(hnrm)));
    PointRecord* dcard; CUDAOK(cudaMalloc(&dcard, sizeof(hcard)));
    CubeVertex* dcv; CUDAOK(cudaMalloc(&dcv, sizeof(hcv)));
    CUDAOK(cudaMemcpy(dve, hve, sizeof(hve), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dcnt, hcnt, sizeof(hcnt), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dpos, hpos, sizeof(hpos), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dnrm, hnrm, sizeof(hnrm), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dcard, hcard, sizeof(hcard), cudaMemcpyHostToDevice));
    CUDAOK(cudaMemcpy(dcv, hcv, sizeof(hcv), cudaMemcpyHostToDevice));
    FindNeighborsKernel<<<1, 32>>>(dve, dcnt, (float3*)dpos, (float3*)dnrm,
                                   dcard, dcv, nullptr, n, 1.0f, 0);
    CUDAOK(cudaDeviceSynchronize());
    CubeVertex hout[32];
    CUDAOK(cudaMemcpy(hout, dcv, 32 * sizeof(CubeVertex),
                      cudaMemcpyDeviceToHost));
    bool fed = hout[1].idx == 7;
    // sd = (pos - grid*(0,1,0)) . nrm = (1.05-1) * 1 = 0.05
    bool sdOk = fed && (hout[1].sd > 0.049f && hout[1].sd < 0.051f);
    cudaFree(dve); cudaFree(dcnt); cudaFree(dpos); cudaFree(dnrm);
    cudaFree(dcard); cudaFree(dcv);
    std::printf("FindNeighbors: corner1.idx=%d sd=%.4f -> %s\n",
                hout[1].idx, hout[1].sd, fed && sdOk ? "PASS" : "FAIL");
    return (fed && sdOk) ? 0 : 1;
}

// ---- test 4: InsertOccupied -> Count -> DeleteByKey roundtrip ----
static int TestOccupiedRoundtrip() {
    // small hash: bucketsMain = 4
    const int nrec = 2;
    CubeTriangles hct[nrec] = {};
    hct[0].key = PackCubeHost(5, 6, 7);
    hct[0].tri[0][0] = 1; hct[0].tri[0][1] = 2; hct[0].tri[0][2] = 3;
    // unused slots padded with head -1 (what the MC kernels write)
    hct[0].tri[1][0] = -1; hct[0].tri[2][0] = -1;
    hct[0].tri[3][0] = -1; hct[0].tri[4][0] = -1; hct[0].tri[5][0] = -1;
    hct[1].key = PackCubeHost(8, 9, 10);
    hct[1].tri[3][0] = 4; hct[1].tri[3][1] = 5; hct[1].tri[3][2] = 6;
    hct[1].tri[0][0] = -1; hct[1].tri[1][0] = -1; hct[1].tri[2][0] = -1;
    hct[1].tri[4][0] = -1; hct[1].tri[5][0] = -1;
    CubeTriangles* dct;
    CUDAOK(cudaMalloc(&dct, sizeof(hct)));
    CUDAOK(cudaMemcpy(dct, hct, sizeof(hct), cudaMemcpyHostToDevice));
    HashEntry* dhe;
    CUDAOK(cudaMalloc(&dhe, 4 * 10 * sizeof(HashEntry)));
    // reset entries to the e01-reset shape
    HashEntry hhe[4 * 10];
    for (auto& e : hhe) {
        e.key = 0; e.cnt = 0; e.m2 = -2;
        e.v[0] = e.v[1] = e.v[2] = e.v[3] = e.v[4] = -3;
    }
    CUDAOK(cudaMemcpy(dhe, hhe, sizeof(hhe), cudaMemcpyHostToDevice));
    int3* dtris; CUDAOK(cudaMalloc(&dtris, 16 * sizeof(int3)));
    int* dcur; CUDAOK(cudaMalloc(&dcur, sizeof(int)));
    CUDAOK(cudaMemset(dcur, 0, sizeof(int)));
    int *doutA, *doutB, *doutC, *dcnt2;
    CUDAOK(cudaMalloc(&doutA, 64 * sizeof(int)));
    CUDAOK(cudaMalloc(&doutB, 64 * sizeof(int)));
    CUDAOK(cudaMalloc(&doutC, 64 * sizeof(int)));
    CUDAOK(cudaMalloc(&dcnt2, sizeof(int)));
    CUDAOK(cudaMemset(dcnt2, 0, sizeof(int)));
    InsertOccupiedCubeTrianglesKernel<<<1, 32>>>(dct, nrec, dhe, dtris,
                                                 dcur, doutA, dcnt2, doutB,
                                                 dcnt2, 16);
    CUDAOK(cudaDeviceSynchronize());
    // count: expect 2 (one A-group + one B-group slot)
    int* dcnt; CUDAOK(cudaMalloc(&dcnt, sizeof(int)));
    CUDAOK(cudaMemset(dcnt, 0, sizeof(int)));
    CountTraingleNumInHashKernel<<<1, 4>>>(dhe, dcnt);
    CUDAOK(cudaDeviceSynchronize());
    int hcount = -1;
    CUDAOK(cudaMemcpy(&hcount, dcnt, sizeof(int), cudaMemcpyDeviceToHost));
    // delete both keys
    uint64_t hkeys[2] = {hct[0].key, hct[1].key};
    uint64_t* dkeys; CUDAOK(cudaMalloc(&dkeys, sizeof(hkeys)));
    CUDAOK(cudaMemcpy(dkeys, hkeys, sizeof(hkeys), cudaMemcpyHostToDevice));
    int* dout2; CUDAOK(cudaMalloc(&dout2, 64 * sizeof(int)));
    int* dcur2; CUDAOK(cudaMalloc(&dcur2, sizeof(int)));
    CUDAOK(cudaMemset(dcur2, 0, sizeof(int)));
    DeleteEmptyCubeTrianglesByKeyKernel<<<1, 32>>>(dkeys, 2, dhe, dout2,
                                                   dcur2, nullptr, nullptr);
    CUDAOK(cudaDeviceSynchronize());
    // after delete: count must be 0 and entries reset (key=0)
    CUDAOK(cudaMemset(dcnt, 0, sizeof(int)));
    CountTraingleNumInHashKernel<<<1, 4>>>(dhe, dcnt);
    CUDAOK(cudaDeviceSynchronize());
    int hcount2 = -1;
    CUDAOK(cudaMemcpy(&hcount2, dcnt, sizeof(int), cudaMemcpyDeviceToHost));
    HashEntry hhe2[4 * 10];
    CUDAOK(cudaMemcpy(hhe2, dhe, sizeof(hhe2), cudaMemcpyDeviceToHost));
    bool reset = true;
    for (int k = 0; k < 4 * 10; ++k)
        if ((int64_t)hhe2[k].key >= 1) reset = false;
    cudaFree(dct); cudaFree(dhe); cudaFree(dtris); cudaFree(dcur);
    cudaFree(doutA); cudaFree(doutB); cudaFree(doutC); cudaFree(dcnt);
    cudaFree(dkeys); cudaFree(dout2); cudaFree(dcur2);
    bool ok = (hcount == 2) && (hcount2 == 0) && reset;
    std::printf("OccupiedRoundtrip: count=%d after=%d reset=%d -> %s\n",
                hcount, hcount2, (int)reset, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---- test 5: InsertTriCubes + Extend MERGE (register base key, then
// feed a duplicate-key record through Extend; expect consumption) ----
static int TestExtendMerge() {
    CubeTriangles hct[2] = {};
    hct[0].key = PackCubeHost(9, 9, 9);
    hct[0].tri[0][0] = 1; hct[0].tri[0][1] = 2; hct[0].tri[0][2] = 3;
    // unused slot heads padded -1 (the MC kernel contract)
    hct[0].tri[1][0] = -1; hct[0].tri[2][0] = -1;
    hct[0].tri[3][0] = -1; hct[0].tri[4][0] = -1; hct[0].tri[5][0] = -1;
    // record 1 = SAME key (as an Extend region would produce)
    hct[1].key = PackCubeHost(9, 9, 9);
    hct[1].tri[0][0] = 7; hct[1].tri[0][1] = 8; hct[1].tri[0][2] = 9;
    hct[1].tri[1][0] = 10; hct[1].tri[1][1] = 11; hct[1].tri[1][2] = 12;
    hct[1].tri[2][0] = -1;
    hct[1].tri[3][0] = -1; hct[1].tri[4][0] = -1; hct[1].tri[5][0] = -1;
    CubeTriangles* dct; CUDAOK(cudaMalloc(&dct, sizeof(hct)));
    // host call passes base=1 for record 1 (simulating region offset 0)
    CUDAOK(cudaMemcpy(dct, hct, sizeof(hct), cudaMemcpyHostToDevice));
    TriEntry* dte; CUDAOK(cudaMalloc(&dte, 100000 * 40 * sizeof(TriEntry)));
    int* dcnt; CUDAOK(cudaMalloc(&dcnt, 100000 * sizeof(int)));
    CUDAOK(cudaMemset(dcnt, 0, 100000 * sizeof(int)));
    // base registers record 0
    InsertTriCubesKernel<<<1, 32>>>(dct, dte, dcnt, 1);
    // Extend processes record 1 (base offset 1)
    InsertTriCubesExtendKernel<<<1, 32>>>(dct, dte, dcnt, 1, 1);
    CUDAOK(cudaDeviceSynchronize());
    CubeTriangles hout[2];
    CUDAOK(cudaMemcpy(hout, dct, sizeof(hout), cudaMemcpyDeviceToHost));
    bool consumed = (int64_t)hout[1].key < 1;
    bool merged = hout[0].tri[0][0] == 7 && hout[0].tri[1][0] == 10;
    cudaFree(dct); cudaFree(dte); cudaFree(dcnt);
    std::printf("ExtendMerge: consumed=%d merged=%d (r0.t0=%d r0.t1[0]=%d)\n",
                (int)consumed, (int)merged, hout[0].tri[0][0],
                hout[0].tri[1][0]);
    return (consumed && merged) ? 0 : 1;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDAOK(cudaGetDevice(&dev));
    CUDAOK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (UploadHashParams()) return 1;
    int rc = 0;
    {
        // upload tables once
        unsigned int he[256];
        for (int k = 0; k < 256; ++k) he[k] = im::kEdgeTable[k];
        int ht[256][16];
        for (int a = 0; a < 256; ++a)
            for (int b = 0; b < 16; ++b) ht[a][b] = im::kTriTable[a][b];
        UploadMCTables(he, ht);
    }
    rc |= TestInsertTriCubes();
    rc |= TestMC();
    rc |= TestFindNeighbors();
    rc |= TestOccupiedRoundtrip();
    rc |= TestExtendMerge();
    std::printf(rc == 0 ? "ALL PASS\n" : "FAILURES PRESENT\n");
    return rc;
}
