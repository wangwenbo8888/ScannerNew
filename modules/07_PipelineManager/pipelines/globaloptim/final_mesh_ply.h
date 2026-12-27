#pragma once
// ============================================================================
// final_mesh_ply.h — 收工成品网格二进制 PLY 写出助手（OpenCV 世界系直出）
// ----------------------------------------------------------------------------
// 261212 原名 zg_mesh_ply.h（Z4 在线融合与 Z6 收工构网导出共用，支持 ZG→OpenCV z 取反）；
// 261227 融合构网退役至两条线后只剩收工 TSDF＋MC 的落盘在用，镜像分支随之删除。
// ============================================================================
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace Scanner::pipeline {

inline bool writeFinalMeshBinaryPly(const std::string& path,
                                    const float* verts3, size_t nVerts,
                                    const uint32_t* tris3, size_t nTris) {
    if (path.empty() || !verts3 || !tris3 || nVerts == 0 || nTris == 0) return false;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (...) {}
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << nVerts << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "element face " << nTris << "\n"
      << "property list uchar int vertex_indices\n"
      << "end_header\n";
    for (size_t i = 0; i < nVerts; ++i)
        f.write(reinterpret_cast<const char*>(verts3 + i * 3), 3 * sizeof(float));
    const uint8_t three = 3;
    for (size_t i = 0; i < nTris; ++i) {
        f.write(reinterpret_cast<const char*>(&three), 1);
        const int32_t idx[3] = {
            static_cast<int32_t>(tris3[i * 3 + 0]),
            static_cast<int32_t>(tris3[i * 3 + 1]),
            static_cast<int32_t>(tris3[i * 3 + 2])
        };
        f.write(reinterpret_cast<const char*>(idx), sizeof(idx));
    }
    f.flush();
    return !f.fail();
}

}  // namespace Scanner::pipeline
