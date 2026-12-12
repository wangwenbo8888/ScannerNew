#pragma once
// ============================================================================
// zg_mesh_ply.h — 261212 ZG 网格二进制 PLY 写出助手（支持 ZG→OpenCV z 取反）
// ----------------------------------------------------------------------------
// 供 Z4 在线 TSDF 融合导出与 Z6 ZGOrigFusion 重放构网导出共用。
// ============================================================================
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace Scanner::pipeline {

inline bool writeZgMeshBinaryPly(const std::string& path,
                                 const float* verts3, size_t nVerts,
                                 const uint32_t* tris3, size_t nTris,
                                 bool mirrorZToOcv = true) {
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
    for (size_t i = 0; i < nVerts; ++i) {
        float xyz[3] = {
            verts3[i * 3 + 0],
            verts3[i * 3 + 1],
            mirrorZToOcv ? -verts3[i * 3 + 2] : verts3[i * 3 + 2]
        };
        f.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
    }
    const uint8_t three = 3;
    for (size_t i = 0; i < nTris; ++i) {
        f.write(reinterpret_cast<const char*>(&three), 1);
        int32_t idx[3] = {
            static_cast<int32_t>(tris3[i * 3 + 0]),
            static_cast<int32_t>(tris3[i * 3 + 1]),
            static_cast<int32_t>(tris3[i * 3 + 2])
        };
        // z 镜像改变手性，翻转三角绕序保持外法线一致
        if (mirrorZToOcv) std::swap(idx[1], idx[2]);
        f.write(reinterpret_cast<const char*>(idx), sizeof(idx));
    }
    f.flush();
    return !f.fail();
}

}  // namespace Scanner::pipeline
