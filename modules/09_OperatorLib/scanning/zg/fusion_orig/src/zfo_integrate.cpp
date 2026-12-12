// zfo_integrate.cpp — 【261129 原版复刻引擎 ZFO】积分本体：BIG-A（0x1807B2FB0，EXE 路径线程 B 跑的）
// ----------------------------------------------------------------------------
// 依据：docs/plans/orig-port/02c-biga-stages.md（主依据：完整流程 §1、FLUSH_Nk §1.2、FLUSH_B1 §1.3、
// FLUSH_B2 §1.4、TAIL §1.5、规则表 §2.0、细化求解 §2.6）、02b-integration-core.md §2（加/判断/合并/定稿/
// 一致性替换的逐条译文）、02a-integration-dataflow.md §2.4～2.5（预分配、切片）与 §6.3（串行语义）、
// 01-entry-store.md ①-3（条目字段）。反汇编文本：Temp\opencode\zfo_impl\integrate\dis_1807B2FB0.txt（BIG-A）、
// dis_1807B0BB0.txt（定稿）、dis_1807AF760.txt（判断）、dis_1807AF990.txt（两层合并）、dis_1807AFD60.txt、
// dis_1807B1A00.txt（加）、dis_1807E9A80.txt（第二层首加）、zfo_re\02b\disasm_1807B09C0_B0BB0.txt（一致性/锁定）。
//
// 本文件实现的 BIG-A 阶段（按 02c §1）：
//   阶段 1 逐条记录（0x1807B3320～0x1807B436C）：idx<0 跳过 → 解码/定位（预分配已建条目）→ 视线 u →
//     分支 A（flag==0）：judge → doAdd≠0 丢弃 → （有 second 再 judge，vis==vis2∧hasView∧doAdd2 丢弃）→
//     mergeTwoLayer → add(firstLayer=vis) → e=vis?e:second；分支 B（flag≠0，参考数据里恒不触发）：mergeSameFrame
//     → addToStore(对偶条目) → e 且 count>1 才继续 → !valid||!bit4 入 B1 批（Sbb/sw）否则立即 finalizeObs →
//     【BIG-A 新增】valid&&!bit6 → N1。
//   每条记录末尾：N1 → B1 → N2 → B2 → N3，各 count>=cap 才处理（0x1807B4035～0x1807B5AE5）。
//   FLUSH_Nk（0x1807B4059～）：只处理 N 表下标≥批 count 的尾部；gather（zfo_integrate_refine.cpp）；nFound<=2
//     丢弃；批满 8 → refine；不足则保留前缀。TAIL 版：批非空即 refine 后清空（0x1807B5DFD～0x1807B5E32）。
//   FLUSH_B1（0x1807B4370～0x1807B4A3E）：解 B1（切向协方差）→ 平面判据（恒真）→ 位置协方差入 B2；B2 满或判据假
//     → 延期／直通（λmin 向量 → checkNormal → finalizeObs → N2）。
//   FLUSH_B2（0x1807B4E71～0x1807B529B）：解 B2 → c=unit(cross(B1.emax,B2.emax)) → checkNormal（一致性替换，
//     不是 BIG-B 的锁定）→ finalizeObs → valid&&!bit6 → N3（N3 满则延期 B2b）。
//   TAIL（0x1807B5AE5）：全空则返回；否则 N1、B1、N2、B2、N3 依次「非空即处理」，循环。
// 工作区（池对象 P）按线程跨帧持久：细化上下文 NbrCtx 的残留 lane、各段 list 缓冲都要跨帧保留才能逐位复刻
// AVX 批求解器对 k≥n 的 lane 的计算（02c §2.6 差别 2）。各段 list 缓冲一开始就扩到固定容量（原版池对象里是
// 定长清零的 listk）：批求解器对 nFound 较小的 lane 会读越过本批写入的末尾，用 vector 精确增长会读到未初始化堆内存。
// 球窗 τ²＝SetGrid 写的 Impl+0x1C＝(g·g)·0.75f（disasm SetGrid 0x1808299A5～0x1808299B1），不是 Impl+0x18。
// 工人间的交错见 IntegrateParams::schedule（原版 12 个池工人并发、参考机有效并发数 8；默认线程池模型，R2 第 1～9 帧逐位相同）。
// ============================================================================
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif
#include "zfo/zfo_integrate.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "zfo/zfo_integrate_refine.h"
#include "zfo/zfo_integrate_solver.h"

namespace zfo {

namespace {
constexpr uint8_t kFlTowardCam = 0x01, kFlHasRef = 0x04, kFlFixed = 0x10, kFlLocked = 0x40;
constexpr int kMaxCap = kRefineCap;
inline float FromBits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline uint32_t BitsOf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
/// vxorps 符号位翻转（与取负的差别只在 NaN／±0 的位型，照抄）
inline float Neg(float f) { return FromBits(BitsOf(f) ^ 0x80000000u); }
}  // namespace

// ------------------------------------------------------------------ 规则函数 --
void ViewDir(const float cam[3], int x, int y, int z, float g, float u[3]) {
    // 【0x1807B3B43～0x1807B3BB4】dx=cam.x−(float)x·g；len²=((dy²+dx²)+dz²)；u=d/len（0x18083AD0A＝sqrtf，不防护）
    const float dx = cam[0] - static_cast<float>(x) * g;
    const float dy = cam[1] - static_cast<float>(y) * g;
    const float dz = cam[2] - static_cast<float>(z) * g;
    const float len = std::sqrt((dy * dy + dx * dx) + dz * dz);
    u[0] = dx / len;
    u[1] = dy / len;
    u[2] = dz / len;
}

void AddAccumulate(Entry& e, std::vector<Rec>& recs, const Obs& rec, const float u[3], float grid) {
    // 【0x1807B1A00 第一层 / 0x1807B2140 / 0x1807E9A80 / 0x1807E9DC0 共用】16 次 +=，次序照机器码：
    //   sw = w + sw；Sa_i = w·a_i + Sa_i；Sbb = ((w·b_i)·b_j) + Sbb；Saa 同
    if (e.cnt != 0xFF) e.cnt++;
    if (!(e.flags & kFlHasRef)) {
        e.u[0] = u[0];
        e.u[1] = u[1];
        e.u[2] = u[2];
        e.flags |= kFlHasRef;
    }
    const float w = rec.w;
    e.sumW = w + e.sumW;
    e.Sa[0] = w * rec.a[0] + e.Sa[0];
    e.Sa[1] = w * rec.a[1] + e.Sa[1];
    e.Sa[2] = w * rec.a[2] + e.Sa[2];
    const float bx = rec.b[0], by = rec.b[1], bz = rec.b[2];
    e.Sbb[0] = w * bx * bx + e.Sbb[0];
    e.Sbb[1] = w * bx * by + e.Sbb[1];
    e.Sbb[2] = w * bx * bz + e.Sbb[2];
    e.Sbb[3] = w * by * by + e.Sbb[3];
    e.Sbb[4] = w * by * bz + e.Sbb[4];
    e.Sbb[5] = w * bz * bz + e.Sbb[5];
    const float ax = rec.a[0], ay = rec.a[1], az = rec.a[2];
    e.Saa[0] = w * ax * ax + e.Saa[0];
    e.Saa[1] = w * ax * ay + e.Saa[1];
    e.Saa[2] = w * ax * az + e.Saa[2];
    e.Saa[3] = w * ay * ay + e.Saa[3];
    e.Saa[4] = w * ay * az + e.Saa[4];
    e.Saa[5] = w * az * az + e.Saa[5];
    if (e.idx4 < 0) {
        // 建输出记录 {pos＝(dec20…·g), n＝0, valid＝0}；idx4＝size−1
        int k[3];
        DecodeVoxel(rec.voxel, k);
        Rec r;
        r.pos[0] = static_cast<float>(k[0]) * grid;
        r.pos[1] = static_cast<float>(k[1]) * grid;
        r.pos[2] = static_cast<float>(k[2]) * grid;
        recs.push_back(r);
        e.idx4 = static_cast<int32_t>(recs.size()) - 1;
    }
}

Entry* Add(VoxelStore& store, int32_t eIdx, const Obs& rec, const float u[3], bool firstLayer, float grid) {
    // 【0x1807B1A00】firstLayer＝false：无 second 则在池里按默认构造新建并首加【0x1807E9A80】（原版受 Impl+0x7518
    // 控制，实测为 1），有则并入【0x1807E9DC0】；第二层条目放 store.layer2()，e.next 是其下标。
    std::vector<Entry>& ents = store.entries();
    std::vector<Entry>& l2 = store.layer2();
    if (!firstLayer) {
        if (ents[size_t(eIdx)].next < 0) {
            l2.push_back(Entry());
            const int32_t e2 = static_cast<int32_t>(l2.size()) - 1;
            AddAccumulate(l2[size_t(e2)], store.recs(), rec, u, grid);
            ents[size_t(eIdx)].next = e2;
            return &l2[size_t(e2)];
        }
        const int32_t e2 = ents[size_t(eIdx)].next;
        AddAccumulate(l2[size_t(e2)], store.recs(), rec, u, grid);
        return &l2[size_t(e2)];
    }
    AddAccumulate(ents[size_t(eIdx)], store.recs(), rec, u, grid);
    return &ents[size_t(eIdx)];
}

bool Judge(const Entry& e, const Rec* recsBegin, const float u[3], bool* doAdd, bool* hasView) {
    // 【0x1807AF760】（反汇编 dis_1807AF760.txt 逐条）
    *doAdd = false;
    *hasView = false;
    if (!(e.flags & kFlHasRef)) return true;
    *hasView = true;
    const Rec& r = recsBegin[size_t(e.idx4)];
    if (r.valid != 0) {
        if (e.cnt > 0x80 || (e.flags & kFlLocked)) {
            // 成熟条目：((n.y·u.y + n.x·u.x) + n.z·u.z) >= 0（setae：NaN → false）
            const float d = (r.n[1] * u[1] + r.n[0] * u[0]) + r.n[2] * u[2];
            return d >= 0.0f;
        }
    }
    if (e.cnt <= 3) return true;
    // m＝swa·(1.0/(double)sw)（双精度乘再转单精度）
    const double inv = 1.0 / static_cast<double>(e.sumW);
    const float mx = static_cast<float>(static_cast<double>(e.Sa[0]) * inv);
    const float my = static_cast<float>(static_cast<double>(e.Sa[1]) * inv);
    const float mz = static_cast<float>(static_cast<double>(e.Sa[2]) * inv);
    float nx = r.n[0], ny = r.n[1], nz = r.n[2];
    const float dm = (ny * my + nx * mx) + nz * mz;
    if (0.0f > dm) {
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
    }
    const float d = (ny * u[1] + nx * u[0]) + nz * u[2];
    const bool vis = d >= 0.0f;              // setae
    const bool bit0 = (e.flags & kFlTowardCam) != 0;
    const double dd = static_cast<double>(d);   // 阈值比较全是双精度（vcomisd）
    if (bit0) {
        if (0.05 > dd && dd > -0.173) {
            *doAdd = true;
            return bit0 == vis;
        }
    } else {
        if (dd > -0.05) *doAdd = 0.173 > dd;    // cmova
    }
    return bit0 == vis;
}

bool MergeTwoLayer(Entry& e, Entry& e2, Rec* recsBegin) {
    // 【0x1807AF990】（反汇编 dis_1807AF990.txt 逐条）
    if (e2.cnt == 0) return false;
    Rec& r = recsBegin[size_t(e.idx4)];
    Rec& r2 = recsBegin[size_t(e2.idx4)];
    if (r.valid == 0 || r2.valid == 0) return false;
    const float dy = r2.pos[1] - r.pos[1];
    const float dx = r2.pos[0] - r.pos[0];
    const float dz = r2.pos[2] - r.pos[2];
    const float off = std::fabs((dx * r.n[0] + dy * r.n[1]) + dz * r.n[2]);   // 经双精度取绝对值再转回（精确）
    const float len = std::sqrt((dy * dy + dx * dx) + dz * dz);                // sqrtf
    const float ux = dx / len;
    const float uz = dz / len;
    const float uy = dy / len;
    bool cond = false;
    const float a = (ux * r.n[0] + uy * r.n[1]) + uz * r.n[2];
    if (a > 0.0f) {                                                             // vcomiss a,0; jbe → off 判据
        const float b = (r2.n[0] * ux + r2.n[1] * uy) + uz * r2.n[2];
        if (0.0f > b) {
            cond = true;
        } else {
            const float c = (ux * e2.u[0] + uy * e2.u[1]) + uz * e2.u[2];
            if (0.0f > c) cond = true;
            else cond = 0.1 > static_cast<double>(off);                        // vcomisd 0.1,off; ja → 合并
        }
    } else {
        cond = 0.1 > static_cast<double>(off);
    }
    if (!cond) {
        const float u2 = (ux * ux + uy * uy) + uz * uz;
        if (0.01 < static_cast<double>(u2)) return false;                      // 恒假（已归一化方向），照抄
    }
    e.sumW = e.sumW + e2.sumW;
    for (int i = 0; i < 3; ++i) e.Sa[i] = e.Sa[i] + e2.Sa[i];
    for (int i = 0; i < 6; ++i) e.Sbb[i] = e.Sbb[i] + e2.Sbb[i];
    for (int i = 0; i < 6; ++i) e.Saa[i] = e.Saa[i] + e2.Saa[i];
    const uint8_t c = static_cast<uint8_t>(static_cast<uint8_t>(e2.cnt + e.cnt));   // 字节回绕
    if (c != 0xFF) e.cnt = c;
    const float f = (e2.u[0] * r.n[0] + r.n[1] * e2.u[1]) + r.n[2] * e2.u[2];
    const float f0 = (r.n[1] * e.u[1] + r.n[0] * e.u[0]) + r.n[2] * e.u[2];
    if (std::fabs(f0) < std::fabs(f) && (f >= 0.0f || !(e.flags & kFlLocked))) {
        e.u[0] = e2.u[0];
        e.u[1] = e2.u[1];
        e.u[2] = e2.u[2];
    }
    e2.cnt = 0;
    e2.sumW = 0.0f;
    for (int i = 0; i < 3; ++i) e2.Sa[i] = 0.0f;
    for (int i = 0; i < 6; ++i) e2.Sbb[i] = 0.0f;
    for (int i = 0; i < 6; ++i) e2.Saa[i] = 0.0f;
    e2.flags &= static_cast<uint8_t>(~(kFlHasRef | kFlFixed | kFlLocked));
    r2.valid = 0;
    return true;
}

bool MergeSameFrame(Entry& e, Entry& e2, Rec* recsBegin) {
    // 【0x1807AFD60】（参考数据里 flag 恒 0，本函数在 InsertFrames 路径上不触发；按伪码实现）
    if (e2.idx4 < 0) return false;
    Rec& r = recsBegin[size_t(e.idx4)];
    Rec& r2 = recsBegin[size_t(e2.idx4)];
    if (r.valid == 0 || r2.valid == 0) return false;
    const float dx = r.pos[0] - r2.pos[0];
    const float dy = r.pos[1] - r2.pos[1];
    const float dz = r.pos[2] - r2.pos[2];
    const float d2 = (dx * dx + dy * dy) + dz * dz;
    if (!(static_cast<double>(d2) < 0.04)) return false;                        // [0x1809C5B58]＝0.04（双精度）
    e.sumW = e2.sumW + e.sumW;
    for (int i = 0; i < 3; ++i) e.Sa[i] = e2.Sa[i] + e.Sa[i];
    for (int i = 0; i < 6; ++i) e.Sbb[i] = e2.Sbb[i] + e.Sbb[i];
    for (int i = 0; i < 6; ++i) e.Saa[i] = e2.Saa[i] + e.Saa[i];
    const uint8_t c = static_cast<uint8_t>(static_cast<uint8_t>(e2.cnt + e.cnt));
    if (c != 0xFF) e.cnt = c;
    const float f = (r.n[0] * e2.u[0] + r.n[1] * e2.u[1]) + r.n[2] * e2.u[2];
    const float f0 = (r.n[0] * e.u[0] + r.n[1] * e.u[1]) + r.n[2] * e.u[2];
    if (std::fabs(f0) < std::fabs(f) && (f >= 0.0f || !(e.flags & kFlLocked))) {
        e.u[0] = e2.u[0];
        e.u[1] = e2.u[1];
        e.u[2] = e2.u[2];
    }
    // memset(e2,0,0x60) 后只还 idx4／f8／next
    const int32_t idx4 = e2.idx4, f8 = e2.f8, next = e2.next;
    e2 = Entry();
    e2.idx4 = idx4;
    e2.f8 = f8;
    e2.next = next;
    r2.valid = 0;
    return true;
}

void CheckNormal(Entry& e, Rec& r, float nx, float ny, float nz, bool flag) {
    // 【0x1807B09C0】7 参（nx=xmm3, ny=[rsp+20h], nz=[rsp+28h], flag=[rsp+30h]）
    if (!flag) {
        // 输出记录还没有法线：候选按 e->view 定向后写入——原版此处 view 的 y/z 错位，照抄
        const float d = (nx * e.u[0] + ny * e.u[2]) + nz * e.u[1];
        if (0.0f > d) {
            nx = Neg(nx);
            ny = Neg(ny);
            nz = Neg(nz);
        }
        r.n[0] = nx;
        r.n[1] = ny;
        r.n[2] = nz;
        return;
    }
    float d = (nx * r.n[0] + ny * r.n[1]) + nz * r.n[2];
    if (0.0f > d) {
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
        d = Neg(d);
    }
    if (d < 0.99f) {                         // [0x1809C5AE4]；vcomiss 0.99,d; jbe → 不替换
        r.n[0] = nx;
        r.n[1] = ny;
        r.n[2] = nz;
        e.flags &= static_cast<uint8_t>(~kFlFixed);
    }
}

void LockNormal(Entry& e, Rec& r, float nx, float ny, float nz) {
    // 【0x1807B0AB0】BIG-B 用；InsertFrames 路径不走，保留以便逐条对账。d0 的 y/z 错位照抄。
    const float d0 = (ny * e.u[2] + nx * e.u[0]) + nz * e.u[1];
    if (0.0f > d0) {
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
    }
    float d1 = (ny * r.n[1] + nx * r.n[0]) + nz * r.n[2];
    if (0.0f > d1) {
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
        d1 = Neg(d1);
    }
    if (!(e.flags & kFlFixed)) {
        r.n[0] = nx;
        r.n[1] = ny;
        r.n[2] = nz;
    }
    if ((d1 > 0.9999f && e.cnt > 10) || (d1 > 0.999f && e.cnt > 15)) e.flags |= kFlFixed;
    if (e.cnt < 1) r.valid = 0;
}

void FinalizeObs(Entry& e, Rec& r, const int32_t vox[3], const float u[3], float scale, float tau2, int32_t* counter) {
    // 【0x1807B0BB0】（反汇编 dis_1807B0BB0.txt 逐条）
    float nx = r.n[0], ny = r.n[1], nz = r.n[2];
    if (!(std::fabs(nx) > 0.0f || std::fabs(ny) > 0.0f || std::fabs(nz) > 0.0f)) return;   // 法线全零／NaN → 不动
    const double inv = 1.0 / static_cast<double>(e.sumW);
    const float mx = static_cast<float>(static_cast<double>(e.Sa[0]) * inv);
    const float my = static_cast<float>(static_cast<double>(e.Sa[1]) * inv);
    const float mz = static_cast<float>(static_cast<double>(e.Sa[2]) * inv);
    const float X = static_cast<float>(vox[0]) * scale;
    const float Y = static_cast<float>(vox[1]) * scale;
    const float Z = static_cast<float>(vox[2]) * scale;
    if (!(e.flags & kFlHasRef)) {
        e.u[0] = u[0];
        e.u[1] = u[1];
        e.u[2] = u[2];
        e.flags |= kFlHasRef;
    } else {
        const bool allZero = nx == 0.0f && ny == 0.0f && nz == 0.0f;
        const bool anyNaN = std::isnan(nx) || std::isnan(ny) || std::isnan(nz);
        if (!allZero && !anyNaN) {
            const float dNew = (ny * u[1] + u[0] * nx) + nz * u[2];
            const float dOld = (ny * e.u[1] + nx * e.u[0]) + nz * e.u[2];
            if (std::fabs(dNew) > std::fabs(dOld)) {   // 新视线与法线更“垂直”才换（|n·u| 更小）
                e.u[0] = u[0];
                e.u[1] = u[1];
                e.u[2] = u[2];
            }
        }
    }
    float d = (my * ny + mx * nx) + mz * nz;
    if (0.0f > d) {                                   // 让 n 与均值偏移同向
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
    }
    d = (my * ny + mx * nx) + mz * nz;                // 重算（此时 ≥0）
    r.pos[0] = d * nx + X;
    r.pos[2] = d * nz + Z;
    r.pos[1] = d * ny + Y;
    const float f = (ny * u[1] + nx * u[0]) + nz * u[2];
    const bool face = !(f < 0.0f);                   // vcomiss xmm9(0),xmm0(f); setbe：0<=f（NaN 亦真）
    if (face) {
        e.flags |= kFlTowardCam;
    } else {
        e.flags &= static_cast<uint8_t>(~kFlTowardCam);
        nx = Neg(nx);
        ny = Neg(ny);
        nz = Neg(nz);
    }
    r.n[0] = nx;
    r.n[1] = ny;
    r.n[2] = nz;
    const float r2 = (my * my + mx * mx) + mz * mz;
    if (!(r2 >= tau2)) {                              // jb：r2<τ² 或 NaN → 球窗内
        if (r.valid == 0 && counter) ++(*counter);
        r.valid = 1;
    } else {
        if (r.valid != 0 && counter) --(*counter);
        r.valid = 0;
    }
}

// =============================================================== BIG-A 本体 ==
namespace {

struct ItemB2 {
    RefineItem it;
    float emax[3];    // B1 的 λmax 特征向量
};

/// 一段细化（N1／N2／N3）：输入清单 Nk、暂存 Nkb、批、收集缓冲 listk（跨帧持久、不收缩）
struct Stage {
    RefineItem N[kMaxCap];
    int nN = 0;
    RefineItem Nb[kMaxCap];
    int nNb = 0;
    RefineBatchRec batch[kMaxCap];
    int nBatch = 0;
    std::vector<Rec> list;     // listk（P+0x1A00／0x3600／0x5200）：只前进写、不清空（残留 lane 会读旧内容）
    int listLen = 0;
};

/// 每线程工作区（原版池对象 P 的 BIG-A 部分）。按线程跨帧持久：NbrCtx 的残留 lane 与各段 list 的旧内容
/// 都会被下一批的 AVX 求解器读到（02c §2.6 差别 2）。
struct Worker {
    int cap = kRefineCap;
    float b1In[kMaxCap][6] = {};
    RefineItem b1Items[kMaxCap];
    int nB1 = 0;
    float b2In[kMaxCap][6] = {};
    ItemB2 b2Items[kMaxCap];
    int nB2 = 0;
    RefineItem resItems[kMaxCap];     // P+0x1A0  延期项（B1 重解清单）
    float resCov[kMaxCap][6] = {};    // P+0x300
    int nRes = 0;
    ItemB2 b2bItems[kMaxCap];         // P+0x5A0  B2 延期项
    float b2bCov[kMaxCap][6] = {};    // P+0x760
    int nB2b = 0;
    RefineItem n2b[kMaxCap];          // N2b／N3b 暂存
    int nN2b = 0;
    RefineItem n3b[kMaxCap];
    int nN3b = 0;
    Stage st[3];
    RefineCtx ctx;                    // NbrCtx（P+0x30）
    /// BIG-A 开头：12 个 count、3 个批 count、B1/B2 count 清零（cap 不变、list 与 ctx 保留）
    void ResetCounts() {
        nB1 = nB2 = nRes = nB2b = nN2b = nN3b = 0;
        for (int k = 0; k < 3; ++k) {
            st[k].nN = 0;
            st[k].nNb = 0;
            st[k].nBatch = 0;
            st[k].listLen = 0;
        }
    }
    /// 各段收集缓冲的容量＝原版池对象里固定大小的 listk（P+0x1A00／0x3600／0x5200，每段 0x1C00 字节＝256 条）：
    /// AVX 批求解器对每个 lane 读到 maxN 条（含 nFound 较小的 lane 的「未激活」位置），最后一个 lane 会读越过本批写入的末尾，
    /// 原版读到的是上一批残留（池对象初态为 0）。复刻件用 vector，必须保证同样的「读过就不变」：一开始就扩到固定容量。
    void EnsureListCapacity() {
        for (int k = 0; k < 3; ++k)
            if (st[k].list.size() < static_cast<size_t>(kRefineCap * kNbrMax)) st[k].list.resize(static_cast<size_t>(kRefineCap * kNbrMax));
    }
};

struct Ctx {
    VoxelStore& store;
    const IntegrateParams& P;
    IntegrateStats* st;
    Worker& w;
    float g, tau2;
    int32_t counter = 0;     // Impl+0x747C（本帧内的增减；只影响统计）
    int cap;
    int thread = 0;          // 工人号（调试钩子用）
    std::vector<Entry>& ents;
    std::vector<Entry>& l2;
    std::vector<Rec>& recs;
};

/// 非负余数（原版 v & 0x80000007 带符号修正）
inline int Mod8Of(int v) {
    const int r = v & 7;
    return r < 0 ? r + 8 : r;
};

/// 工作项 → 目标条目（vis0 → e->second；usedStore → 对偶条目）；取不到返回 nullptr
Entry* Resolve(Ctx& C, const RefineItem& it) {
    Entry* e = &C.ents[size_t(it.hashIdx)];
    if (it.vis0) {
        return e->next < 0 ? nullptr : &C.l2[size_t(e->next)];
    }
    if (it.usedStore && e->f8 >= 0) {
        return e->f8 < static_cast<int32_t>(C.l2.size()) ? &C.l2[size_t(e->f8)] : nullptr;
    }
    return e;
}

void MakeItem(RefineItem& it, int32_t eIdx, int32_t outIdx, bool vis0, bool usedStore, const int k[3], int32_t base) {
    it.hashIdx = eIdx;
    it.outIdx = outIdx;
    it.vis0 = vis0 ? 1 : 0;
    it.usedStore = usedStore ? 1 : 0;
    it.x = k[0];
    it.y = k[1];
    it.z = k[2];
    it.lx = Mod8Of(k[0]);
    it.ly = Mod8Of(k[1]);
    it.lz = Mod8Of(k[2]);
    it.base = base;
}

/// 位置协方差 C_ij＝(float)((double)Saa_ij·inv − (double)(m_i·m_j))【0x1807B4731～】
inline void SolveEigen(const float in6[6], Eigen3& out, int mode) {
    if (mode == 0) SolveSym3Scalar(in6, out);   // 池对象 mode 0：标量 0x1807AAA10
    else SolveSym3Avx(in6, out);                // mode 2：AVX 批 8 0x1807ACA90（本机原版）
}

void PositionCovariance(const Entry& e, float c[6]) {
    const double inv = 1.0 / static_cast<double>(e.sumW);
    const float mx = static_cast<float>(static_cast<double>(e.Sa[0]) * inv);
    const float my = static_cast<float>(static_cast<double>(e.Sa[1]) * inv);
    const float mz = static_cast<float>(static_cast<double>(e.Sa[2]) * inv);
    c[0] = static_cast<float>(static_cast<double>(e.Saa[0]) * inv - static_cast<double>(mx * mx));
    c[1] = static_cast<float>(static_cast<double>(e.Saa[1]) * inv - static_cast<double>(my * mx));
    c[2] = static_cast<float>(static_cast<double>(e.Saa[2]) * inv - static_cast<double>(mz * mx));
    c[3] = static_cast<float>(static_cast<double>(e.Saa[3]) * inv - static_cast<double>(my * my));
    c[4] = static_cast<float>(static_cast<double>(e.Saa[4]) * inv - static_cast<double>(mz * my));
    c[5] = static_cast<float>(static_cast<double>(e.Saa[5]) * inv - static_cast<double>(mz * mz));
}

/// 定稿＋BIG-A 的入队条件（valid&&!bit6 → 第 stage 段的 N 表；N 满则延期到 deferred）
template <class Defer>
void FinalizeAndQueue(Ctx& C, int stage, const RefineItem& it, Entry& e, const Defer& defer) {
    Rec& r = C.recs[size_t(it.outIdx)];
    float u[3];
    ViewDir(C.P.cam, it.x, it.y, it.z, C.g, u);
    const int32_t vox[3] = {it.x, it.y, it.z};
    FinalizeObs(e, r, vox, u, C.g, C.tau2, &C.counter);
    ++C.st->finalized;
    Stage& S = C.w.st[stage];
    if (r.valid && !(e.flags & kFlLocked)) {
        if (S.nN >= C.cap) defer();
        else S.N[S.nN++] = it;
    }
}

/// FLUSH_Nk【02c §1.2；中途版 0x1807B4059～0x1807B4307，收尾版 0x1807B5B3B～0x1807B5E32】
void FlushN(Ctx& C, int k, bool tail) {
    Stage& S = C.w.st[k];
    S.nNb = 0;
    const int start = S.nBatch;                 // 只处理「还没入批」的尾部：N 表下标 ≡ 批下标
    Neighborhood nb;
    int gathered = 0, dropped = 0;
    for (int t = start; t < S.nN; ++t) {
        const RefineItem& it = S.N[t];
        Entry* e = Resolve(C, it);
        if (!e) continue;
        GatherNeighborhood(C.store, *e, it, nb);       // 0x1807B24A0
        ++gathered;
        if (g_refineTrace) g_refineTrace(C.thread, k, it, nb, *e, t, start, S.nN, S.nBatch, tail);
        if (nb.nFound <= 2) { ++dropped; continue; }   // 邻域记录 ≤2：丢弃，不细化
        RefineBatchRec rec;
        rec.it = it;
        for (int i = 0; i < 3; ++i) {
            rec.meanPos[i] = nb.meanPos[i];
            rec.meanN[i] = nb.meanN[i];
        }
        rec.listStart = S.listLen;
        rec.nFound = nb.nFound;
        if (S.list.size() < static_cast<size_t>(S.listLen + nb.nFound)) S.list.resize(static_cast<size_t>(S.listLen + nb.nFound));
        for (int j = 0; j < nb.nFound; ++j) S.list[size_t(S.listLen + j)] = nb.list[j];
        S.listLen += nb.nFound;
        if (S.nBatch < C.cap) {                          // pushBatch 0x1807B0040（cap 相同必然成功）
            S.batch[S.nBatch++] = rec;
            S.Nb[S.nNb++] = it;
        }
    }
    if (g_refineFlushTrace) g_refineFlushTrace(C.thread, k, tail, start, S.nN, S.nBatch, S.nNb, gathered, dropped);
    if (!tail) {
        if (S.nBatch == 0) {
            S.nN = 0;
        } else if (S.nBatch < C.cap) {
            S.nN = start;
            for (int j = 0; j < S.nNb && S.nN < C.cap; ++j) S.N[S.nN++] = S.Nb[j];   // 保留「已入批」的项等下一轮
        } else {
            C.st->refined += RefineBatch(C.store, C.w.ctx, S.list.data(), S.batch, S.nBatch, C.g, C.P.simdMode, C.thread, k);
            S.nBatch = 0;
            S.nN = 0;
            S.listLen = 0;
        }
    } else {
        if (S.nBatch != 0) {                             // 收尾版：批非空即细化（0x1807B5DFD～0x1807B5E32）
            C.st->refined += RefineBatch(C.store, C.w.ctx, S.list.data(), S.batch, S.nBatch, C.g, C.P.simdMode, C.thread, k);
        }
        S.nBatch = 0;
        S.nN = 0;
        S.listLen = 0;
    }
}

/// FLUSH_B1【02c §1.3；0x1807B4370～0x1807B4A3E（中途，循环 cap 次）／0x1807B5E3B～0x1807B64B8（收尾，循环 nB1 次）】
void FlushB1(Ctx& C, bool tail) {
    Worker& w = C.w;
    const int n = tail ? w.nB1 : C.cap;
    w.nRes = 0;
    Eigen3 eig[kMaxCap];
    const int solved = std::min(n, C.cap);
    for (int k = 0; k < solved; ++k) SolveEigen(w.b1In[k], eig[k], C.P.simdMode);
    for (int k = 0; k < n; ++k) {
        const int kk = std::min(k, C.cap - 1);        // k≥cap 的项原版读求解器的越界／残留输出（极少发生，近似）
        const RefineItem& it = w.b1Items[k];
        Entry* e = Resolve(C, it);
        if (!e) continue;
        const float lmid = eig[kk].lambda[1], lmin = eig[kk].lambda[0];
        const bool planar = !(0.5f * lmid > lmin) || !(lmid > 1.0f);    // vcomiss/jbe（NaN 算真）
        if (planar) {
            if (w.nB2 < C.cap) {
                PositionCovariance(*e, w.b2In[w.nB2]);
                w.b2Items[w.nB2].it = it;
                for (int i = 0; i < 3; ++i) w.b2Items[w.nB2].emax[i] = eig[kk].vec[2][i];
                ++w.nB2;
                continue;
            }
            for (int j = 0; j < 6; ++j) w.resCov[w.nRes][j] = w.b1In[k][j];   // B2 满 → 延期重解
            w.resItems[w.nRes] = it;
            ++w.nRes;
            continue;
        }
        // 平面判据假（实际死路）：B1 的 λmin 向量当候选法线 → 一致性替换 → 定稿 → N2
        Rec& r = C.recs[size_t(it.outIdx)];
        CheckNormal(*e, r, eig[kk].vec[0][0], eig[kk].vec[0][1], eig[kk].vec[0][2], (e->flags & kFlFixed) != 0);
        FinalizeAndQueue(C, 1, it, *e, [&]() {
            for (int j = 0; j < 6; ++j) w.resCov[w.nRes][j] = w.b1In[k][j];
            w.resItems[w.nRes] = it;
            ++w.nRes;
        });
    }
    for (int i = 0; i < w.nRes; ++i) {
        for (int j = 0; j < 6; ++j) w.b1In[i][j] = w.resCov[i][j];
        w.b1Items[i] = w.resItems[i];
    }
    w.nB1 = w.nRes;
}

/// FLUSH_B2【02c §1.4；0x1807B4E71～0x1807B529B（中途，循环 cap 次）／0x1807B685D～0x1807B6CBF（收尾，循环 nB2 次）】
void FlushB2(Ctx& C, bool tail) {
    Worker& w = C.w;
    const int n = tail ? w.nB2 : C.cap;
    w.nB2b = 0;
    Eigen3 eig[kMaxCap];
    const int solved = std::min(n, C.cap);
    for (int k = 0; k < solved; ++k) SolveEigen(w.b2In[k], eig[k], C.P.simdMode);
    for (int j = 0; j < n; ++j) {
        const int jj = std::min(j, C.cap - 1);
        const ItemB2& ib = w.b2Items[j];
        const RefineItem& it = ib.it;
        Entry* e = Resolve(C, it);
        if (!e) continue;
        const float* v = ib.emax;
        const float* wv = eig[jj].vec[2];
        float cx = v[1] * wv[2] - v[2] * wv[1];
        float cy = v[2] * wv[0] - v[0] * wv[2];
        float cz = v[0] * wv[1] - v[1] * wv[0];
        const float s = (cx * cx + cy * cy) + cz * cz;
        if (0.0f < s) {                                           // [0x1809C5948]＝0.0f
            const float len = std::sqrt(s);
            const float inv = 1.0f / len;
            cx = cx * inv;
            cy = cy * inv;
            cz = cz * inv;
        }
        Rec& r = C.recs[size_t(it.outIdx)];
        CheckNormal(*e, r, cx, cy, cz, (e->flags & kFlFixed) != 0);
        FinalizeAndQueue(C, 2, it, *e, [&]() {                       // N3 满 → 延期（B2b）
            for (int q = 0; q < 6; ++q) w.b2bCov[w.nB2b][q] = w.b2In[j][q];
            w.b2bItems[w.nB2b] = ib;
            ++w.nB2b;
        });
    }
    if (w.nB2b < 1) {
        w.nB2 = 0;
    } else {
        for (int i = 0; i < w.nB2b; ++i) {
            for (int q = 0; q < 6; ++q) w.b2In[i][q] = w.b2bCov[i][q];
            w.b2Items[i] = w.b2bItems[i];
        }
        w.nB2 = w.nB2b;
    }
}

bool AllEmpty(const Worker& w) {
    if (w.nB1 != 0 || w.nB2 != 0) return false;
    for (int k = 0; k < 3; ++k)
        if (w.st[k].nN != 0 || w.st[k].nBatch != 0) return false;
    return true;
}

/// 一个工人的 BIG-A 开头【0x1807B2FB0 入口】：12 个 count、3 个批 count、B1/B2 count 清零；没有记录就什么都不做
/// （0x1807B3078：连 TAIL 也不跑）
bool BeginWorker(Ctx& C, int count) {
    C.w.ResetCounts();
    return count > 0;
}

/// 处理切片里的一条记录（阶段 1 的一轮＋每条记录后的批检查 N1→B1→N2→B2→N3）
void ProcessRecord(Ctx& C, const Obs* recs, const int32_t* hIndex, int gi) {
    Worker& w = C.w;
    const float g = C.g;
    {
        const int32_t off = hIndex[gi];
        if (off < 0) {
            ++C.st->skippedNoBlock;
            return;
        }
        ++C.st->records;
        const Obs& rec = recs[gi];
        int k[3];
        DecodeVoxel(rec.voxel, k);
        const int64_t linear = VoxelStore::Linear(off, k[0], k[1], k[2]);
        const int32_t eIdx = C.store.At(linear);
        if (eIdx < 0) return;                     // 预分配已建条目；取不到只可能是块未建（原版会新建，这里跳过）
        float u[3];
        ViewDir(C.P.cam, k[0], k[1], k[2], g, u);
        int vis = 1;
        bool usedStore = false;
        int32_t target = eIdx;                    // 条目在 ents（或 l2）里的下标
        bool targetIsL2 = false;
        if (rec.flag == 0) {
            // ── 分支 A：第一层观测 ──
            bool doAdd = false, hasView = false;
            vis = Judge(C.ents[size_t(eIdx)], C.recs.data(), u, &doAdd, &hasView) ? 1 : 0;
            if (doAdd) {
                ++C.st->judgeDropped;              // 0x1807B3BF0：斜视带 → 整条丢弃（不加）
                return;
            }
            if (C.ents[size_t(eIdx)].next >= 0) {
                bool doAdd2 = false, hasView2 = false;
                const int vis2 = Judge(C.l2[size_t(C.ents[size_t(eIdx)].next)], C.recs.data(), u, &doAdd2, &hasView2) ? 1 : 0;
                if (vis == vis2 && hasView && doAdd2) {
                    ++C.st->droppedTwoLayer;        // 两层判定一致且第二层要加 → 丢弃
                    return;
                }
            }
            if (C.ents[size_t(eIdx)].next >= 0 && MergeTwoLayer(C.ents[size_t(eIdx)], C.l2[size_t(C.ents[size_t(eIdx)].next)], C.recs.data())) {
                vis = 1;
                ++C.st->mergedLayers;
            }
            const int32_t eIdxL = eIdx;
            Add(C.store, eIdxL, rec, u, vis != 0, g);   // 可能在 l2／recs 末尾追加（指针可能失效，之后一律用下标）
            ++C.st->added;
            if (vis == 0) {
                ++C.st->addedLayer2;
                target = C.ents[size_t(eIdx)].next;    // e = e->second（add 已保证存在）
                targetIsL2 = true;
            }
        } else {
            // ── 分支 B：对偶（暂存）条目，表 C；EXE/AVX 路径 flag 恒 0，这里只为完整性 ──
            Entry& main = C.ents[size_t(eIdx)];
            bool merged = false;
            if (main.f8 >= 0 && main.f8 < static_cast<int32_t>(C.l2.size()) && main.idx4 >= 0) {
                merged = MergeSameFrame(main, C.l2[size_t(main.f8)], C.recs.data());
                if (merged) ++C.st->mergedSameFrame;
            }
            if (!merged) {
                if (main.f8 < 0) {                  // 0x1807BDD30 分配
                    C.l2.push_back(Entry());
                    main.f8 = static_cast<int32_t>(C.l2.size()) - 1;
                }
                AddAccumulate(C.l2[size_t(main.f8)], C.recs, rec, u, g);   // 0x1807B2140
                ++C.st->added;
                usedStore = true;
                target = main.f8;
                targetIsL2 = true;
            }
        }
        if (target < 0) return;
        Entry* e = targetIsL2 ? &C.l2[size_t(target)] : &C.ents[size_t(target)];
        // ── 定稿或入批【0x1807B3D47】：e && e->count > 1 ──
        if (e->cnt > 1) {
            RefineItem it;
            MakeItem(it, eIdx, e->idx4, vis == 0, usedStore, k, off);
            Rec& r = C.recs[size_t(e->idx4)];
            if (r.valid == 0 || !(e->flags & kFlFixed)) {
                // 入 B1 批：B1->in＝{(float)((double)Sbb_ij·(1.0/(double)sw))}
                const double inv = 1.0 / static_cast<double>(e->sumW);
                for (int j = 0; j < 6; ++j) w.b1In[w.nB1][j] = static_cast<float>(static_cast<double>(e->Sbb[j]) * inv);
                w.b1Items[w.nB1] = it;
                ++w.nB1;
                ++C.st->batched;
            } else {
                const int32_t vox[3] = {k[0], k[1], k[2]};
                FinalizeObs(*e, r, vox, u, g, C.tau2, &C.counter);
                ++C.st->finalized;
            }
            // 【BIG-A 新增】r->valid && !(e->flags & 0x40) → N1
            if (r.valid != 0 && !(e->flags & kFlLocked)) {
                Stage& S = w.st[0];
                if (S.nN < C.cap) S.N[S.nN++] = it;
            }
        }
        // ── 每条记录后的批检查：N1 → B1 → N2 → B2 → N3（各 count >= cap 才处理）──
        if (w.st[0].nN >= C.cap) FlushN(C, 0, false);
        if (w.nB1 >= C.cap) FlushB1(C, false);
        if (w.st[1].nN >= C.cap) FlushN(C, 1, false);
        if (w.nB2 >= C.cap) FlushB2(C, false);
        if (w.st[2].nN >= C.cap) FlushN(C, 2, false);
    }
}

/// 一个工人的 TAIL【0x1807B5AE5】：全空则返回；否则 N1、B1、N2、B2、N3 依次「非空即处理」，循环
void RunTail(Ctx& C) {
    Worker& w = C.w;
    for (;;) {
        if (AllEmpty(w)) break;
        if (w.st[0].nN != 0) FlushN(C, 0, true);
        if (w.nB1 != 0) FlushB1(C, true);
        if (w.st[1].nN != 0) FlushN(C, 1, true);
        if (w.nB2 != 0) FlushB2(C, true);
        if (w.st[2].nN != 0) FlushN(C, 2, true);
    }
}

}  // namespace

// 积分池状态【261201】：每线程工作区，由调用方持有、跨帧持久（见头文件）。此前是按账本地址索引的进程级静态表。
struct IntegratePool::Impl {
    std::vector<Worker> ws;
};

IntegratePool::IntegratePool() : impl_(new Impl) {}
IntegratePool::~IntegratePool() = default;
IntegratePool::IntegratePool(IntegratePool&&) noexcept = default;
IntegratePool& IntegratePool::operator=(IntegratePool&&) noexcept = default;
void IntegratePool::Reset() { impl_->ws.clear(); }

// ------------------------------------------------------------------------- --
IntegrateStats IntegrateFrame(VoxelStore& store, const Obs* recs, const int32_t* counts, int threads, const int32_t* hIndex,
                               const IntegrateParams& P, IntegratePool& pool) {
    IntegrateStats st;
    if (threads <= 0 || !recs || !counts || !hIndex) return st;
    int total = 0;
    for (int t = 0; t < threads; ++t) total += counts[t] > 0 ? counts[t] : 0;
    // ① 预分配【0x1807EBCC0】：线程 B 串行，按线程 0..n−1、记录顺序；off<0 跳过
    std::vector<uint64_t> vox(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) vox[size_t(i)] = recs[i].voxel;
    store.Preallocate(vox.data(), hIndex, total, P.grid);
    // 工作区：调用方的池（新会话从初态开始；同一会话内沿用上一帧的 lane／list 旧内容）
    std::vector<Worker>& ws = pool.impl_->ws;
    if (static_cast<int>(ws.size()) < threads) ws.resize(size_t(threads));
    for (Worker& w : ws) w.EnsureListCapacity();
    const int cap = (P.simdMode == 0) ? 1 : kRefineCap;   // 池对象各批容量＝求解器批大小（mode 0→1、2→8）
    const float g = P.grid;
    const float tau2 = (g * g) * 0.75f;                      // Impl+0x1C＝SetGrid 的 (g·g)·0.75f
    // 每线程的切片起点与 Ctx（Ctx 只持引用，可随时重建）
    std::vector<int> begin(static_cast<size_t>(threads), 0), count(static_cast<size_t>(threads), 0);
    std::vector<std::unique_ptr<Ctx>> cs(static_cast<size_t>(threads));
    int maxCount = 0;
    for (int t = 0; t < threads; ++t) {
        count[size_t(t)] = counts[t] > 0 ? counts[t] : 0;
        begin[size_t(t)] = t > 0 ? begin[size_t(t - 1)] + count[size_t(t - 1)] : 0;
        maxCount = std::max(maxCount, count[size_t(t)]);
        Worker& w = ws[size_t(t)];
        w.cap = cap;
        cs[size_t(t)].reset(new Ctx{store, P, &st, w, g, tau2, 0, cap, t, store.entries(), store.layer2(), store.recs()});
        const bool hasRecords = BeginWorker(*cs[size_t(t)], count[size_t(t)]);
        if (!hasRecords) count[size_t(t)] = 0;              // 没有记录：连 TAIL 也不跑
    }
    if (P.schedule == 1) {
        // 等速推进（12 个线程同一绝对速率）：第 i 步各线程处理第 i 条记录；某线程跑完自己的分片就立刻进 TAIL
        // （原版线程 B 作业里工人各自收尾，此时其他线程仍在处理记录）
        for (int i = 0; i < maxCount; ++i)
            for (int t = 0; t < threads; ++t)
                if (i < count[size_t(t)]) {
                    ProcessRecord(*cs[size_t(t)], recs, hIndex, begin[size_t(t)] + i);
                    if (i + 1 == count[size_t(t)]) RunTail(*cs[size_t(t)]);
                }
    } else if (P.schedule == 2 || P.schedule == 3) {
        // 线程池模型：每条记录占 1 个「记录时间」；分片 t 在 start_t 开始，第 s 步处理到 min(count_t, s−start_t)。
        // start_t：诊断给了 threadStart 就用它；否则按 workers/tailCost 做池仿真（W 个工人按提交顺序领取分片，
        // 分片 t 要等某个工人跑完上一个分片（记录＋tailCost）才开始）。threadRates 给出时改为 ⌊s·rate_t⌋。
        // 某线程跑完自己的分片就进 TAIL：schedule 2 在本步末尾（同一步内其他线程的本步记录先处理），schedule 3 立刻。
        std::vector<int> next(static_cast<size_t>(threads), 0), start(static_cast<size_t>(threads), 0);
        std::vector<bool> tailed(static_cast<size_t>(threads), false);
        const bool tailImmediately = P.schedule == 3;
        if (P.threadStart && !P.threadRates) {
            for (int t = 0; t < threads; ++t) start[size_t(t)] = std::max(0, P.threadStart[t]);
        } else if (!P.threadRates) {
            const int W = std::max(1, std::min(P.workers, threads));
            const int cost = std::max(0, P.tailCost);
            std::vector<int> freeAt(static_cast<size_t>(W), 0);
            for (int t = 0; t < threads; ++t) {
                int w = 0;
                for (int q = 1; q < W; ++q) if (freeAt[size_t(q)] < freeAt[size_t(w)]) w = q;
                start[size_t(t)] = freeAt[size_t(w)];
                freeAt[size_t(w)] += count[size_t(t)] + cost;
            }
        }
        int steps = maxCount;
        if (P.threadRates) {
            steps = 0;
            for (int t = 0; t < threads; ++t) {
                const float r = P.threadRates[t] > 0.0f ? P.threadRates[t] : 1.0f;
                steps = std::max(steps, static_cast<int>(std::ceil(static_cast<float>(count[size_t(t)]) / r)));
            }
        } else {
            steps = 0;
            for (int t = 0; t < threads; ++t) steps = std::max(steps, start[size_t(t)] + count[size_t(t)]);
        }
        for (int s = 1; s <= steps; ++s) {
            std::vector<int> finished;
            for (int t = 0; t < threads; ++t) {
                int upto;
                if (P.threadRates) {
                    const float r = P.threadRates[t] > 0.0f ? P.threadRates[t] : 1.0f;
                    upto = std::min(count[size_t(t)], static_cast<int>(std::floor(static_cast<float>(s) * r)));
                } else {
                    upto = s <= start[size_t(t)] ? 0 : std::min(count[size_t(t)], s - start[size_t(t)]);
                }
                while (next[size_t(t)] < upto) {
                    ProcessRecord(*cs[size_t(t)], recs, hIndex, begin[size_t(t)] + next[size_t(t)]);
                    ++next[size_t(t)];
                }
                if (count[size_t(t)] > 0 && next[size_t(t)] == count[size_t(t)] && !tailed[size_t(t)]) {
                    tailed[size_t(t)] = true;
                    if (tailImmediately) RunTail(*cs[size_t(t)]);
                    else finished.push_back(t);
                }
            }
            for (int t : finished) RunTail(*cs[size_t(t)]);
        }
    } else {
        // 串行（02a §6.3）：工人 0..n−1 依次、片内记录升序
        for (int t = 0; t < threads; ++t)
            for (int i = 0; i < count[size_t(t)]; ++i) ProcessRecord(*cs[size_t(t)], recs, hIndex, begin[size_t(t)] + i);
    }
    if (P.schedule != 1 && P.schedule != 2 && P.schedule != 3)        // schedule 1/2/3 的 TAIL 已在各线程跑完分片时执行
        for (int t = 0; t < threads; ++t)
            if (counts[t] > 0) RunTail(*cs[size_t(t)]);
    int valid = 0;
    // ＝Impl+0x747C 的等价量：只数「活着」的条目（cnt>0）所指的输出记录——被两层/同帧合并清零的条目
    // 仍留着旧记录（valid 可能还是 1），原版的计数器在合并时已经把它减掉了。
    {
        const std::vector<Rec>& recsAll = store.recs();
        for (const Entry& e : store.entries())
            if (e.cnt > 0 && e.idx4 >= 0 && size_t(e.idx4) < recsAll.size() && recsAll[size_t(e.idx4)].valid) ++valid;
    }
    st.validCount = valid;
    return st;
}

}  // namespace zfo

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
