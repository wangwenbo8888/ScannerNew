// vf_types.h -- shared data contract of the PointFusion_vc140u rebuild
// (doc §2/§4.1). Named-field Options (the 220B layout has only two
// evidenced fields, design D-4).
#pragma once

#include <cstddef>
#include <cstdint>

#include <string>

namespace vfm {

constexpr int kEntrySize = 0x60;   // evidenced voxel entry size
constexpr int kFrameRecSize = 28;  // tagPointNormal3f + status
constexpr uint32_t kKeySign = 0x80000;  // 20-bit axis packing (EdgeFusion
                                        // family convention)

/// Options: named fields for the two evidenced slots (+0x07 global switch,
/// +0x14 gridSize).
struct Options {
    int32_t global_enable = 1;   // +0x07 (R2: the D global switch byte is
                                 // DAT_ @ RVA 0xAE4380, InsertFrames
                                 // 0x8258E6 `cmp byte[rip+0x2bea93],0` /
                                 // jne continue; enabled = nonzero)
    // +0x14 default evidenced in D 1.6.0.1112: Options default ctor
    // RVA 0x825680 stores 0.5f at +0x14 (mov dword [rcx+0x14],0x3F000000
    // @0x8256a2; R5 evidence-address fix, was recorded 0x825694);
    // applied to both Impl copies (+0x7A88/+0x7B6C, callers
    // RVA 0x8247AA/0x8247B6). 5.5 left this default unresolved.
    float grid_size = 0.5f;      // +0x14 voxel edge (world units)
    // frame filter knobs (D-5: A stores without consuming). R6 (261112):
    // field identity + defaults now D-evidenced. The three SetFramesFilter*
    // exports store into Options copy #1 tail -- SetFramesFilterStrength
    // 0x825D70 -> impl+0x7B58 (= copy#1 +0xD0), SetFramesFilterProportion
    // 0x825D90 -> +0x7B5C (+0xD4), SetFramesFilterRMS 0x825DB0 -> +0x7B60
    // (+0xD8); the Options default ctor 0x825680 writes 90.0f @+0xD0
    // (0x82581E), 60.0f @+0xD4 (0x825828), 0.04f @+0xD8 (0x825832). D's
    // consumption snapshot: point-mode path 0x7F8FC0 reads the three
    // fields, derives filter parameters into impl+0x74D8/0x74A0/0x7480/
    // 0x7484, then runs worker 0x7F7840 over a 0xA0-stride frame vector
    // (a path A does not model, same family as the x0.0625 point-mode gate).
    // 【zg_chain 偏差 261120】跨帧体素融合：原味 min|sdf|（D 稠密 GPU 场景
    // 合理；点级泼溅下"碰巧最贴的邻居写入"赢得 min → 过零面 ±0.5mm 杂讯
    // 抖动——tsdf_shell_fuse D-T3 同款教训）。avg=运行加权平均（单面扫描
    // 场景；两面观测互消风险由 EF 对侧机制负责，本链无两面）。默认 avg。
    bool avg_fuse = true;
    // 【zg_chain 261121】帧内聚合写入：格内先取本帧中位、每帧每格一票
    // （对齐 ZG "每帧整体积分一次"语义——逐点泼溅下激光线内密集点主导场，
    // 密度混叠成跳动；帧内中位+单票消除该偏差）
    bool per_frame_vote = true;
    double filter_proportion = 60.0;   // Options +0xD4 (default 60.0f)
    // R7 (261112) correction of R6-F1: the ctor dword at +0xD8 is
    // 0x3DA3D70A = 0.08f (R6 recorded 0.04 by misdecoding). Confirmed
    // twice: static bytes at 0x825832 AND D's own Options ctor executed
    // in-process (R7 dynamic channel) returned 0.080000 at +0xD8.
    double filter_rms = 0.08;          // Options +0xD8 (default 0.08f)
    double filter_strength = 90.0;     // Options +0xD0 (default 90.0f)
    // 【zg_chain M0 Task 2·261122】融合引擎选择（仅存储：CPU 路径不消费＝零
    // 变化；GPU 引擎落地后由消费点按此分发）。"cpu"＝现役路径。
    std::string engine = "cpu";
    // 【261129 平面拟合积分】0＝沿视线（现役，逐位不变）；1＝平面拟合（实验；仅处理器路径；
    // 每格累积量存 Impl::planeAcc，不动 VoxelEntry——SaveVoxelData 按 sizeof(VoxelEntry) 存盘）
    int integrate_mode = 0;
};

/// 0x60-entry semantic face (field-level layout unevidenced, design D-6).
struct VoxelEntry {
    uint64_t key = 0;       // packed 20bit x 3 (+sign bits)
    uint8_t valid = 0;
    float frame_index = 0.0f;
    float tsdf = 0.0f;      // signed distance / τ. Ray mode: truncated to [-1, 1]; plane mode (integrate_mode=1): untruncated, |tsdf| ≤ r/τ
    float weight = 0.0f;   // Ray mode: frame-vote count; plane mode: Σw (窗内采样权重和)
    // R2 (261111): unit sensor->voxel observation ray of the write that
    // set tsdf (models the D entry's homogeneous v2/w, whose unit vector
    // feeds the MC corner-usability gate dot(u_nb, u_center) > -0.5 --
    // D RVA 0x1807a2f5b, -0.5 double @0x9C5F20; 5.5 FUN_1807a2c90 L66/L76)
    // 【261129 平面拟合积分】Plane mode stores the unit surface normal toward the sensor instead — the MC neighbor gate then reads as normal consistency (same threshold).
    float px = 0, py = 0, pz = 0;
};

/// 28-byte frame record semantics (point + normal + status).
struct FramePoint {
    float x, y, z;
    float nx, ny, nz;
    uint32_t status;
};

// evidenced constants
// R4 (261111): the InsertFrames path threshold is a DIVISION, not a
// multiply. D insf kernel inline gate RVA 0x7F6DA1-0x7F6DBD (the insf
// shell 0x825934's sole callee 0x7F6B90): vcvtsi2ssl [impl+0x7B64] -> int
// divisor, vmovss [impl+0] (grid float), vdivss -> threshold = grid / N.
// impl+0x7B64 = Options copy #1 (+0x7A88) field +0xDC, whose default ctor
// RVA 0x825680 stores 15 at +0xDC (movl $0xf,0xdc(%rcx) @0x82583C; the
// ctor is applied to both impl copies +0x7A88/+0x7B6C at 0x8247AA/0x8247B6)
// -> effective default threshold = grid / 15 (~= grid x 0.0667, 6.7 percent
// looser than grid x 0.0625). The x0.0625 constant form is D's SEPARATE
// point-mode gate site 0x7F7100 (caller 0x7F8C62) -- not the InsertFrames
// path; A models InsertFrames only, so it follows the /15 field form.
constexpr int kKeyframeDispDivisor = 15;  // threshold = grid / 15 (compared
                                          // against SQUARED displacement)
// rotation gate threshold is 0.05 DEGREES in D (RVA 0x7F71FB-0x7F7252:
// acos of the first-row dot of current vs previous keyframe rotation
// (sensor x-axis angle, no (tr-1)/2 normalization, no clamp), result
// x180/pi converted to float, comiss vs 0.05f@0x9C5990, ja) --
// 0.000873 rad. R2 (261111): the pi literal in D is 3.1415926535 (10
// digits, double @0x9C5D48 = 0x400921FB54411744; 5.5 pseudocode
// FUN_1807f6ed0 L109 carries the same literal), not full-precision pi.
constexpr double kKeyframeRotGateDeg = 0.05;    // DEGREES
// triangle-rate estimate: active voxels x 1.1 / frame records; default
// return 1.0 when empty (D RVA 0x82C7E0 loads 1.0f@0x9C5AF0 up front)
constexpr double kTriRateFactor = 1.1;          // active voxels x 1.1 / frames
// MC corner-usability ray gate (R2, 261111): a neighbor corner entry is
// usable only when unit(entry_ray) . unit(center_ray) > -0.5 -- D lookup
// RVA 0x1807a2f5b (vcomisd vs -0.5 double @0x9C5F20, jbe -> unusable);
// 5.5 FUN_1807a2c90 L66/L76/L97 identical form
// 【zg_chain 偏差 261120】原 D/5.5 实证 -0.5（防正反两面观测互踩）。zg_chain
// 单遍单面扫描数据无正反混观，-0.5 在斜视角下误杀邻角 → 立方体 8 角不全
// 被整块跳过 → 网格碎片化（实测最大连通域仅 9.4%）。放宽至 -0.95（基本只
// 拦近乎正对的极端冲突）；稠密多帧数据建议恢复 -0.5。
constexpr double kCornerRayGate = -0.95;

// 【zg_chain 偏差 261127·构网格端点吸附】D 原版 MC（及本仓复刻件）对每条被
// 等值面切到的棱各出一个独立顶点：格点贴近等值面（|tsdf| 很小）时，与它相连
// 的 2～3 条棱的交点互相只差几微米 → 同一位置冒出多个顶点＋大量针状小三角。
// 倾斜板面每隔 grid/tan(tilt)（本数据 ~9.6mm）正好穿过一层格点，表现为贯穿
// 全板、每隔 ~10mm 一条的「长条亮带」（399 帧实测：18.6% 顶点恰落格点层、
// 带内顶点密度 1.72×、9.86% 顶点 0.1mm 内有近邻）。
// 偏差：交点离端点 c0/c1 中 |tsdf−iso| 较小的一端更近、且该端 |tsdf−iso| <
// kMcSnapEps 时，顶点吸附到该端点（位置＝格点、键＝格点键 ^ kMcSnapKeySalt），
// 同一格点各棱共用一个顶点，其间的小三角由既有「锚碰撞门」自然滤除。
// 位移上界＝该格点到等值面的距离＝kMcSnapEps·τ（τ＝3×grid）＝grid/10；grid
// 0.5mm 时 0.05mm（表面自身粗糙度 p16~p84≈0.36mm；实测该指标与网格总表面积
// 均不变）。取值依据（399 帧实测）：1/60（0.025mm）带内密度比仅降到 1.29、
// 0.1mm 内有近邻的顶点 1.71%；1/30 降到 1.11 / 0.37%，线框已与常规区域无异。
// 判定只依赖棱两端 tsdf——同一物理棱在相邻立方体内（含相反遍历方向）结论与
// 位置位模式均一致：CPU/GPU 逐位对拍前提（GPU vfg_mc.cu mcVertexOnEdge 同式
// 镜像），也消除了近零端点下反向遍历位数不一触发归并段幂等门硬错的隐患。
constexpr double kMcSnapEps = 1.0 / 30.0;   // tsdf 单位（＝grid/10 ÷ τ）
// 吸附顶点键＝格点键 ^ 盐：与棱键（k_lo·φ ^ k_hi）区分，且原点格键 0 不落
// 空槽哨兵值
constexpr uint64_t kMcSnapKeySalt = 0x517CC1B727220A95ull;

uint64_t PackKey(int32_t x, int32_t y, int32_t z);
void UnpackKey(uint64_t key, int32_t& x, int32_t& y, int32_t& z);

}  // namespace vfm
