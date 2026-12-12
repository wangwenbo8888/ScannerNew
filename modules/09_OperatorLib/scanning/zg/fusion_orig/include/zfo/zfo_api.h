#pragma once
// ============================================================================
// zfo_api.h — 【261129/30 原版复刻引擎 ZFO】总装：ZGOrigFusion
// ----------------------------------------------------------------------------
// 按对标软件 EXE（RigelScan 2025.3.19）收工流程驱动各模块，语义与原版 `ZGAPI_PointFusion` 一致：
//   构造（＝Options 默认值＋EXE 覆盖＋SetGrid 推导）→ SetCamParam → 逐帧 InsertFrames → Reconstruct → 取网格。
// 每帧 InsertFrames（核心 0x1807F6B90）：
//   前处理 wparam（0x1807AE250）→ 关键帧门 → 阶段 1（就地传感器→世界）→ 阶段 2（邻居/切向/分值/自适应半径²）
//   → 阶段 3（切向平滑）→ 阶段 4（铺开＋上下文 A→D → 观测记录）→ 显卡作业的处理器版（块分配＋h_index）
//   → 线程 B：积分**上一帧**的观测记录（预分配＋BIG-A）。流水线照原样滞后一帧；末帧的记录不积分。
// 已知偏差（见设计文档 §5、PROGRESS）：原版显卡块分配里「同帧两新块同桶只分配一个」的赢家由线程调度决定、
// 不可复刻，复刻件默认全部分配（allocAllBlocks）。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/scanner_api.h"
#include "zfo/zfo_context.h"
#include "zfo/zfo_hash.h"
#include "zfo/zfo_integrate.h"
#include "zfo/zfo_reconstruct.h"
#include "zfo/zfo_store.h"
#include "zfo/zfo_types.h"

namespace zfo {

struct OrigFusionConfig {
    double grid = 0.5;                 // Options+0x14（EXE：运行时值，下限 0.05）
    int threads = 0;                   // CreateContext 第 1 参；0＝硬件线程数
    float focal = 0.0f;                // SetCamParam(f, w, h)：EXE 无相机时 (0, 1280, 1024)
    float camW = 1280.0f;
    float camH = 1024.0f;
    float opt30 = -100.0f;             // Options+0x30/+0x34（EXE 由图像尺寸算出；无相机时 −100/−734）
    float opt34 = -734.0f;
    float neighborDist = 2.0f;         // Options+0x18：阶段 2 的邻居阈值（mm）
    float radiusFactor = 2.5f;         // Options+0x1C：自适应半径²＝它²×阶段 2 标量
    int keyframeDivisor = 15;          // Options+0xDC
    float keyframeAngleDeg = 0.05f;    // Options+0xE0
    uint8_t opt2 = 0;                  // Options+0x02（Reconstruct 的「过滤」步；需要标记点数据，没有则整步返回）
    bool allocAllBlocks = true;        // false＝模拟原版的同桶丢块（按扫描序先到先得），仅对照用
    int simdMode = 2;                  // 求解器路径：2＝AVX 批 8（本机原版），0＝标量
    float windowScale = 1.0f;          // 【261201 调参键】铺开窗口倍数：判定半径 R 与枚举半径 r 同乘此值（1＝原版；须为有限正数，调用方校验）
    // 【261201 构网侧调参】（调参攻关；默认＝原版，结果逐位不变）
    bool recRegularize = true;         // Reconstruct 的梯度投影开关（原版 EXE 收工传 true）
    ReconstructTuning recTuning;       // 构网可调常数（位置邻域平均、顶点保形平滑等；全默认＝原版）

    nlohmann::json toJson() const {
        return nlohmann::json{
            {"gridMm", grid},
            {"threads", threads},
            {"neighborDistMm", neighborDist},
            {"radiusFactor", radiusFactor},
            {"keyframeDivisor", keyframeDivisor},
            {"keyframeAngleDeg", keyframeAngleDeg},
            {"allocAllBlocks", allocAllBlocks},
            {"simdMode", simdMode},
            {"windowScale", windowScale},
            {"recRegularize", recRegularize},
            {"recAvgRadius", recTuning.avgRadiusCells},
            {"recSmoothIters", recTuning.smoothIters},
        };
    }

    static OrigFusionConfig fromJson(const nlohmann::json& j) {
        OrigFusionConfig c;
        if (!j.is_object()) return c;
        c.grid = j.value("gridMm", c.grid);
        c.threads = j.value("threads", c.threads);
        c.neighborDist = j.value("neighborDistMm", c.neighborDist);
        c.radiusFactor = j.value("radiusFactor", c.radiusFactor);
        c.keyframeDivisor = j.value("keyframeDivisor", c.keyframeDivisor);
        c.keyframeAngleDeg = j.value("keyframeAngleDeg", c.keyframeAngleDeg);
        c.allocAllBlocks = j.value("allocAllBlocks", c.allocAllBlocks);
        c.simdMode = j.value("simdMode", c.simdMode);
        c.windowScale = j.value("windowScale", c.windowScale);
        c.recRegularize = j.value("recRegularize", c.recRegularize);
        c.recTuning.avgRadiusCells = j.value("recAvgRadius", c.recTuning.avgRadiusCells);
        c.recTuning.smoothIters = j.value("recSmoothIters", c.recTuning.smoothIters);
        return c;
    }
};

/// 原版复刻引擎（独立于现有 zg::fusion 引擎）
class SCANNER_API ZGOrigFusion {
public:
    explicit ZGOrigFusion(const OrigFusionConfig& cfg);
    ~ZGOrigFusion();
    ZGOrigFusion(const ZGOrigFusion&) = delete;
    ZGOrigFusion& operator=(const ZGOrigFusion&) = delete;

    /// 一帧【核心 0x1807F6B90】。pts 就地变换到世界系（与原版相同；调用方要保留传感器系坐标请自备拷贝）。
    /// 位姿 16 个 double 行主序（平移在第 3/7/11 个）。被关键帧门挡掉时四阶段不跑、返回 false（帧计数仍 +1）。
    bool InsertFrames(Pnf* pts, int n, const double pose16[16]);

    /// 构网（原版 Reconstruct）。在最后一次 InsertFrames 之后调用；末帧记录按原版不积分。
    bool Reconstruct(MeshOut& mesh, std::string* err = nullptr);

    /// ClearAll：条目、记录、块表、位姿、计数清零；参数与缓冲保留
    void ClearAll();

    // ---- 诊断/对账用 ----
    int frameCount() const { return frameCount_; }                      // Impl+0x24
    bool lastFrameRan() const { return lastRan_; }                      // 上一帧是否过了关键帧门
    float wparam() const { return wparam_; }                            // Impl+0x0C
    float radius2() const { return radius2_; }                          // Impl+0x18
    float coef() const { return coef_; }                                // Impl+0x08
    int threads() const { return threads_; }
    bool allocAllBlocks() const { return cfg_.allocAllBlocks; }          // false＝模拟原版的同桶丢块
    float windowScale() const { return cfg_.windowScale; }               // 铺开窗口倍数（1＝原版）
    float neighborDist() const { return cfg_.neighborDist; }             // 邻点判定距离 mm（2＝原版）
    int recAvgRadius() const { return cfg_.recTuning.avgRadiusCells; }    // 构网侧：位置邻域平均半径（格；0＝原版）
    int recSmoothIters() const { return cfg_.recTuning.smoothIters; }      // 构网侧：顶点平滑轮数（0＝原版）
    bool recRegularize() const { return cfg_.recRegularize; }              // 构网侧：梯度投影开关（true＝原版）
    const VoxelStore& store() const { return store_; }
    const BlockHash& hash() const { return hash_; }
    /// 上一帧阶段 4 的观测记录（按线程 0..n−1 顺序拼接）与每线程条数
    const std::vector<Obs>& lastRecords() const { return lastRecs_; }
    const std::vector<int32_t>& lastCounts() const { return lastCounts_; }
    /// 上一帧每点的阶段输出（世界系点、切向 T3、分值 S、深度 bufZ、图像项 bufR2）
    const std::vector<Pnf>& lastWorld() const { return world_; }
    const std::vector<float>& lastTangent() const { return T3_; }
    const std::vector<float>& lastScore() const { return S_; }
    const std::vector<float>& lastDepth() const { return bufZ_; }
    const std::vector<float>& lastImageTerm() const { return bufR2_; }
    const IntegrateStats& lastIntegrateStats() const { return lastStats_; }
    /// 上一次积分用的相机位置（被积分那一帧位姿的平移，float）
    void lastCam(float out[3]) const { out[0] = cam_[0]; out[1] = cam_[1]; out[2] = cam_[2]; }

    /// SetGrid 推导（审核报告 §2.7）：系数（模式 O[0]∈{0,2}，g>0.2 取 max(2−g, 0.7)）与权重类参数初值
    static float DeriveCoef(double g);
    static float DeriveWIn(double g);

private:
    void Stage4(int n);

    OrigFusionConfig cfg_;
    int threads_;
    float coef_, wIn_, o18sq_, winR2_, invO34_, invGrid_;
    float grid_;
    // Impl 状态
    int frameCount_ = 0;
    bool firstFrame_ = true;
    bool lastRan_ = false;
    float wparam_ = 0.0f, radius2_ = 0.0f, s2Mean_ = 0.0f;
    Pose cur_{}, prev_{};                 // +0x4058 当前位姿、+0x40D8 上一次（过门的）位姿
    // 每帧缓冲
    std::vector<float> bufZ_, bufR2_, T_, T3_;
    std::vector<float> S_;
    std::vector<Pnf> world_;
    // 阶段 4 输出与流水线
    std::vector<Obs> lastRecs_, prevRecs_;
    std::vector<int32_t> lastCounts_, prevCounts_, prevIndex_;
    float cam_[3] = {0.0f, 0.0f, 0.0f};
    IntegrateStats lastStats_;
    // 存储
    BlockHash hash_;
    VoxelStore store_;
    IntegratePool pool_;         // 【261201】积分池状态：跨帧持久、清场时重置（不再用进程级静态表）
};

}  // namespace zfo
