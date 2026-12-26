#pragma once
// ============================================================================
// GlobalOptimObject.h — D 全局优化对象（02-⑦ 收尾批处理；IPipelineObject 落地）
//
// 职责（客户端扫描流水线.md §四 / 07 设计方案 §4.4）："GBA + 重融合"成对批算：
//   1 sceneFeed->notifyFreeze(true)（批处理期间 display 保持末帧）
//   2 装配 GlobalBAInput：观测累加器快照逐帧 {R_init, t_init, markerObs[]}；
//     软先验 = setExistingPrior 注入（有先验位置/σ）∪ obs 中 isHighPrecision id
//     （缺先验位置的 id 无法加残差，warn 跳过）
//   3 Ceres GBA（global_ba_cpu，位姿参数化由算子内部完成——R_init/t_init 直喂，
//     算子转四元数参与优化）→ 修正位姿数组
//   4 重融合（成对语义）：marker——新 MarkerCloudFuseCPU 实例按修正位姿重放全部
//     观测（体素 5mm 与 C 线对齐——261017 修复：原默认 0.5mm 致重放点数爆涨）；
//     laser——未降级（degradedLaser()==false，kNoLaserSlot 帧=本帧无激光）
//     → 新融合实例重放全部缓存激光帧；降级 → 近似路径：无激光修正重融合（沿
//     C 线初值融合结果不重算激光——简化，记 Degraded）
//   5 cloudRepo->write(tag)（句柄 tag 形态）+ sink 完成事件
//   6 notifyFreeze(false) + pushCloudSnapshot(修正点云)
// GBA 失败 → Fault 上报 + 沿初值位姿重融合兜底（Degraded）；cancel 在 GBA 后/
// 重融合帧间设检查点，取消时安全退出（解冻恢复、不推送不入库）。
//
// 观测来源：C 扫描流水线攒的 FrameObsAccumulator（run 入参 / attachObs 注入）——
// 不能从融合累积器取（体素去重云已丢逐帧结构）。
//
// 生命周期：ctor → setExistingPrior(可选，02 在 ⑦ 前) → configure(deps) →
//   run(阻塞批算) 或 attachObs + start()/stop()（IPipelineObject 适配，内部即
//   后台 run / cancel+join，语义同 B 标定计算流水线）。
// ============================================================================
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "pipelines/IPipelineObject.h"
#include "pipelines/ISceneFeed.h"
#include "pipelines/PipelineDeps.h"
#include "pipelines/PipelineEventSink.h"
#include "pipelines/calibcompute/CalibComputeTypes.h"        // ProgressCb/CancelToken
#include "pipelines/globaloptim/GlobalOptimTypes.h"
#include "pipelines/globaloptim/gba_frame_health.h"
#include "pipelines/globaloptim/gba_pose_gate.h"
#include "pipelines/globaloptim/laser_edit_exclusion.h"
#include "pipelines/globaloptim/laser_pose_consistency.h"
#include "pipelines/pointcloud_final_source.h"   // 终版点云来源枚举与三级回退判定（261226 三期全切）
#include "pipelines/scan/FrameObsAccumulator.h"
#include "scanning/global_optim/global_ba_cpu.h"   // calib::GlobalBAParams（baParamsOf 返回类型）
#include "zfo/zfo_api.h"                           // 261212 Z6 原版 PointFusion 复刻引擎

namespace Scanner::pipeline {

#ifdef JMW_BUILD_CUDA
// 激光重放窄接口（host xyz + 位姿 R/T；逐帧 fuse）。生产实现有两种：
//   · ShellMcReplayFuse（261226 收工「TSDF 接 MC」，缺省）——带截断带 TSDF＋经典 Marching Cubes：
//     收工只调 extractMesh（顶点＝终版点云，三角＝显示与落盘）；
//   · TsdfReplayFuse（261226 三期全切的数据 TSDF 重放表）——legacy 模式使用：extract＝零交叉表面点。
// 测试注入假实现免 GPU。fuse 返回 false=本帧失败/异常——调用方聚合（>0 帧 → 第 1 级不可用＋Degraded＋
// 1609 一次）。终版法线由框架算视线法线，不经此口。
struct ILaserReplayFuse {
    virtual ~ILaserReplayFuse() = default;
    virtual bool fuse(const std::vector<float>& xyz, const double R[9], const double T[3]) = 0;
    virtual bool extract(std::vector<float>& xyzInterleaved) = 0;   // false＝提取失败或为空
    /// 261226 收工「TSDF 接 MC」：重放结束取网格（mc 模式的终版点云＋显示与落盘都出自它）。
    /// 缺省不支持——legacy 模式的 TsdfReplayFuse 走缺省（返回 false）
    virtual bool extractMesh(std::vector<float>& vertsInterleaved, std::vector<uint32_t>& tris) { return false; }
};
#endif

class GlobalOptimObject : public IPipelineObject {
public:
    struct Config {
        // 阈值类透传 GlobalBAParams（未列字段用 09 默认；软先验 σ 默认=09 默认 0.001）
        int    maxIterations = 200;
        double tolerance = 1e-10;
        bool   enablePoseGraphPreopt = true;
        bool   useSoftPrior = true;
        double defaultPriorSigma = 0.001;
        double sigmaObserved = 0.01;
        // 261004 真机事故加固：每 Ceres 阶段（含 PGO 预优化）求解时长上限（秒）。
        // 【为什么】真机 2020 帧会话在「GBA 批算」卡 5 分钟+：tolerance=1e-10 +
        // maxIterations=200 等价必跑满 200 迭代，千帧级单迭代秒级 → 总时长无上界；
        // 且关程序时 AppContext 析构 join 收尾线程 → 进程挂死在优化器里被 Task 杀。
        // 60s×最多 4 阶段 ≈ 最坏 4 分钟封顶；到时 Ceres 保当前最优迭代值（非硬
        // 失败），下游按既有 NO_CONVERGENCE 口径标 Degraded 继续走，不丢结果。
        // 0 = 不限（离线工具语义）。详见 09 GlobalBAParams 同名字段注释。
        double maxSolveSecondsPerPhase = 60.0;
        // 261004：标点会话（MarkerOnly）跳过 GBA 批算——初值位姿直接重融合。
        // 【为什么】真机 4888 帧标点会话 PGO 单迭代 >5 分钟（时间上限/取消都
        // 只在迭代间生效，单迭代卡死超限）：稠密闭环边 × 34K 位姿参数使稀疏
        // Cholesky 填充爆炸。标点会话价值在点云本身，批算收益不抵分钟级卡顿
        // ——走既有降级路径（质量 Degraded 如实标注）。激光会话保留批算（帧
        // 数通常较低且收益直接）；帧子采样/关键帧化后可再放开（待办）。
        bool   skipBatchSolve = false;
        // 261030 GBA 关键帧上限：观测帧超限时只解关键帧（每 stride 帧取一），
        // 非关键帧位姿＝关键帧全局修正 ∘ 初始相对位姿（C_k·T_init_i）。根因：
        // Ceres 在 >~6K 帧病态（45K+ 参数 numeric factorization 失败——15025
        // 帧会话 GBA=fail 无重放实证）。0=不设限（旧行为）
        int    gbaKeyframeCap = 4000;
        // 261029 D 线激光重放体素（mm）——须与 C 线会话融合同参（否则重放计数/
        // 精度口径漂移；02 按会话体素档注入，默认五链验证口径 0.25）
        float  laserVoxelSizeMm = 0.25f;
        // ── 261206 PGO 预优化口径与验收门（真机趟 3：PGO 39.7 万边超时未收敛——60s 时限
        //    内只迭代 3 次、白等 107s，其半成品位姿被当作批量优化的起点；详见 09
        //    GlobalBAParams 同名字段。验收门判的是最终用于重放的位姿，见 gba_pose_gate.h）──
        bool   pgoRequireConvergence = true;   // PGO 未收敛（超时）＝回退预优化初值
        int    pgoMaxEdges = 100000;           // PGO 边数超过即跳过预优化（0＝不限）
        GbaPoseGateConfig poseGate;            // 位姿修正量验收门（maxExceedFrac<0＝关）
        // ── 261206 激光重放位姿一致性门（体素膨胀）：真机趟 4 的修正位姿让同一批原料点的
        //    融合格数 +111%（7.45°/34.7mm，幅度门拦不住）。量「修正位姿 vs 实时位姿下同一批
        //    原料点占据的体素格数」，膨胀超过 laserPoseVoxelInflateMax＝放弃优化位姿（沿
        //    实时位姿重放＝扫描中看到的点云）。缺省关＝原行为；config global_ba.*
        //    （02 装配时注入）。见 laser_pose_consistency.h
        bool   laserPoseVoxelGate = false;
        double laserPoseVoxelInflateMax = 0.05;
        // ── 261212 自 zg_chain 沙盒移植：BA 后逐帧体检（隔离坏残差/少观测帧不进重放）──
        GbaFrameHealthConfig frameHealth;
        // ── 261212 自 zg_chain 沙盒移植：Z6 原版融合复刻重放构网（ZGOrigFusion / GPU 全量帧）──
        bool zgOrigFusionEnabled = false;
        bool zgOrigFusionUseGpu = false;   // true＝GPU 全量帧 InstantMesh 构网（不抽 1/46，~10s 出同等致密成品）；false＝CPU ZGOrigFusion
        zfo::OrigFusionConfig zgOrigFusionCfg{};
        std::string zgOrigFusionOutPath = "artifacts/zg_orig_fusion_mesh.ply";
        int zgOrigFusionMaxFrames = 300;   // 均匀抽帧上限（仅 CPU 后端使用；GPU 全量不抽帧）
        int zgOrigFusionMinHitFrames = 1;  // 261213 终局 GPU 构网跨帧最小命中数（同 live_mesh_preview）
        int zgOrigFusionCarveSteps = 0;    // 261213 终局 GPU 构网自由空间雕刻步数（同 live_mesh_preview）
        // ── 261220 收工定档（config zg_orig_fusion.autoFitGrid/gridBudgetSlots/gridMaxFactor；
        //    设计 docs/plans/2026-12-20-点云融合切换TSDF-二期-design.md §5）：建 GPU 终局构网器前
        //    按将投喂的同一批帧数各候选格长的 TSDF 槽数，取装得下预算的最细格长（请求格长为上限）。
        //    Z6 表到 85% 容量会静默停建，0.1 mm 档扫大物体时终版点云会静默截断──
        bool zgOrigFusionAutoFitGrid = true;
        long long zgOrigFusionGridBudgetSlots = 45000000LL;
        int zgOrigFusionGridMaxFactor = 8;
        // ── 261226 三期全切：收工重放表（数据 TSDF）与实时表同参——02 自 config pointcloud_fusion.live* 注入 ──
        int    tsdfMinHitFrames = 1;             // 独立命中帧数门（同 liveMinHitFrames）
        size_t tsdfMaxSurfacePoints = 16000000;  // 终版提取缓冲上限（同 live_maxSurfacePoints；再受显存预算约束）
        // ── 261226 收工「TSDF 接 MC」（设计 docs/plans/2026-12-26-收工TSDF接MC出点云-design.md §6／§7；
        //    02 自 config tsdf_shell_mc.*／global_optim.* 注入）──
        //    全局优化后：带截断带的 TSDF 融合优化后位姿的原料点 → 经典 Marching Cubes 出网格 → 终版点云取
        //    网格顶点送后处理。Z6 的收工重放让位（LiveMeshGpuBuilder／CPU 复刻件在收工不再创建）。
        //    finalSourceLegacy=true＝回到本设计之前的行为（Z6 收工重放＋数据 TSDF 重放出终版点云）——
        //    回退开关，保留一个版本期（config global_optim.finalSource = mc | legacy）
        bool   finalSourceLegacy = false;
        bool   shellMcEnabled = true;
        float  shellMcTruncFactor = 2.0f;
        float  shellMcLateralFactor = 1.5f;
        int    shellMcMinHitFrames = 2;
        float  shellMcMinWeight = 0.25f;
        // 降档兜底阈值。缺省 0.9 而非算子缺省 0.6：收工表的容量是「≥1.25×估算数的最小 2 的幂」，装得下的扫描
        // 表负载天然可到 80%——阈值 0.6 会把装得下的扫描白白降档变粗。0.9＝只在表快满时才降档（人工裁定「容量不够靠降档」）
        double shellMcRegridLoad = 0.90;
        float  shellMcCornerRayGateDot = -0.5f;
        // 收工定档：带内体素数≈窄带估算×此系数。缺省 1.5＝261226 真机实测（0.3 mm／0.1 mm 两趟「在用槽／带内估算」
        // ＝0.606／0.614，原推算值 2.5 偏大 1.64 倍）；人工「可以」后改。改它之前须先有数格修复（否则表更小更易降档）
        double tsdfBandFactor = 1.5;
        std::string shellMcOutPath = "artifacts/tsdf_mc_mesh.ply";
    };

    /// GBA 执行函数（测试注入假 09 适配；空=真 GlobalBundleAdjustmentCPU::Execute）
    using GbaFn = std::function<calib::GlobalBAResult(const calib::GlobalBAInput&,
                                                      const calib::GlobalBAParams&)>;
#ifdef JMW_BUILD_CUDA
    using LaserReplayFuseFactory = std::function<std::unique_ptr<ILaserReplayFuse>()>;
#endif

    explicit GlobalOptimObject(Config cfg = {});
    ~GlobalOptimObject() override;                   // 安全网：stop()（join 后台线程）
    GlobalOptimObject(const GlobalOptimObject&) = delete;
    GlobalOptimObject& operator=(const GlobalOptimObject&) = delete;

    // —— 装配期注入（02 在 ⑦ 前调用）——
    /// existingMarkers 高精度先验（来源 06 点云仓库——02 侧装配）：
    /// globalIds 已对接（C 侧 hpGlobalIds 下标语义）；xyz3n 为 3n 展平 x,y,z；
    /// sigma 每点一个（空/缺项=09 默认 σ）
    void setExistingPrior(std::vector<int> globalIds, std::vector<double> xyz3n,
                          std::vector<double> sigma);

    /// 261206：Config → 09 GlobalBAParams 映射（含 PGO 预优化口径）。纯映射＋开发期
    /// env 覆盖（JMW_FC_GB_PGO_CONV=0/1、JMW_FC_GB_PGO_EDGES=边数），真机调参与
    /// 对照用；生产路径只经 Config
    static calib::GlobalBAParams baParamsOf(const Config& cfg);
    /// 261206：生效的验收门阈值（Config.poseGate＋env 覆盖 JMW_FC_GB_GATE_ROT/TRANS/FRAC）
    static GbaPoseGateConfig gateConfigOf(const Config& cfg);
    /// 261206：生效的激光重放位姿一致性门配置（Config.laserPoseVoxelGate／InflateMax＋env
    /// 覆盖 JMW_FC_GB_LVOX=0/1、JMW_FC_GB_LVOX_MAX=膨胀率上限）
    static LaserPoseVoxelGateConfig laserVoxelGateConfigOf(const Config& cfg);

    /// 261206 激光编辑排除（按来源帧）：livePositions＝扫描中被用户删除的融合点世界位置
    ///（按实时位姿融合时的位置——03 撤销历史口径，02 在终局遍前注入）。激光重放时对每帧
    /// 原料点按「实时位姿」求其当时所在体素格（与实时融合同一栅格：laserVoxelSizeMm），
    /// 落在被删格里的原料点不参与重放——无论全局优化把位姿修正多少，被删体素都不会被
    /// 同一批原料重新填上（原「终版云按位置 0.5mm 剔除」追不上毫米级位姿修正：趟 3 被
    /// 删 28.5 万点只拦住 4.5 万）。空集＝不启用。详见 laser_edit_exclusion.h
    void setLaserEditExclusions(const std::vector<cv::Point3f>& livePositions) {
        laserEditExclusions_ = livePositions;
    }
    /// 261206 激光删除账（带定案水位——见 laser_edit_exclusion.h 的 LaserEditLedger）：续采
    ///（M 启采）时已定案的删除只对定案之前的帧生效，定案之后重扫进同一格的点是新的、不
    /// 排除。与 setLaserEditExclusions（关闭会话时尚未定案的删除＝对全部帧生效）可同时
    /// 使用：run 内两本账合并（逐格取最大水位）
    void setLaserEditLedger(const LaserEditLedger& ledger) {
        laserEditLedger_ = ledger;
        hasLaserEditLedger_ = true;
    }

    // —— IPipelineObject ——
    Scanner::Result configure(const PipelineDeps& deps) override;   // sink/sceneFeed/cloudRepo

    /// 阻塞批算（02 ⑦ 触发）：freeze→GBA→重融合→写仓库→解冻推送（步骤见文件头）
    Scanner::Result run(FrameObsAccumulator& obs, const ProgressCb& cb, CancelToken& cancel);
    const GlobalOptimOutput& output() const;         // 上一次 run 产物（未 run 过为空壳）

    // —— IPipelineObject 适配（内部即 run/取消，见文件头）——
    void attachObs(FrameObsAccumulator& obs);        // start() 异步 run 的观测源
    Scanner::Result start() override;                // 后台线程对 attachObs 观测源 run
    void stop() override;                            // cancel + join
    bool isRunning() const override;

    // —— 测试注入（configure 前调用）——
    void attachTestGba(GbaFn fn);
#ifdef JMW_BUILD_CUDA
    void attachTestLaserFuseFactory(LaserReplayFuseFactory f);
#endif

private:
    Scanner::Result runLocked(FrameObsAccumulator& obs, const ProgressCb& cb,
                              CancelToken& cancel);
    calib::GlobalBAParams gbaParams() const;

    Config cfg_;
    std::vector<int> priorIds_;                      // setExistingPrior（软先验）
    std::vector<double> priorXyz_;                   // 3n 展平
    std::vector<double> priorSigma_;                 // 每点 σ（空/缺=09 默认）
    std::vector<cv::Point3f> laserEditExclusions_;   // 261206 被删融合点世界位置（按来源帧排除用）
    LaserEditLedger laserEditLedger_;                // 261206 已定案的删除账（带帧水位）
    bool hasLaserEditLedger_ = false;                // 上项是否注入过
    GbaFn gbaFn_;                                    // 空=真 09 GBA
#ifdef JMW_BUILD_CUDA
    LaserReplayFuseFactory laserFactory_;            // 空=真适配器
    std::unique_ptr<ILaserReplayFuse> replayLaser_;  // 最近一次 run 的重放实例（句柄保活）
#endif
    ICloudRepoWriter* cloudRepo_ = nullptr;          // run 尾自动写（configure 记录）
    ISceneFeed* sceneFeed_ = nullptr;                // 冻结/解冻 + 修正点云推送
    std::unique_ptr<PipelineEventSink> sink_;        // 事件出口（configure 内建）
    bool configured_ = false;

    GlobalOptimOutput out_;
    FrameObsAccumulator* attachedObs_ = nullptr;     // start() 路径观测源
    std::mutex runMutex_;                            // run/start 不可重入
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::shared_ptr<CancelToken> cancelToken_;       // start/stop 路径令牌（start 重建）
};

} // namespace Scanner::pipeline
