#pragma once
// ============================================================================
// live_mesh_api.h — 261212 自 zg_chain 沙盒移植：实时三角面预览引擎与直连渲染
// ----------------------------------------------------------------------------
// 纯 C++ 公共头（零 CUDA、零 OSG、零 Qt 依赖），供 07_PipelineManager、app、
// 03_Rendering 直接引用。实现封在独立动态库 LiveMeshEngine.dll：
//   - LiveMeshSession：满丢有界队列 + 独立构网线程 + GPU 实时构网（原厂
//     InstantMesh 净室重写 19 核）＋ CPU 兜底，自动维护世界系精确包围盒。
//   - LiveGlInterop：在 LiveMeshEngine.dll 同一份 CUDA 运行时内完成 GL VBO
//     登记 → 显卡内部 D2D 拷贝 → 解映射，零跨 DLL CUDA 上下文冲突。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#ifdef _WIN32
#  ifdef LIVE_MESH_EXPORTS
#    define LIVE_MESH_API __declspec(dllexport)
#  else
#    define LIVE_MESH_API __declspec(dllimport)
#  endif
#else
#  define LIVE_MESH_API __attribute__((visibility("default")))
#endif

namespace jmw::livemesh {

struct LiveMeshParams {
    bool enabled = false;             // 总开关（默认关＝产线零回归）
    std::string engine = "gpu";       // "gpu"（默认，失败自动回退 cpu）| "cpu"
    bool followUiResolution = true;   // true＝格长自动跟随界面点云分辨率档（0.1/0.2/0.5/1.0mm）；false＝用下方固定 gridMm
    float previewGridScale = 3.0f;    // 实时预览格长倍率（仅影响扫描期预览成面速度，不影响底层点云/终版精度）
    float minGridMm = 0.01f;          // 261212 实时构网最小格长下限（mm；默认 0.01＝不钳制、严格与界面分辨率一致、所见即所得）
    float gridMm = 0.5f;              // 固定构网体素格长（mm，仅 followUiResolution=false 时生效）
    bool directGl = true;             // true＝三角留显存 CUDA-GL 直连画；false＝搬回内存画
    int queueCapacity = 64;           // 异步抄送有界队列容量（满丢不阻塞扫描链）
    bool showBackdropPoints = false;  // 开启实时三角面时是否同时保留激光点云显示
    int minHitFrames = 1;             // 261213 跨帧最小独立命中帧数（1..16；默认 1＝零回归；设 2~3 拦截粗分辨率单帧错线噪声团）
    int carveSteps = 0;               // 261213 视线自由空间雕刻步数（0..16；0＝关；>0 时从已确认表面沿视线前向擦除浮在表面的旧噪点体素）

    nlohmann::json toJson() const {
        return nlohmann::json{
            {"enabled", enabled},
            {"engine", engine},
            {"followUiResolution", followUiResolution},
            {"previewGridScale", previewGridScale},
            {"minGridMm", minGridMm},
            {"gridMm", gridMm},
            {"directGl", directGl},
            {"queueCapacity", queueCapacity},
            {"showBackdropPoints", showBackdropPoints},
            {"minHitFrames", minHitFrames},
            {"carveSteps", carveSteps},
        };
    }

    static LiveMeshParams fromJson(const nlohmann::json& j) {
        LiveMeshParams p;
        if (!j.is_object()) return p;
        p.enabled = j.value("enabled", p.enabled);
        p.engine = j.value("engine", p.engine);
        if (p.engine != "gpu" && p.engine != "cpu") p.engine = "gpu";
        p.followUiResolution = j.value("followUiResolution", p.followUiResolution);
        p.previewGridScale = j.value("previewGridScale", p.previewGridScale);
        if (!(p.previewGridScale >= 0.5f && p.previewGridScale <= 8.0f)) p.previewGridScale = 3.0f;
        p.minGridMm = j.value("minGridMm", p.minGridMm);
        if (!(p.minGridMm >= 0.01f && p.minGridMm <= 20.0f)) p.minGridMm = 0.01f;
        p.gridMm = j.value("gridMm", p.gridMm);
        if (!(p.gridMm >= 0.01f && p.gridMm <= 20.0f)) p.gridMm = 0.5f;
        p.directGl = j.value("directGl", p.directGl);
        p.queueCapacity = j.value("queueCapacity", p.queueCapacity);
        if (p.queueCapacity < 2) p.queueCapacity = 2;
        if (p.queueCapacity > 1024) p.queueCapacity = 1024;
        p.showBackdropPoints = j.value("showBackdropPoints", p.showBackdropPoints);
        p.minHitFrames = j.value("minHitFrames", p.minHitFrames);
        if (p.minHitFrames < 1) p.minHitFrames = 1;
        if (p.minHitFrames > 16) p.minHitFrames = 16;
        p.carveSteps = j.value("carveSteps", p.carveSteps);
        if (p.carveSteps < 0) p.carveSteps = 0;
        if (p.carveSteps > 16) p.carveSteps = 16;
        return p;
    }
};

/// 一帧实时构网结果快照（直接产自 OpenCV 世界坐标系，与产线点云/标志点同系）
struct LiveMeshUpdate {
    bool direct = false;              // true＝显存直连（dVerts 有效；indexed=true 时 dTris 亦有效）
    bool indexed = false;             // 261213 true＝索引直连（dVerts=去重 float3[nv]，dTris=uint32[3*nt]，glDrawElements）
    const void* dVerts = nullptr;     // GPU 顶点指针（indexed=true 为去重 m_.dev.pos；否则为展开汤）
    const void* dTris = nullptr;      // GPU 索引指针（indexed=true 时为 uint32[3*nt]）
    int nv = 0;                       // 顶点数（indexed=true 为去重顶点数；非索引＝3*nt）
    int nt = 0;                       // 三角面数
    long long gen = 0;                // 单调递增代号（用于画图侧判定是否需要重新 D2D 拷贝）
    std::vector<float> verts;         // Host 模式顶点（3*nv float）
    std::vector<uint32_t> tris;       // Host 模式索引（3*nt uint32）
    bool bboxValid = false;           // 世界系包围盒是否有效
    double bbox[6] = {0, 0, 0, 0, 0, 0};  // [minx, miny, minz, maxx, maxy, maxz]
};

using LiveMeshUpdateCb = std::function<void(std::shared_ptr<const LiveMeshUpdate>)>;

/// 异步实时构网会话（07 流水线过闸点调 pushFrame 抄送，独立线程构网，回调推给渲染）
class LIVE_MESH_API LiveMeshSession {
public:
    LiveMeshSession(const LiveMeshParams& params, LiveMeshUpdateCb cb);
    ~LiveMeshSession();
    LiveMeshSession(const LiveMeshSession&) = delete;
    LiveMeshSession& operator=(const LiveMeshSession&) = delete;

    /// 启动独立构网线程（GPU 初始化失败自动退回 CPU）
    bool start();
    /// 停止构网线程并释放显存
    void stop();
    /// 通知构网线程退回 Host 拷贝模式（当 GL 直连登记/拷贝失败时由渲染侧调用）
    void requestHostFallback();
    /// 261213 注入与渲染侧 copyDeviceToVbo 共用的显存互斥锁，彻底杜绝直连顶点流轮换写与
    /// GL 拷贝并发撕裂（此前 128Hz 突发发布绕圈覆写同一 dSoup_ 槽，导致跨空间蜘蛛网长丝）
    void setDeviceMutex(std::shared_ptr<std::mutex> mtx);

    /// 非阻塞抄送一帧相机系点云（OpenCV 相机系交错 xyz）＋相机→世界位姿（R 3×3 行主，T 3）
    void pushFrame(int frameIdx, const float* xyzCam, int nPts,
                   const double R[9], const double T[3]);

    /// 261212 续采删除定案同步：从内部 TSDF 体素表擦除落在被删位置容差内的体素，
    /// 原地重建活三角面并立刻推一次干净更新给渲染侧（防继续扫描时被删旧面整团蹦回，
    /// 且被删区域清空后重扫能重新长出新面）。返回擦除的体素数。
    size_t eraseRegions(const float* worldXyz, size_t nPts, float tolMm);

    bool isRunning() const;
    bool isGpuActive() const;
    bool isDirectActive() const;
    long long framesFed() const;
    long long lastTriangles() const;
    size_t framesDropped() const;
    /// 若 GPU 初始化或中途出错退回 CPU，返回具体错误原因（空串＝无错）
    std::string lastGpuError() const;

private:
    struct Impl;
    Impl* impl_;
};

/// 显卡直连 CUDA↔OpenGL 互操作薄封装（由渲染线程在 GL 上下文激活期调用；零 CUDA 头依赖）
class LIVE_MESH_API LiveGlInterop {
public:
    LiveGlInterop();
    ~LiveGlInterop();
    LiveGlInterop(const LiveGlInterop&) = delete;
    LiveGlInterop& operator=(const LiveGlInterop&) = delete;

    /// 将显存顶点流 dSrc（copyBytes 字节）经显卡内部 D2D 拷贝写入已分配的 GL VBO（vboId）。
    /// vboId 或 vboBytes 变化时自动重新向 CUDA 登记。失败置 failed()=true 并返回 false。
    bool copyDeviceToVbo(unsigned int vboId, size_t vboBytes,
                         const void* dSrc, size_t copyBytes);
    /// 释放已登记的 CUDA-GL 资源（须在 GL 上下文销毁前调用）
    void release();
    bool failed() const;
    double lastCopyMs() const;
    const char* lastError() const;

private:
    struct Impl;
    Impl* impl_;
};

/// 同步构网测试助手（供单测做 GPU vs CPU 逐帧对拍，不启后台线程）
struct LiveMeshSyncResult {
    bool ok = false;
    int nv = 0;
    int nt = 0;
    std::vector<float> verts;
    std::vector<uint32_t> tris;
};

LIVE_MESH_API LiveMeshSyncResult runLiveMeshSyncCheck(
    bool useGpu, float gridMm,
    const std::vector<std::vector<float>>& framesCamXyz,
    const std::vector<std::array<double, 12>>& posesRt);

/// 261212 同步 GPU 构网助手（逐帧喂入、一次 finish 出索引网格，直接输出 OpenCV 世界系；~1ms/帧）。
/// 原供全局优化重放做终局构网；261227 融合构网退役至两条线后收工改走 TSDF＋MC，产品代码不再调用，
/// 只作单测夹具（含实时会话也在用的抗噪开关 minHitFrames／carveSteps 的用例）。
class LIVE_MESH_API LiveMeshGpuBuilder {
public:
    explicit LiveMeshGpuBuilder(float gridMm, int minHitFrames = 1, int carveSteps = 0);
    ~LiveMeshGpuBuilder();
    LiveMeshGpuBuilder(const LiveMeshGpuBuilder&) = delete;
    LiveMeshGpuBuilder& operator=(const LiveMeshGpuBuilder&) = delete;

    bool healthy() const;
    std::string lastError() const;
    bool feedFrame(const float* xyzCam, int nPts, const double R[9], const double T[3]);
    bool finish(std::vector<float>& outVerts, std::vector<uint32_t>& outTris);
    long long framesFed() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace jmw::livemesh
