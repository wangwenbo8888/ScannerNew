// IntersectionScale.h —— 交会/尺度内核（内部验证复算产物重表达）：前方交会/批量
// 粗差剔除/观测锥/尺度条/整机参考点。
//
// 数学路径与沙盒逐位一致，等效性由 G3/G4 精度门保证（设计文档 §二）。
// 移植口径（261122 沙盒→主仓）：符号/常量原样（计划无改名项）；include 适配两处：
// 沙盒 pg/Config.h 的 JSON 别名（nlohmann::ordered_json）就地并入本文件、
// pg/Num.h → 本目录 Num.h；注释按 C1 清洗，不触碰任何数值与控制流。
#pragma once
#include <Eigen/Dense>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "Num.h"

namespace pg {

using Json = nlohmann::ordered_json;  // include 适配：沙盒配置头同款别名

// 常量表
constexpr int RESULT_FAIL = 0;
constexpr int RESULT_DEGRADED = 1;
constexpr int RESULT_OK = 2;
constexpr double GN_CONV = 1e-4;
constexpr double GN_DIV = 1e4;
constexpr int IS_MAX_ITER = 20;
constexpr int IS_MIN_OBS = 2;
constexpr double EPS_NORM = 1e-50;
constexpr double ANGLE_GATE = 0.0017453292519943296;  // 0.1°
constexpr double PI_2 = 1.5707963267948966;
constexpr double TEMP_DENOM = 1e6;
constexpr double END_DIST_MIN = 1e-9;
constexpr double IS_OUTLIER_FACTOR = 3.0;
constexpr int NEIGH_RADIUS = 1;
constexpr int SIGMA_POOL_MIN = 50;
constexpr int RING_MAX = 8;
constexpr int DIC_MAX_CAMERAS = 2;
constexpr double COARSE_GATE = 10.0;
constexpr double RANSAC_TOL_FACTOR = 2.0;
constexpr int RANSAC_K_MAX = 5;
constexpr int RANSAC_THIN = 15;
constexpr double SCALE_MAD_FLOOR = 1e-6;
constexpr double SQRT2_2 = 0.7071067811865476;

class ProgErrorIS : public std::runtime_error {  // iscale 侧 ProgError（与 orientation 同名件并存）
public:
    explicit ProgErrorIS(const std::string& what) : std::runtime_error(what) {}
};
class ScaleBarComputationError : public std::runtime_error {
public:
    ScaleBarComputationError(const std::string& what, int error_type_ = 1)
        : std::runtime_error(what), error_type(error_type_) {}
    int error_type;
};

// ---- 向量工具（3 元组 = Eigen::Vector3d） ----
inline double dot3(const Eigen::Vector3d& a, const Eigen::Vector3d& b) { return a.dot(b); }
inline Eigen::Vector3d cross3(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return a.cross(b);
}
inline double norm3(const Eigen::Vector3d& a) { return a.norm(); }
inline Eigen::Vector3d normalize3(const Eigen::Vector3d& a) {
    double n = a.norm();
    if (n <= EPS_NORM) return Eigen::Vector3d::Zero();
    return a / n;
}
inline double clampD(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

using Rot3 = Eigen::Matrix3d;  // 3 参数旋转向量或 3×3 矩阵（pose_cols 兼容两形态）

Eigen::Matrix3d rotvecToMatrix(const Eigen::Vector3d& w);
Eigen::Vector3d matrixToRotvec(const Eigen::Matrix3d& R);
// rot3（3×3 矩阵优先；3 向量 → Rodrigues）→ 存储行（列向量组）
Eigen::Matrix3d poseColsMatrix(const Eigen::Matrix3d& rot3);
Rot3 rot3FromVec(const Eigen::Vector3d& w);

// ---- 4×4 变换 ----
using Mat4 = Eigen::Matrix4d;
Mat4 mat4Identity();
Mat4 mat4Mul(const Mat4& A, const Mat4& B);
Eigen::Vector3d mat4Apply(const Mat4& M, const Eigen::Vector3d& p);
Mat4 mat4FromRt(const Eigen::Matrix3d& R, const Eigen::Vector3d& t, double s = 1.0);

// 数值稳定向量夹角
double vecAngle(const Eigen::Vector3d& u, const Eigen::Vector3d& v);

// k×k 稠密 Cholesky（复用 Num.denseCholeskySolve）
inline std::optional<Eigen::VectorXd> choleskySolve(const Eigen::MatrixXd& A,
                                                    const Eigen::VectorXd& b) {
    return denseCholeskySolve(A, b);
}

// ---- 数据结构 ----
struct IsCamera;  // 前向

struct IntersectionObservation {
    double u = 0.0;                 // 观测（reduced 帧）
    double v = 0.0;
    double sigma_obs_x = 1.0;       // 定权分母
    double sigma_obs_y = 1.0;
    Eigen::Vector3d O = Eigen::Vector3d::Zero();   // 摄站
    Eigen::Matrix3d rot3 = Eigen::Matrix3d::Identity();  // 3×3 直传矩阵
    std::shared_ptr<IsCamera> camera;               // 站点绑定
    bool gap_grid_flag = false;
};

struct ResidualId {  // 按对象身份哈希（残差字典键）
    int point_id = 0;
    int station_pos = 0;
    int camera_id = 0;
};
using ResidualKey = const ResidualId*;  // 身份键（指针）

struct Cone {
    Eigen::Vector3d axis = Eigen::Vector3d::Zero();
    double half_angle = 0.0;
};

// 最小 Camera 接口
struct IsCamera {
    int W = 0, H = 0, W_r = 0, H_r = 0;
    double u0 = 0.0, v0 = 0.0;
    double f = 0.0;
    std::function<std::pair<double, double>(double, double, double)> distort_fn;
    std::pair<double, double> std_accuracy = {1.0, 1.0};
    std::optional<std::pair<Eigen::Vector3d, Eigen::Matrix3d>> pose;  // (O, rot3) 站点绑定

    IsCamera(int W_, int H_, double f_, int W_r_ = 0, int H_r_ = 0, double u0_ = 0.0,
             double v0_ = 0.0,
             std::function<std::pair<double, double>(double, double, double)> distort_fn_ = nullptr,
             std::pair<double, double> std_accuracy_ = {1.0, 1.0});
    double getF() const { return f; }
    std::pair<double, double> distort(double x, double y, double dist) const;
    std::pair<double, double> getStdAccuracy() const { return std_accuracy; }
    std::pair<double, double> rf2ff(double u, double v) const;
    std::pair<double, double> ff2rf(double u, double v) const;
    std::shared_ptr<IsCamera> bind(const Eigen::Vector3d& O, const Eigen::Matrix3d& rot3) const;
    const std::pair<Eigen::Vector3d, Eigen::Matrix3d>& requirePose() const;
    // 正投影（checked 变体；失败/出界 → nullopt）
    std::optional<std::pair<double, double>> computeImagePoint(const Eigen::Vector3d& P) const;
    // D⁻¹ 不动点迭代
    std::pair<double, double> undistort(double x, double y, double dist, int max_iter = 10,
                                        double tol = 1e-12) const;
    // 无畸变视线（dist 缺省 = 0）
    std::pair<Eigen::Vector3d, Eigen::Vector3d> computePixelRayND(
        std::pair<double, double> pixel, std::optional<double> dist = std::nullopt) const;
};

struct NullGapGrid {
    bool available() const { return false; }
    std::optional<Eigen::Vector3d> correctPoint(const Eigen::Vector3d& P) const {
        (void)P;
        return std::nullopt;
    }
};

// computeLinear：加权 DLT 闭式初值
std::optional<Eigen::Vector3d> computeLinear(const std::vector<IntersectionObservation>& inter);
std::optional<std::pair<Eigen::Vector3d, double>> computeLinearMeanResidual(
    const std::vector<IntersectionObservation>& inter);

// compute：GN 精化 + 5 道门
struct ComputeStats {
    int iterations = 0;
    std::vector<double> mean_history;
    std::string fail_gate;  // 空 = 成功
    int result = 0;
    double rms = 0.0;
    double theta_max = 0.0;
};
struct ComputeResult {
    int result = RESULT_FAIL;
    double rms = 0.0;
    Eigen::Vector3d P = Eigen::Vector3d::Zero();
};
ComputeResult isCompute(const std::vector<IntersectionObservation>& inter,
                        const Eigen::Vector3d& P_in, int fixed_flags = 0,
                        std::map<int, std::pair<double, double>>* residual_out = nullptr,
                        const std::vector<int>* residual_keys = nullptr,
                        std::optional<int> max_iter = std::nullopt, const NullGapGrid* gapgrid = nullptr,
                        ComputeStats* stats_out = nullptr);

// computeForDIC
ComputeResult computeForDic(const std::vector<IntersectionObservation>& inter,
                            int fixed_flags = 0, const NullGapGrid* gapgrid = nullptr,
                            std::optional<int> max_iter = std::nullopt);

// 几何检验
Eigen::Vector3d rayDirObs(const IntersectionObservation& obs);
bool checkAngles(const std::vector<IntersectionObservation>& inter, double th_min);
bool checkAnglesPlane(const std::vector<IntersectionObservation>& inter, double th_min);

// computeWithOutlierRemoval（四阶段批剔除）
// points: 每点 (ResidualId, IntersectionObservation) 列表；panel_xy: {pid → (gx,gy)}
std::map<int, double> computeWithOutlierRemoval(
    const std::vector<std::vector<std::pair<ResidualId, IntersectionObservation>>>& points,
    const std::map<int, std::pair<int, int>>& panel_xy,
    std::set<const ResidualId*>& out_removed, const NullGapGrid* gapgrid = nullptr,
    std::optional<int> max_iter = std::nullopt, double scale_floor = SCALE_MAD_FLOOR);

// 观测锥
Cone observationCone(const Eigen::Vector3d& P, const std::vector<Eigen::Vector3d>& stations);

// ---- 尺度条 ----
class UpperTri {
public:
    explicit UpperTri(int n) : n_(n), e_(n * (n + 1) / 2, 0.0), d_(n * (n + 1) / 2, 0.0) {}
    int n() const { return n_; }
    double getError(int i, int j) const { return e_[idx(i, j)]; }
    void setError(int i, int j, double v) { e_[idx(i, j)] = v; }
    double getDiscrepancy(int i, int j) const { return d_[idx(i, j)]; }
    void setDiscrepancy(int i, int j, double v) { d_[idx(i, j)] = v; }
    void setDiscrepanciesFromDeviations();
    const std::vector<double>& errors() const { return e_; }

private:
    int n_;
    std::vector<double> e_, d_;
    static int pairIdx(int i, int j) {
        if (i > j) std::swap(i, j);
        return j * (j - 1) / 2 + i;
    }
    int idx(int i, int j) const { return pairIdx(i, j); }
};

struct ScaleBar {
    std::string name;
    int coded1 = 0, coded2 = 0;      // 两端编码点 id（0 = 无编码锚点）
    double t_ref = 20.0;
    double alpha = 11.5;             // µm/(m·K)
    bool symmetric = true;
    double l_inner = 0.0, l_outer = 0.0;
    double nominal_spacing = 0.0;
    std::vector<int> slot_ids;                 // 点位槽 id（−1 无效）
    std::vector<std::optional<Eigen::Vector3d>> slot_points;  // 逐槽物点
    std::shared_ptr<UpperTri> pair_error;
    std::shared_ptr<UpperTri> pair_discrepancy;
    std::shared_ptr<UpperTri> pair_value;      // 名义逐对值
    bool blocked = false;
    // 消费侧
    std::optional<double> L_nom;     // nullopt → l_outer − l_inner
    std::optional<Eigen::Vector3d> p1, p2;
    double L_meas = 0.0;
    double L_nom_T = 0.0;
    double error = 0.0;
    double discrepancy = 0.0;

    double nominalLength() const { return L_nom ? *L_nom : l_outer - l_inner; }
    double measuredLength() const;
    std::optional<std::pair<int, int>> getOutermostValidPoints() const;
    void setDiscrepanciesFromDeviations();
};

double correctTemperature(double L, double t_ref, double T, double alpha);
std::vector<double> scaleBarSlotPositions(const ScaleBar& bar);

// 识别（coded_points: {id: (P, σ)}；uncoded: (pid, P, σ)）
std::tuple<bool, std::string, std::vector<int>> identifyScaleBar(
    ScaleBar& bar,
    const std::map<int, std::pair<Eigen::Vector3d, Eigen::Vector3d>>& coded_points,
    const std::vector<std::tuple<int, Eigen::Vector3d, Eigen::Vector3d>>& uncoded_points,
    std::optional<double> max_sigma = std::nullopt);

std::optional<double> calcScaleBarDiscrepancies(std::vector<ScaleBar>& bars, double T_meas);
int blockInvalidScaleBars(std::vector<ScaleBar>& bars, double threshold);
double runScaleBarGating(std::vector<ScaleBar>& bars, double T_meas, double threshold,
                         int max_rounds = 100);
inline int countUnblockedScalebars(const std::vector<ScaleBar>& bars) {
    int n = 0;
    for (auto& b : bars)
        if (!b.blocked) n++;
    return n;
}

// ---- 整机参考点 ----
struct RefPointIdentificationPoints {
    bool need_identification = true;
    std::vector<std::string> groups;
    std::vector<std::vector<Eigen::Vector3d>> group_points;
    double group_join_threshold = 1.0;
    std::vector<Eigen::Vector3d> nominal;
    std::vector<std::optional<int>> result_refs;  // 未配对位 = nullopt
    double threshold = 1.0;
    int min_points = 0;
    std::optional<Mat4> transform;
    double residual = 0.0;
    bool transformed = false;
};

int defaultMinPoints(int n);
// 加权 Umeyama（x→y）；返回 (rms, T)；<3 → (−1, nullopt)
std::pair<double, std::optional<Mat4>> computeTransformationNoId(
    const std::vector<Eigen::Vector3d>& xs, const std::vector<Eigen::Vector3d>& ys,
    const std::vector<double>* ws = nullptr, bool rigid = false);

std::vector<std::pair<int, int>> nnMatch(const std::vector<Eigen::Vector3d>& xs,
                                         const std::vector<Eigen::Vector3d>& ys, const Mat4& T,
                                         double radius);
std::optional<std::vector<std::pair<int, int>>> subsetNoId(const std::vector<Eigen::Vector3d>& A,
                                                           const std::vector<Eigen::Vector3d>& B,
                                                           int k, double tol, int max_candidates = 128);
std::vector<Eigen::Vector3d> extractReferencePointsFromGroups(
    const std::vector<std::vector<Eigen::Vector3d>>& group_point_lists, double join_threshold);

struct IdentifyInfo {
    std::string path;
    std::vector<Json> attempts;
    std::optional<int> min_points;
    std::optional<int> n_pairs;
    std::optional<int> k_used;
    std::optional<double> factor;
};
std::pair<bool, IdentifyInfo> identifyAndTransform(
    RefPointIdentificationPoints& rp, int stage,
    const std::function<std::optional<Eigen::Vector3d>(int ref, int stage)>& get_trait = nullptr,
    const std::function<std::pair<std::vector<Eigen::Vector3d>, std::vector<int>>(int stage)>&
        measured_provider = nullptr,
    const std::function<std::optional<std::vector<std::pair<int, int>>>(
        const std::vector<Eigen::Vector3d>&, const std::vector<Eigen::Vector3d>&, int, double)>&
        subset_fn = nullptr);
void transformIdentPoints(RefPointIdentificationPoints& rp, const Mat4& T);

}  // namespace pg
