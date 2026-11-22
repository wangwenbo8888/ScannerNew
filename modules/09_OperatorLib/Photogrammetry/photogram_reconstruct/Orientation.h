// Orientation.h —— 定向内核（内部验证复算产物重表达）：坐标系/基础数学、投影族
// （含去畸变迭代求逆）、Hinsken 五参数引擎、后方交会、相对定向（RANSAC＋链结
// 策略）、核线折线、距离不变量匹配、六步状态机（钩子可注入）。
//
// 数学路径与沙盒逐位一致，等效性由 G3/G4 精度门保证（设计文档 §二）。
// 移植口径（261122 沙盒→主仓）：
//   - 数值代码逐行保留原样：类名/函数名/常量名为内核数学符号，不改名（计划改名
//     relativeOrientationRobust 除外）；
//   - include 适配仅一处：沙盒 pg/Model.h 的畸变协议最小面（CUR/DEF/SIG＋
//     DistortionIO）就地并入本文件；沙盒 pg/Calibration.h 未被本内核消费，不随移植；
//   - 注释按 C1 清洗（去除来源/规格指引字样），不触碰任何数值与控制流。
#pragma once
#include <Eigen/Dense>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace pg {

// include 适配（沙盒 pg/Model.h 协议面，逐字并入）——参数集编号：0=当前, 1=默认, 2=σ
constexpr int CUR = 0, DEF = 1, SIG = 2;

// 畸变 io 协议（本内核的消费面：corrected_pixel + 主距槽 C[CUR]）
struct DistortionIO {
    virtual ~DistortionIO() = default;
    double C[3] = {0.0, 0.0, 0.0};
    double dmin = 1.0;
    double dmax = 10000.0;
    virtual std::pair<double, double> corrected_pixel(double x, double y, double dist) const = 0;
};

// 常量表
constexpr double EPS_GATE = 1e-50;
constexpr double HINSKEN_CONVERGE = 1e-9;
constexpr int HINSKEN_MAX_ITER = 100;
constexpr double RESECTION_GATE = 0.0017453292519943296;    // 0.1°
constexpr double RELO_GATE = 0.008726646259971648;          // 0.5°
constexpr double BASELINE_MODEL = 30.0;
constexpr double DEPTH_DENOM_GATE = 1e-9;
constexpr double BEHIND_GATE = 1.5707963267948966;          // π/2
constexpr double EPIPOLAR_MARGIN = 0.08726646259971678;     // 5°
constexpr int RESECTION_MIN_POINTS = 5;
constexpr int RELO_MIN_COMMON = 5;
constexpr int RANSAC_SUBSET_SIZE = 6;
constexpr int RANSAC_RANDOM_DRAWS = 1000;
constexpr double MIN_PIXEL_DIST_FRAC = 0.05;
constexpr double MAX_PIXEL_DIST_FRAC = 0.2;
constexpr double TRIANGLE_EXTEND_FRAC = 1.2;
constexpr int ID_SEED = 499;

// 异常族
class ProgError : public std::runtime_error {
public:
    explicit ProgError(const std::string& what) : std::runtime_error(what) {}
};
class ComputationException : public std::runtime_error {
public:
    ComputationException(const std::string& what, int type_code_)
        : std::runtime_error(what), type_code(type_code_) {}
    int type_code;
};
class Interrupted : public std::runtime_error {
public:
    Interrupted() : std::runtime_error("Interrupted") {}
};

// ===========================================================================
// 基础数学
// ===========================================================================

Eigen::Matrix3d skew(const Eigen::Vector3d& w);
Eigen::Matrix3d rodrigues(const Eigen::Vector3d& w);
Eigen::Vector3d rotvecFromMatrix(const Eigen::Matrix3d& R);
Eigen::Vector4d quatMul(const Eigen::Vector4d& p, const Eigen::Vector4d& q);
Eigen::Vector4d quatConj(const Eigen::Vector4d& q);
Eigen::Vector3d normalizeVec(const Eigen::Vector3d& v);
double angleBetween(const Eigen::Vector3d& u, const Eigen::Vector3d& v);

class ObjectIdAllocator {
public:
    explicit ObjectIdAllocator(int seed_id = ID_SEED) : max_id_(seed_id) {}
    int newId() { return ++max_id_; }
    int maxId() const { return max_id_; }

private:
    int max_id_;
};

struct Line3d {
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    Eigen::Vector3d direction = Eigen::Vector3d::Zero();
};

struct OriImagePoint {
    int point_id = -1;
    double ur = 0.0, vr = 0.0;
    bool flag_deleted = false;
    int err_count = 0;
};

struct PoseRT {  // (X0, R_c)
    Eigen::Vector3d X0 = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
};

struct OriObjectPoint {
    int point_id = 0;
    Eigen::Vector3d P = Eigen::Vector3d::Zero();
    bool user_defined = false;
};

struct Group;

struct OriCamera;

struct OriImage {
    std::shared_ptr<OriCamera> camera;
    std::vector<OriImagePoint> points;
    std::optional<PoseRT> pose;  // nullopt = 未定向

    bool oriented() const { return pose.has_value(); }
};

struct Group {
    std::string name;
    std::vector<std::shared_ptr<OriImage>> images;
    std::map<int, OriObjectPoint> object_points;  // id → ObjectPoint
};

struct CoordinateTransformation {
    double W = 0, H = 0, binx = 1, biny = 1, offx = 0, offy = 0, rw = 0, rh = 0;
    CoordinateTransformation(double W_, double H_, double binx_ = 1.0, double biny_ = 1.0,
                             double offx_ = 0.0, double offy_ = 0.0);
    std::pair<double, double> fullToReduced(double u, double v) const;
    std::pair<double, double> reducedToFull(double ur, double vr) const;
};

// 相机：主距 c 注入 io.C[CUR]
struct OriCamera {
    int W = 0, H = 0;
    std::shared_ptr<DistortionIO> io;
    CoordinateTransformation ct;
    OriCamera(int W_, int H_, std::shared_ptr<DistortionIO> io_, double c,
              CoordinateTransformation ct_ = CoordinateTransformation(0, 0));
    double c() const { return io->C[CUR]; }
    std::pair<double, double> getStdAccuracy() const { return {0.05, 0.05}; }
};

// 相似变换最小二乘（无反射）
struct UmeyamaResult {
    double s = 1.0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};
UmeyamaResult umeyama(const Eigen::MatrixXd& P_src, const Eigen::MatrixXd& P_dst,
                      bool allow_reflection = false);

// ===========================================================================
// 投影族
// ===========================================================================

std::pair<double, double> undistort(const DistortionIO& io, double x, double y,
                                    std::optional<double> dist = std::nullopt);
std::pair<double, double> uncorrectedPixelND(const OriCamera& cam, double ur, double vr);
Line3d computePixelRayND(const OriCamera& cam, const Eigen::Vector3d& X0, const Eigen::Matrix3d& R_c,
                         double ur, double vr);
// variant: 0=checked / 1=unchecked / 2=linear；返回 ((ur,vr), ok)
std::pair<std::pair<double, double>, bool> computeImagePoint(const OriCamera& cam,
                                                             const Eigen::Vector3d& X0,
                                                             const Eigen::Matrix3d& R_c,
                                                             const Eigen::Vector3d& P,
                                                             int variant = 0);
inline auto computeImagePointChecked(const OriCamera& c, const Eigen::Vector3d& X0,
                                     const Eigen::Matrix3d& R, const Eigen::Vector3d& P) {
    return computeImagePoint(c, X0, R, P, 0);
}
inline auto computeImagePointUnchecked(const OriCamera& c, const Eigen::Vector3d& X0,
                                       const Eigen::Matrix3d& R, const Eigen::Vector3d& P) {
    return computeImagePoint(c, X0, R, P, 1);
}
inline auto computeImagePointLinear(const OriCamera& c, const Eigen::Vector3d& X0,
                                    const Eigen::Matrix3d& R, const Eigen::Vector3d& P) {
    return computeImagePoint(c, X0, R, P, 2);
}

// ===========================================================================
// Hinsken 五参数引擎
// ===========================================================================

Eigen::Matrix3d createRotationMatrix(const Eigen::Vector4d& q);  // 转置约定（逐字）

struct HinskenResult {
    bool ok = false;
    Eigen::Matrix3d T_A = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d T_B = Eigen::Matrix3d::Identity();
    int iters = 0;
    double delta2 = std::numeric_limits<double>::infinity();
    Eigen::Vector4d qA = Eigen::Vector4d(0, 0, 0, 1);
    Eigen::Vector4d qB = Eigen::Vector4d(0, 0, 0, 1);
};

HinskenResult adjustmentHinsken(const Eigen::MatrixXd& raysA, const Eigen::MatrixXd& raysB,
                                std::optional<std::pair<Eigen::Vector4d, Eigen::Vector4d>> init = {},
                                const std::string& update = "right_neg");
std::pair<bool, double> checkHinsken(const Eigen::MatrixXd& raysA, const Eigen::MatrixXd& raysB,
                                     const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                     double threshold_rad);

// ===========================================================================
// 后方交会族
// ===========================================================================

double truncatedMean(const Eigen::Ref<const Eigen::VectorXd>& vals);
struct TriangulateResult {
    Eigen::VectorXd lam, mu;
    Eigen::MatrixXd M;
    std::vector<char> usable;
};
TriangulateResult triangulateModelPoints(const Eigen::Matrix3d& T_A, const Eigen::Matrix3d& T_B,
                                         const Eigen::MatrixXd& raysA_unit,
                                         const Eigen::MatrixXd& raysB_unit);

struct SingleOrientationResult {
    bool ok = false;
    std::string reason;
    Eigen::Matrix3d R_c = Eigen::Matrix3d::Identity();
    Eigen::Vector3d X0 = Eigen::Vector3d::Zero();
    double mad_lambda = 0.0;
    double lambda_bar = 0.0;
    double scale = 0.0;
    double mad_metric = 0.0;
    double max_ang = 0.0;
    bool used_dual = false;
    Eigen::VectorXd lam, mu;
    std::vector<char> usable;
    Eigen::MatrixXd M;
    std::vector<int> behind;
    Eigen::Matrix3d T_A = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d T_B = Eigen::Matrix3d::Identity();
};
SingleOrientationResult singleOrientation(const OriCamera& cam, const Eigen::MatrixXd& rays,
                                          const Eigen::MatrixXd& P, const Eigen::Vector3d& X0_guess,
                                          double gate = RESECTION_GATE);

double collinearityRms(const Eigen::Matrix3d& R_c, const Eigen::Vector3d& X0,
                       const Eigen::MatrixXd& rays, const Eigen::MatrixXd& P);
std::vector<Eigen::Vector3d> fanCandidates(const Eigen::Vector3d& v, const Eigen::Vector3d& half);

struct CameraOrientationResult {
    bool ok = false;
    double rms = -1.0;
    int iter_count = 0;
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_c = Eigen::Matrix3d::Identity();
    // 内部字段
    Eigen::Vector3d pos_c = Eigen::Vector3d::Zero();
    double mad = 0.0;
};
CameraOrientationResult cameraOrientation(
    const OriCamera& cam,
    const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector3d>>& pairs);

struct ResectionRobustResult {
    bool ok = false;
    double rms = -1.0;
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_c = Eigen::Matrix3d::Identity();
    std::vector<int> erroneous_ids;
    int iter_count = 0;
};
ResectionRobustResult resectionRobust(
    const OriCamera& cam, const std::vector<std::tuple<int, double, double>>& pts2D,
    const std::vector<std::pair<int, Eigen::Vector3d>>& pts3D, double max_rms,
    const std::function<void(const std::vector<int>&)>& on_subset = nullptr);

std::vector<std::vector<int>> enumerateSubsets(int n);   // 子集策略
std::vector<std::vector<int>> resectionSubsets(int n);   // 稳健子集机
bool checkDistances(const OriCamera& cam, const std::vector<std::pair<double, double>>& pixels);

// ===========================================================================
// 相对定向族
// ===========================================================================

inline double decodeMaxAng(double ret) { return -(ret + 3.0); }

struct RelOriCoreResult {
    double ret = -1.0;  // ≥0 RMS / −1 / −2 / ≤−3
    bool has_pose = false;
    Eigen::Vector3d pos1 = Eigen::Vector3d::Zero(), pos2 = Eigen::Vector3d::Zero();
    Eigen::Matrix3d Rc1 = Eigen::Matrix3d::Identity(), Rc2 = Eigen::Matrix3d::Identity();
    Eigen::MatrixXd M;
    Eigen::VectorXd lam, mu;
    std::vector<char> usable;
    double max_ang = 0.0, axis_angle = 0.0;
    Eigen::Matrix3d T1 = Eigen::Matrix3d::Identity(), T2 = Eigen::Matrix3d::Identity();
};
RelOriCoreResult relativeOrientationPointsCore(
    const OriCamera& cam1, const OriCamera& cam2,
    const std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>>& pairs,
    double gate = RELO_GATE);

// 返回 (rms_mean, erroneous_ids)
std::pair<double, std::vector<int>> orientOtherPoints(
    const OriCamera& cam1, const OriCamera& cam2, const PoseRT& pose1, const PoseRT& pose2,
    const std::vector<std::tuple<int, Eigen::Vector2d, Eigen::Vector2d>>& other_pairs,
    double max_rms);

struct RelOriRobustResult {
    double ret = -1.0;
    RelOriCoreResult core;
    std::vector<int> erroneous_ids;
    std::set<int> solved_ids;
    std::map<int, Eigen::Vector3d> model_points;
    bool has_pose = false;
    PoseRT pose1, pose2;
};
RelOriRobustResult relativeOrientationRobust(
    const OriCamera& cam1, const OriCamera& cam2,
    const std::vector<std::tuple<int, double, double>>& pts1,
    const std::vector<std::tuple<int, double, double>>& pts2, double max_rms,
    const std::function<void(const std::vector<int>&)>& on_subset = nullptr,
    const std::function<void(const RelOriCoreResult&)>& on_core_ret = nullptr);

// 编排层：返回 (ok, group, info)
std::tuple<bool, std::shared_ptr<Group>, RelOriRobustResult> relativeOrientationImages(
    const std::shared_ptr<OriImage>& img1, const std::shared_ptr<OriImage>& img2,
    double max_rms, const std::function<double(Group&, int)>& bba = nullptr,
    const std::function<void(const std::string&)>& log = nullptr);

bool checkThirdCamera(const Group& group, const Eigen::Vector3d& pos_new);
bool joinGroups(Group& g1, Group& g2, const std::function<double(Group&, int)>& bba = nullptr);

std::pair<bool, ResectionRobustResult> cameraOrientationGroup(
    struct Calibration& calib, const std::shared_ptr<OriImage>& img, Group& group,
    double max_residual, const std::function<double(Group&, int)>& bba = nullptr,
    const std::function<void(const std::string&)>& log = nullptr);

// 链结策略循环
class Calibration {
public:
    std::vector<std::shared_ptr<OriImage>> images;
    std::vector<std::shared_ptr<Group>> groups;
    std::function<double(Group&, int)> bba;
    std::function<void(const std::string&)> log_fn;
    std::set<std::tuple<std::string, int, int>> merged_pairs;
    int consecutive_failures = 0;
    std::set<int> sparse_image_flags;
    std::set<int> blocked_group_flags;
    std::vector<int> strategy_trace;
    std::shared_ptr<ObjectIdAllocator> allocator;

    explicit Calibration(std::vector<std::shared_ptr<OriImage>> images_,
                         std::function<double(Group&, int)> bba_ = nullptr,
                         std::function<void(const std::string&)> log_ = nullptr)
        : images(std::move(images_)), bba(std::move(bba_)), log_fn(std::move(log_)) {
        allocator = std::make_shared<ObjectIdAllocator>();
    }

    bool orientation(double max_residual = 0.5, std::optional<double> max_rel_rms = std::nullopt);

private:
    struct StrategyResult {
        int kind = 0;
        std::shared_ptr<Group> ga, gb;
        std::shared_ptr<OriImage> ia, ib;
        std::tuple<std::string, int, int> key{"", 0, 0};
    };
    StrategyResult getStrategy(const std::set<std::tuple<std::string, int, int>>& exclude);
    void absorbImagePoints(OriImage& img, Group& group);
    int imageIndex(const OriImage* im) const;
};

// ===========================================================================
// 核线折线
// ===========================================================================

std::vector<std::pair<double, double>> computeEpipolarLinePoints(
    const OriCamera& cam1, const Eigen::Vector3d& X01, const Eigen::Matrix3d& R1,
    const OriCamera& cam2, const Eigen::Vector3d& X02, const Eigen::Matrix3d& R2,
    std::pair<double, double> pixel1, double search_dist, double max_diff);

// ===========================================================================
// 未编码点匹配（距离不变量子集）
// ===========================================================================

struct SubsetChecker {
    virtual ~SubsetChecker() = default;
    virtual bool accept(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                        const std::map<int, int>& corr) = 0;
};
// 返回 {corr {iA→iB}, residual} 或 nullopt
std::optional<std::pair<std::map<int, int>, double>> subset(
    const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, int min_count, double th,
    SubsetChecker* checker = nullptr, const std::function<bool()>& abort = nullptr);

struct MatchPointLike {  // SimpleNamespace(P, point_id) 等价
    Eigen::Vector3d P = Eigen::Vector3d::Zero();
    int point_id = -1;
};
struct SubsetMatchResult {
    std::vector<std::tuple<int, int, int>> pairs;  // (ia, ib, pid)
    double residual = 0.0;
};
std::optional<SubsetMatchResult> subsetMatch(
    std::vector<MatchPointLike>& ptsA, std::vector<MatchPointLike>& ptsB, int min_count, double th,
    SubsetChecker* checker = nullptr, const std::function<bool()>& abort = nullptr,
    ObjectIdAllocator* allocator = nullptr);

bool checkPointGeometry(const Eigen::Vector3d& P, const std::vector<Line3d>& lines, double th);

// ===========================================================================
// 六步状态机（未实现步 = 可注入桩）
// ===========================================================================

class TritopComputation {
public:
    static constexpr int PROGRESS_STEPS[6] = {40, 3, 15, 15, 15, 15};

    struct Hooks {
        std::function<double(TritopComputation&, int)> bba = [](TritopComputation&, int) {
            return 0.0;
        };
        std::function<bool(TritopComputation&, double)> pre_orientation;  // 空 = 走 calibration
        std::function<bool(TritopComputation&)> post_orientation = [](TritopComputation&) {
            return true;
        };
        std::function<bool(TritopComputation&)> join_points = [](TritopComputation&) {
            return false;
        };
        std::function<int(TritopComputation&)> point_identification = [](TritopComputation&) {
            return 0;
        };
        std::function<int(TritopComputation&)> feature_point_identification = [](TritopComputation&) {
            return 0;
        };
        std::function<bool(TritopComputation&, bool)> remove_points_on_barcode =
            [](TritopComputation&, bool) { return false; };
        std::function<int(TritopComputation&)> resect_points = [](TritopComputation&) {
            return 0;
        };
        std::function<void(TritopComputation&)> scale_bar_identification = [](TritopComputation&) {};
        std::function<int(TritopComputation&)> count_unblocked_scalebars =
            [](TritopComputation& c) { return c.unblocked_scalebars; };
        std::function<std::vector<int>(TritopComputation&)> identify_adapter_points =
            [](TritopComputation&) { return std::vector<int>{}; };
        std::function<bool(TritopComputation&, const std::vector<int>&)> remove_points_by_size =
            [](TritopComputation&, const std::vector<int>&) { return false; };
        std::function<bool(TritopComputation&)> remove_image_observations =
            [](TritopComputation&) { return false; };
        std::function<bool(TritopComputation&)> remove_points_by_distance =
            [](TritopComputation&) { return false; };
        std::function<bool(TritopComputation&)> remove_by_observation_angle =
            [](TritopComputation&) { return false; };
        std::function<void(TritopComputation&)> mark_outlier = [](TritopComputation&) {};
        std::function<void(TritopComputation&)> calc_scale_bar_discrepancies =
            [](TritopComputation&) {};
        std::function<bool(TritopComputation&, bool)> transform_by_points =
            [](TritopComputation&, bool) { return true; };
        std::function<bool(TritopComputation&)> transform_by_cross = [](TritopComputation&) {
            return true;
        };
        std::function<bool(TritopComputation&)> transform_next_to_cad = [](TritopComputation&) {
            return true;
        };
        std::function<void(TritopComputation&)> compute_normals = [](TritopComputation&) {};
        std::function<int(TritopComputation&)> get_number_of_coded_points = [](TritopComputation&) {
            return 0;
        };
        std::function<int(TritopComputation&)> get_number_of_object_points =
            [](TritopComputation&) { return 0;
        };
        std::function<void(TritopComputation&)> reset_spline_orientations = [](TritopComputation&) {
        };
        std::function<bool(TritopComputation&)> prepare_pre_orientation = [](TritopComputation&) {
            return true;
        };
        std::function<void(TritopComputation&)> block_duplicate_coded_points_from_vmr =
            [](TritopComputation&) {};
    };

    std::vector<std::shared_ptr<OriImage>> images;
    std::shared_ptr<Calibration> calibration;
    int mode_robogrammetry = 0;
    int step = 0;
    int loop_flag = 0;
    int n_coded_ref = 0;
    int n_object_ref = 0;
    int unblocked_scalebars = 1;
    double progress_acc = 0.0;
    std::vector<int> executed_steps;
    std::vector<std::pair<std::string, int>> call_trace;
    bool reidentify_flag = false;
    bool aborted = false;
    int err = 0;
    std::vector<double> max_rel_rms_gate_seen;
    Hooks hooks;

    TritopComputation(std::vector<std::shared_ptr<OriImage>> images_,
                      std::shared_ptr<Calibration> calibration_ = nullptr,
                      int mode_robogrammetry_ = 0, Hooks overrides = {});

    void increaseStep();
    void initActualStep(int state);
    double getProgressForActualStep() const;
    int computeAll();
    int computeActualStep(double w);

private:
    std::set<int> executed_once_;
    double bbaStep(int s);
    int step0();
    int step1();
    int step2();
    int step3();
    int step4();
    int step5();
    bool preOrientation(bool two_tier);
};

}  // namespace pg
