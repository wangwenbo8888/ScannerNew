// ellipse_detector.h —— 标志点椭圆+环形编码检测（内部验证复算产物重表达）
//
// 数学路径与沙盒逐位一致，等效性由 G1 逐字节门保证（设计文档 §二）。
// 移植口径（261122 沙盒→主仓）：
//   - 数值代码逐行保留原样：类名/函数名/常量名为内核数学符号，不改名；
//   - include 适配仅两处：沙盒 pg/Config.h 的 JSON 别名（nlohmann::ordered_json）
//     就地并入本文件；沙盒 pg/Num.h 的 median 以同源实现并入 .cpp；
//   - 注释按 C1 清洗（去除来源/规格指引字样），不触碰任何数值与控制流。
//
// 流水线：灰度归一 → 局部二值化(17×17+42 → 腐蚀1) → 光栅扫描+8 连通种子(6×6 质心)
// → 亮心径向拟合(32 射线 → 13 点剖面 → 三阶矩亚像素) → Fitzgibbon 直接最小二乘
// → 二轮射线加密重拟合 → 质量门 → 条码解码(四环采样+段多数投票+相位搜索+循环码码表)
// → 3px 去重 + 撞码作废；阶段B 暗边补捞+bin2 重扫。
#pragma once
#include <Eigen/Dense>
#include <optional>
#include <vector>

#include <nlohmann/json.hpp>

namespace pg {

using Json = nlohmann::ordered_json;  // include 适配：沙盒配置头同款别名

// —— 检测常量区（数值与沙盒逐项一致） ——
constexpr int BIN_KERNEL_A = 17;
constexpr int BIN_KERNEL_B = 15;
constexpr double BIN_SENSITIVITY = 0.5;
constexpr int BIN_PARAM6 = 7;
constexpr int ERODE_ITERATIONS = 1;
constexpr int SEED_CENTROID_WIN = 6;
constexpr int SEED_WINDOW_PARAM = 5;
constexpr double R_EST_AREA_K = 3.0;
constexpr double R_EST_AREA_ADD = 10.0;
constexpr int SEED_GATE_LARGE = 6;
constexpr double SEED_GATE_MINRADIUS = 2.5;
constexpr int RAY_COUNT_ROUND1 = 32;
constexpr int RAY_MAX_STEPS = 498;
constexpr double RAY_MIN_FRAC_ROUND1 = 19.2;
constexpr int RAY_PROFILE_N = 13;
constexpr int RAY_PROFILE_HALF = 6;
constexpr int RAY_BOUND_LO = 1;
constexpr int RAY_BOUND_HI_MARGIN = 2;
constexpr double MONO_MIN_CONTRAST = 10.0;
constexpr double MONO_TIE_FRAC = 0.8;
constexpr double CHI_EPS = 1e-4;
constexpr double WIDTH_TRIM_FRAC = 0.05;
constexpr double ROUND2_RAY_K = 15.0;
constexpr double ROUND2_MIN_FRAC = 0.6;
constexpr double FIT_MARGIN_PX = 6;
constexpr int ADJUST_MIN_POINTS = 6;
constexpr double ADJUST_JITTER = 1e-8;
constexpr double ADJUST_COND_EPS = 1e-12;
constexpr double MU_MIN = 1e-7;
constexpr double LAM_EPS = 1e-9;
constexpr double NU_EPS = 1e-50;
constexpr double CONIC_F_EPS = 1e-50;
constexpr double QUALITY_FAIL = -1.0;
constexpr double DEDUP_DIST_PX = 3.0;
constexpr double OVEREXPOSED_RATIO = 0.3;
constexpr int SAMPLES_PER_SEG = 6;
constexpr double BC_CODE_RING_K = 3.0;
constexpr double BC_REF1_RING_K = 250.0 / 150.0;
constexpr double BC_REF2_RING_K = 99.9999 / 150.0;
constexpr double BC_OUTER_RING_K = 650.0 / 150.0;
constexpr int BC_OUTER_TOL = 2;
constexpr int BC_TYPE2_POPCOUNT = 7;
constexpr double DARK_RAY_MAX_STEPS_F = 499.0;
constexpr int DARK_RAY_MAX_STEPS = 499;
constexpr double DARK_MIN_GRADIENT = 20.0;
constexpr int DARK_MAX_ROUNDS = 8;
constexpr double DARK_RECENTER_TOL2 = 0.25;
constexpr int DARK_MIN_EDGE_POINTS = 5;
constexpr double DARK_DRIFT_PX = 1.0;
constexpr double DARK_BRIGHT_PK = 3.0;
constexpr double DARK_BOX_B1_K = 4.0;
constexpr double DARK_BOX_B2_K = 4.5;
constexpr int RESCAN_FLOOD_WIN = 8;

int bcNSeg(int barcodeType);       // {0:10, 1:12, 2:15}
double bcRingF(int barcodeType);   // {0:1.0, 1:1.2, 2:1.1}
int bcIdLimit(int barcodeType);    // {0:100, 1:300, 2:-1 全部}
int bcNecklaces(int barcodeType);  // {0:108, 1:352, 2:429}
double bcSwallowF(int barcodeType);

struct EllipseParams {
    bool whiteOnBlack = true;
    int boxSizeMax = 40;
    double minQuality = 0.2;
    double minQualityBarcode = 0.2;
    double minRadius = 1.5;
    double minRadiusBarcode = 1.5;
    double minContrast = 0.0;
    double minContrastBarcode = 0.0;  // 保留字段不实现
    int barcodeType = 0;
    int binarisationOffset = 42;
    int binarizationMode = 0;
    bool experimentalOptimizations = false;
    double minContrastAbs = 20.0;
    std::optional<std::array<double, 4>> barcodeRingFactors;  // 缺省环倍率（×f）
    bool barcodeOuterCheck = true;
    bool barcodeDarkSegmentIsOne = true;
    bool barcode_mode = true;

    static EllipseParams fromJson(const Json& j);  // 字段级覆盖
};

struct EllipseResult {
    double cx = 0.0;
    double cy = 0.0;
    double a = 0.0;   // 长半轴 rA(≥b)
    double b = 0.0;   // 短半轴 rB
    double angle_deg = 0.0;
    double quality = 0.0;
    bool coded = false;
    int code = -1;
    int code_id = -1;
    double bc_angle_deg = -1.0;
    double contrast = 0.0;
    double mean_contrast_gray = 0.0;
    double blur_size = 0.0;
    bool robust = false;
    bool overexposed = false;
};

struct EllipseFit {
    double cx = 0, cy = 0, rA = 0, rB = 0, phi = 0, quality = 0;
    Eigen::Matrix<double, 6, 1> conic = Eigen::Matrix<double, 6, 1>::Zero();
};

using BinImg = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>;

// 预处理：白点黑底归一（whiteOnBlack=false → v←maxGray−v）
std::pair<Eigen::MatrixXd, double> prepareImage(const Eigen::MatrixXd& img, double max_gray,
                                                const EllipseParams& params);
Eigen::MatrixXd localMean(const Eigen::MatrixXd& img, int kernel);
BinImg erode3x3(const BinImg& b);
BinImg binarize(const Eigen::MatrixXd& img, const EllipseParams& params, int kernel = BIN_KERNEL_A);

using Seed = std::tuple<double, double, int>;  // (sx, sy, r_est)
std::vector<Seed> scanSeeds(const BinImg& binimg, const EllipseParams& params,
                            int flood_window = -1);
void punchExclusionHoles(BinImg& binimg, const std::vector<EllipseResult>& ellipses);

std::optional<int> estimateThreshold(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                     int box_size, int mode);
// 返回 (begin, n) 或 nullopt
std::optional<std::pair<int, int>> getMonotonPart(const std::vector<double>& prof,
                                                  double min_contrast = MONO_MIN_CONTRAST);
// 返回 {pos, bright, dark, width} 或 nullopt
std::optional<std::array<double, 4>> edgeFromProfile(const std::vector<double>& prof,
                                                     double min_contrast = MONO_MIN_CONTRAST);
// 返回 {ex, ey, bright, dark, width} 或 nullopt
std::optional<std::array<double, 5>> castRay(const Eigen::MatrixXd& img,
                                             std::pair<double, double> c, double theta, double T,
                                             int max_steps = RAY_MAX_STEPS);
std::optional<std::array<double, 5>> castRayDark(const Eigen::MatrixXd& img,
                                                 std::pair<double, double> c, double theta,
                                                 int box_size);

std::optional<std::array<double, 5>> conicToEllipse(
    const Eigen::Matrix<double, 6, 1>& a);  // {cx,cy,rA,rB,phi} 打包为 5 元
std::optional<EllipseFit> ellipseAdjust(const Eigen::MatrixXd& pts);  // (N,2)
std::optional<EllipseFit> adjustStable(const Eigen::MatrixXd& pts);

std::optional<EllipseResult> fitBright(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                       int box_size, const EllipseParams& params,
                                       double max_gray);
std::optional<EllipseResult> fitDark(const Eigen::MatrixXd& img, std::pair<double, double> seed,
                                     int box_size, const EllipseParams& params,
                                     double max_gray);

// 码表查表：(id, angle_rad)；类无效/超上限 → (-1, -1.0)
std::pair<int, double> barcodeToNumber(int mask, int bctype);
// 段判决+相位搜索：返回 {mask, shift, err, max_min} 或 nullopt
std::optional<std::array<int, 3>> findBarcode(const std::vector<double>& samples, double ref,
                                              int sps, int S, bool dark_is_one);
void tryBarcode(const Eigen::MatrixXd& img, EllipseResult& e, const EllipseParams& params);

bool isPixelInsideInnerEllipse(const EllipseResult& e, double px, double py);
bool isEllipseOverexposed(const Eigen::MatrixXd& img, const EllipseResult& e, double max_gray,
                          std::optional<double> saturation = std::nullopt);
std::array<double, 3> ellipseQualityPreset(int q);
std::vector<EllipseResult> removeOnBarcode(std::vector<EllipseResult> results,
                                           const EllipseParams& params);

// 总控：img = 原始灰度（浮点），max_gray = 数据类型满量程（uint8=255）
std::vector<EllipseResult> detect(const Eigen::MatrixXd& img, double max_gray,
                                  const EllipseParams& params = EllipseParams(),
                                  const std::vector<EllipseResult>* known_ellipses = nullptr);

}  // namespace pg
