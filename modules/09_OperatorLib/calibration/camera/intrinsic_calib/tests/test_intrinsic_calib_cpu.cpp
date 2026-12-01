#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>

#include "intrinsic_calib_cpu.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

using namespace calib;

namespace {

std::vector<cv::Point3f> makeObjectPoints(int w, int h, double sz) {
    std::vector<cv::Point3f> obj;
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j)
            obj.emplace_back(static_cast<float>(j * sz), static_cast<float>(i * sz), 0.0f);
    return obj;
}

std::vector<std::vector<cv::Point2f>> projectSyntheticPoints(
    int num_frames,
    const std::vector<cv::Point3f>& obj,
    const cv::Mat& K, const cv::Mat& D,
    int img_w, int img_h)
{
    std::vector<std::vector<cv::Point2f>> all_pts;
    for (int i = 0; i < num_frames; ++i) {
        double ax = 0.3 * std::sin(i * 0.5);
        double ay = 0.3 * std::cos(i * 0.7);
        cv::Mat rvec = (cv::Mat_<double>(3, 1) << ax, ay, 0.0);
        cv::Mat tvec = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 500.0);

        std::vector<cv::Point2f> pts;
        cv::projectPoints(obj, rvec, tvec, K, D, pts);

        bool all_inside = true;
        for (const auto& p : pts) {
            if (p.x < 0 || p.x >= img_w || p.y < 0 || p.y >= img_h) {
                all_inside = false;
                break;
            }
        }
        if (all_inside) {
            all_pts.push_back(std::move(pts));
        }
    }
    return all_pts;
}

IntrinsicCalibParams makeTestParams() {
    IntrinsicCalibParams p;
    p.chessboard_width = 5;
    p.chessboard_height = 4;
    p.square_size_mm = 20.0;
    p.image_width = 640;
    p.image_height = 480;
    p.use_calibrateCameraRO = false;
    p.calib_flags = 0;
    return p;
}

} // anonymous namespace

TEST(IntrinsicCalibParamsTest, DefaultValues) {
    IntrinsicCalibParams p;
    EXPECT_EQ(p.chessboard_width, 11);
    EXPECT_EQ(p.chessboard_height, 8);
    EXPECT_DOUBLE_EQ(p.square_size_mm, 15.0);
    EXPECT_EQ(p.image_width, 2048);
    EXPECT_EQ(p.image_height, 1536);
    EXPECT_TRUE(p.use_calibrateCameraRO);
}

TEST(IntrinsicCalibParamsTest, HelperMethods) {
    IntrinsicCalibParams p;
    EXPECT_EQ(p.imageSize(), cv::Size(2048, 1536));
    EXPECT_EQ(p.totalCorners(), 88);
}

TEST(IntrinsicCalibParamsTest, FromJsonFileNotFound) {
    IntrinsicCalibParams p = IntrinsicCalibParams::fromJson("nonexistent_file.json");
    EXPECT_EQ(p.chessboard_width, 11);
}

TEST(IntrinsicCalibParamsTest, FromJsonValidFile) {
    std::string path = "test_params_temp.json";
    {
        std::ofstream ofs(path);
        ofs << R"({"chessboard_width": 7, "chessboard_height": 5, "square_size_mm": 25.0})";
    }

    IntrinsicCalibParams p = IntrinsicCalibParams::fromJson(path);
    EXPECT_EQ(p.chessboard_width, 7);
    EXPECT_EQ(p.chessboard_height, 5);
    EXPECT_DOUBLE_EQ(p.square_size_mm, 25.0);

    std::filesystem::remove(path);
}

TEST(MonocularCalibResultTest, DefaultInvalid) {
    MonocularCalibResult r;
    EXPECT_FALSE(r.isValid());
    EXPECT_TRUE(r.camera_matrix.empty());
}

TEST(MonocularCalibResultTest, ClearResetsState) {
    MonocularCalibResult r;
    r.camera_matrix = cv::Mat::eye(3, 3, CV_64F);
    r.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    r.rms_error = 0.5;
    EXPECT_TRUE(r.isValid());

    r.clear();
    EXPECT_FALSE(r.isValid());
    EXPECT_DOUBLE_EQ(r.rms_error, 0.0);
    EXPECT_TRUE(r.per_view_errors.empty());
}

TEST(IntrinsicCalibResultTest, DefaultInvalid) {
    IntrinsicCalibResult r;
    EXPECT_FALSE(r.isValid());
}

TEST(IntrinsicCalibCPUTest, EmptyPointsReturnsFalse) {
    IntrinsicCalibParams params = makeTestParams();
    IntrinsicCalibCPU calib(params);

    std::vector<std::vector<cv::Point2f>> empty;
    IntrinsicCalibResult result;
    EXPECT_FALSE(calib.Execute(empty, empty, result));
}

TEST(IntrinsicCalibCPUTest, MismatchedFrameCount) {
    IntrinsicCalibParams params = makeTestParams();
    IntrinsicCalibCPU calib(params);

    std::vector<std::vector<cv::Point2f>> left(3);
    std::vector<std::vector<cv::Point2f>> right(5);
    IntrinsicCalibResult result;
    EXPECT_FALSE(calib.Execute(left, right, result));
}

TEST(IntrinsicCalibCPUTest, SingleCameraEmptyPoints) {
    IntrinsicCalibParams params = makeTestParams();
    IntrinsicCalibCPU calib(params);

    std::vector<std::vector<cv::Point2f>> empty;
    MonocularCalibResult result;
    EXPECT_FALSE(calib.Execute(empty, result));
}

TEST(IntrinsicCalibCPUTest, ParamsAccessor) {
    IntrinsicCalibParams params = makeTestParams();
    IntrinsicCalibCPU calib(params);
    EXPECT_EQ(calib.GetParams().chessboard_width, 5);
    EXPECT_EQ(calib.GetParams().chessboard_height, 4);
}

TEST(IntrinsicCalibCPUTest, SingleCalibrationWithProjectedPoints) {
    IntrinsicCalibParams params = makeTestParams();

    cv::Mat K = (cv::Mat_<double>(3, 3) << 800, 0, 320, 0, 800, 240, 0, 0, 1);
    cv::Mat D = cv::Mat::zeros(5, 1, CV_64F);

    auto obj = makeObjectPoints(5, 4, 20.0);
    auto pts = projectSyntheticPoints(15, obj, K, D, 640, 480);

    ASSERT_GE(pts.size(), 3u);

    IntrinsicCalibCPU calib(params);
    MonocularCalibResult result;
    ASSERT_TRUE(calib.Execute(pts, result));

    EXPECT_TRUE(result.isValid());
    EXPECT_GT(result.rms_error, 0.0);
    EXPECT_LT(result.rms_error, 1.0);
    EXPECT_EQ(result.valid_frame_count, static_cast<int>(pts.size()));
    EXPECT_EQ(static_cast<int>(result.per_view_errors.size()), result.valid_frame_count);

    double fx_diff = std::abs(result.camera_matrix.at<double>(0, 0) - 800.0);
    double fy_diff = std::abs(result.camera_matrix.at<double>(1, 1) - 800.0);
    EXPECT_LT(fx_diff, 50.0);
    EXPECT_LT(fy_diff, 50.0);
}

TEST(IntrinsicCalibCPUTest, StereoCalibrationWithProjectedPoints) {
    IntrinsicCalibParams params = makeTestParams();

    cv::Mat K = (cv::Mat_<double>(3, 3) << 800, 0, 320, 0, 800, 240, 0, 0, 1);
    cv::Mat D = cv::Mat::zeros(5, 1, CV_64F);

    auto obj = makeObjectPoints(5, 4, 20.0);
    auto left_pts = projectSyntheticPoints(15, obj, K, D, 640, 480);
    auto right_pts = projectSyntheticPoints(15, obj, K, D, 640, 480);

    size_t n = std::min(left_pts.size(), right_pts.size());
    ASSERT_GE(n, 3u);
    left_pts.resize(n);
    right_pts.resize(n);

    IntrinsicCalibCPU calib(params);
    IntrinsicCalibResult result;
    ASSERT_TRUE(calib.Execute(left_pts, right_pts, result));

    EXPECT_TRUE(result.isValid());
    EXPECT_EQ(result.total_frames_input, static_cast<int>(n));
    EXPECT_GT(result.reproj_error_mean, 0.0);
    EXPECT_LT(result.reproj_error_mean, 1.0);
}

TEST(IntrinsicCalibCPUTest, WrongPointCountFramesSkipped) {
    IntrinsicCalibParams params = makeTestParams();
    int expected = params.totalCorners();

    cv::Mat K = (cv::Mat_<double>(3, 3) << 800, 0, 320, 0, 800, 240, 0, 0, 1);
    cv::Mat D = cv::Mat::zeros(5, 1, CV_64F);
    auto obj = makeObjectPoints(5, 4, 20.0);
    auto good_pts = projectSyntheticPoints(5, obj, K, D, 640, 480);
    ASSERT_GE(good_pts.size(), 2u);

    std::vector<std::vector<cv::Point2f>> mixed;
    mixed.push_back(good_pts[0]);
    mixed.push_back({cv::Point2f(1, 2), cv::Point2f(3, 4)});
    mixed.push_back(good_pts[1]);

    IntrinsicCalibCPU calib(params);
    MonocularCalibResult result;
    ASSERT_TRUE(calib.Execute(mixed, result));

    EXPECT_EQ(result.valid_frame_count, 2);
}

TEST(SaveLoadTest, SaveAndLoadResult) {
    IntrinsicCalibResult original;
    original.left.camera_matrix = (cv::Mat_<double>(3, 3) << 1000, 0, 320, 0, 1000, 240, 0, 0, 1);
    original.left.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.left.rms_error = 0.35;
    original.left.valid_frame_count = 10;
    original.left.per_view_errors = {0.1, 0.2, 0.3, 0.4, 0.5};

    original.right.camera_matrix = (cv::Mat_<double>(3, 3) << 1050, 0, 330, 0, 1050, 250, 0, 0, 1);
    original.right.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.right.rms_error = 0.42;
    original.right.valid_frame_count = 10;

    original.reproj_error_mean = 0.38;
    original.reproj_error_std = 0.02;
    original.valid_frames_count = 10;
    original.total_frames_input = 12;

    std::string filepath = "test_save_load_result.yaml";
    EXPECT_TRUE(IntrinsicCalibCPU::SaveResult(filepath, original));

    IntrinsicCalibResult loaded;
    EXPECT_TRUE(IntrinsicCalibCPU::LoadResult(filepath, loaded));

    EXPECT_TRUE(loaded.isValid());
    EXPECT_DOUBLE_EQ(loaded.left.rms_error, 0.35);
    EXPECT_DOUBLE_EQ(loaded.right.rms_error, 0.42);
    EXPECT_DOUBLE_EQ(loaded.reproj_error_mean, 0.38);
    EXPECT_EQ(loaded.left.per_view_errors.size(), 5u);
    EXPECT_NEAR(loaded.left.per_view_errors[2], 0.3, 1e-6);
    EXPECT_EQ(loaded.left.camera_matrix.at<double>(0, 0), 1000);
    EXPECT_EQ(loaded.right.camera_matrix.at<double>(0, 0), 1050);

    std::filesystem::remove(filepath);
}

TEST(SaveLoadTest, LoadNonexistentFile) {
    IntrinsicCalibResult result;
    EXPECT_FALSE(IntrinsicCalibCPU::LoadResult("nonexistent.yaml", result));
}

TEST(SaveLoadTest, SaveLoadMonoResult) {
    MonocularCalibResult original;
    original.camera_matrix = (cv::Mat_<double>(3, 3) << 800, 0, 400, 0, 800, 300, 0, 0, 1);
    original.dist_coeffs = (cv::Mat_<double>(5, 1) << -0.1, 0.05, 0.001, 0.002, 0.0);
    original.rms_error = 0.25;
    original.valid_frame_count = 8;

    std::string filepath = "test_mono_save.yaml";
    EXPECT_TRUE(IntrinsicCalibCPU::SaveMonoResult(filepath, "cam0", original));

    MonocularCalibResult loaded;
    EXPECT_TRUE(IntrinsicCalibCPU::LoadMonoResult(filepath, "cam0", loaded));

    EXPECT_TRUE(loaded.isValid());
    EXPECT_DOUBLE_EQ(loaded.rms_error, 0.25);
    EXPECT_EQ(loaded.camera_matrix.at<double>(0, 0), 800);
    EXPECT_NEAR(loaded.dist_coeffs.at<double>(0), -0.1, 1e-10);

    std::filesystem::remove(filepath);
}

TEST(MoveSemanticsTest, MoveConstructor) {
    IntrinsicCalibParams params = makeTestParams();
    IntrinsicCalibCPU calib1(params);
    EXPECT_EQ(calib1.GetParams().chessboard_width, 5);

    IntrinsicCalibCPU calib2(std::move(calib1));
    EXPECT_EQ(calib2.GetParams().chessboard_width, 5);
}

// ============= JSON Serialization Tests =============

TEST(MonocularCalibResultJsonTest, RoundTrip) {
    MonocularCalibResult original;
    original.camera_matrix = (cv::Mat_<double>(3, 3) << 800, 0, 320, 0, 800, 240, 0, 0, 1);
    original.dist_coeffs = (cv::Mat_<double>(5, 1) << -0.1, 0.05, 0.001, 0.002, 0.0);
    original.rms_error = 0.25;
    original.valid_frame_count = 8;
    original.per_view_errors = {0.1, 0.2, 0.3};

    auto j = original.toJson();
    auto loaded = MonocularCalibResult::fromJson(j);

    EXPECT_TRUE(loaded.isValid());
    EXPECT_DOUBLE_EQ(loaded.rms_error, 0.25);
    EXPECT_EQ(loaded.valid_frame_count, 8);
    EXPECT_EQ(loaded.per_view_errors.size(), 3u);
    EXPECT_DOUBLE_EQ(loaded.camera_matrix.at<double>(0, 0), 800.0);
    EXPECT_NEAR(loaded.dist_coeffs.at<double>(0), -0.1, 1e-10);
}

TEST(IntrinsicCalibResultJsonTest, RoundTrip) {
    IntrinsicCalibResult original;
    original.left.camera_matrix = (cv::Mat_<double>(3, 3) << 1000, 0, 320, 0, 1000, 240, 0, 0, 1);
    original.left.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.left.rms_error = 0.35;
    original.left.valid_frame_count = 10;
    original.left.per_view_errors = {0.1, 0.2, 0.3, 0.4, 0.5};

    original.right.camera_matrix = (cv::Mat_<double>(3, 3) << 1050, 0, 330, 0, 1050, 250, 0, 0, 1);
    original.right.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.right.rms_error = 0.42;
    original.right.valid_frame_count = 10;

    original.reproj_error_mean = 0.38;
    original.reproj_error_std = 0.02;
    original.valid_frames_count = 10;
    original.total_frames_input = 12;

    auto j = original.toJson();
    auto loaded = IntrinsicCalibResult::fromJson(j);

    EXPECT_TRUE(loaded.isValid());
    EXPECT_DOUBLE_EQ(loaded.left.rms_error, 0.35);
    EXPECT_DOUBLE_EQ(loaded.right.rms_error, 0.42);
    EXPECT_DOUBLE_EQ(loaded.reproj_error_mean, 0.38);
    EXPECT_DOUBLE_EQ(loaded.reproj_error_std, 0.02);
    EXPECT_EQ(loaded.valid_frames_count, 10);
    EXPECT_EQ(loaded.total_frames_input, 12);
    EXPECT_EQ(loaded.left.per_view_errors.size(), 5u);
    EXPECT_DOUBLE_EQ(loaded.left.camera_matrix.at<double>(0, 0), 1000.0);
    EXPECT_DOUBLE_EQ(loaded.right.camera_matrix.at<double>(0, 0), 1050.0);
}

TEST(SaveLoadJsonTest, SaveAndLoadResultJson) {
    IntrinsicCalibResult original;
    original.left.camera_matrix = (cv::Mat_<double>(3, 3) << 1000, 0, 320, 0, 1000, 240, 0, 0, 1);
    original.left.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.left.rms_error = 0.35;
    original.left.valid_frame_count = 10;
    original.left.per_view_errors = {0.1, 0.2, 0.3};

    original.right.camera_matrix = (cv::Mat_<double>(3, 3) << 1050, 0, 330, 0, 1050, 250, 0, 0, 1);
    original.right.dist_coeffs = cv::Mat::zeros(5, 1, CV_64F);
    original.right.rms_error = 0.42;
    original.right.valid_frame_count = 10;

    original.reproj_error_mean = 0.38;
    original.reproj_error_std = 0.02;
    original.valid_frames_count = 10;
    original.total_frames_input = 12;

    std::string filepath = "test_save_load_result.json";
    EXPECT_TRUE(IntrinsicCalibCPU::SaveResultJson(filepath, original));

    IntrinsicCalibResult loaded;
    EXPECT_TRUE(IntrinsicCalibCPU::LoadResultJson(filepath, loaded));

    EXPECT_TRUE(loaded.isValid());
    EXPECT_DOUBLE_EQ(loaded.left.rms_error, 0.35);
    EXPECT_DOUBLE_EQ(loaded.right.rms_error, 0.42);
    EXPECT_DOUBLE_EQ(loaded.reproj_error_mean, 0.38);
    EXPECT_DOUBLE_EQ(loaded.left.camera_matrix.at<double>(0, 0), 1000.0);
    EXPECT_DOUBLE_EQ(loaded.right.camera_matrix.at<double>(0, 0), 1050.0);

    std::filesystem::remove(filepath);
}

TEST(SaveLoadJsonTest, LoadNonexistentJsonFile) {
    IntrinsicCalibResult result;
    EXPECT_FALSE(IntrinsicCalibCPU::LoadResultJson("nonexistent.json", result));
}

// ============ 客户端标定接口（261129：逐帧二维圆心＋已知三维点，各帧点数可不同）============

namespace {

// 新标准客户端标定板形态的物点（与 config/client_board.json 同构）：6×7 双间距 35/45mm、
// 网格居中系、3 缺孔、3 网格外锚——非单一间距规则棋盘，规则棋盘接口喂不进
std::vector<cv::Point3f> makeClientBoardPoints() {
    std::vector<cv::Point3f> obj;
    const int cols = 6, rows = 7;
    auto missing = [](int c, int r) {
        return (c == 2 && r == 2) || (c == 3 && r == 2) || (c == 3 && r == 4);
    };
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            if (!missing(c, r))
                obj.emplace_back(static_cast<float>((c - (cols - 1) / 2.0) * 35.0),
                                 static_cast<float>((r - (rows - 1) / 2.0) * 45.0), 0.0f);
    obj.emplace_back(-17.4f, -30.1f, 0.0f);
    obj.emplace_back(12.7f, -29.7f, 0.0f);
    obj.emplace_back(12.6f, 29.9f, 0.0f);
    return obj;
}

struct ClientSynthetic {
    cv::Mat K, D;
    std::vector<std::vector<cv::Point3f>> obj;
    std::vector<std::vector<cv::Point2f>> img;
    std::vector<cv::Mat> rvecs, tvecs;        // 各帧位姿（重投影用）
};

// 合成帧：倾斜姿态各异；每帧裁掉不同的边缘子集（模拟实机边缘圆点出画）→ 各帧点数不同
ClientSynthetic makeClientSynthetic(int frames) {
    ClientSynthetic s;
    const double fx = 1800.0, fy = 1798.0, cx = 844.0, cy = 700.0;
    s.K = (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
    s.D = (cv::Mat_<double>(5, 1) << -0.08, 0.02, 0.001, -0.002, 0.0);
    const auto board = makeClientBoardPoints();
    for (int i = 0; i < frames; ++i) {
        cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.35 * std::sin(i * 1.7),
                                                 0.35 * std::cos(i * 1.3), 0.05 * std::sin(i));
        cv::Mat tvec = (cv::Mat_<double>(3, 1) << 20.0 * std::cos(i), 15.0 * std::sin(i * 0.9), 420.0);
        std::vector<cv::Point2f> pts;
        cv::projectPoints(board, rvec, tvec, s.K, s.D, pts);
        const float umin = 60.0f * (i % 4);      // 第 i 帧只留 u ≥ umin 的点
        std::vector<cv::Point3f> o;
        std::vector<cv::Point2f> p;
        for (size_t k = 0; k < pts.size(); ++k) {
            if (pts[k].x < umin || pts[k].x >= 1680.0f || pts[k].y < 20.0f || pts[k].y >= 1380.0f) continue;
            o.push_back(board[k]);
            p.push_back(pts[k]);
        }
        s.obj.push_back(o);
        s.img.push_back(p);
        s.rvecs.push_back(rvec);
        s.tvecs.push_back(tvec);
    }
    return s;
}

IntrinsicCalibParams clientParams() {
    IntrinsicCalibParams p;
    p.image_width = 1688;
    p.image_height = 1400;
    p.use_calibrateCameraRO = false;
    p.calib_flags = 0;
    return p;
}

}  // anonymous namespace

// 主用例：新标准板物点（双间距/缺孔/外锚）＋各帧不同子集 → 内参可解且接近真值
TEST(IntrinsicCalibCpuClientTest, IrregularBoardPerViewSubsets) {
    auto s = makeClientSynthetic(12);
    ASSERT_EQ(s.img.size(), 12u);
    bool varying = false;
    for (size_t i = 1; i < s.img.size(); ++i)
        varying = varying || s.img[i].size() != s.img[i - 1].size();
    EXPECT_TRUE(varying);                         // 各帧点数确实不同

    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_TRUE(op.Execute(s.img, s.obj, r));
    ASSERT_TRUE(r.success);
    // 严格帧序：位姿/逐帧误差与输入帧一一对应
    ASSERT_EQ(r.rvecs.size(), s.img.size());
    ASSERT_EQ(r.tvecs.size(), s.img.size());
    ASSERT_EQ(r.per_view_errors.size(), s.img.size());
    EXPECT_EQ(r.valid_frame_count, 12);
    // 无噪合成：回到真值
    EXPECT_LT(r.rms_error, 0.05);
    EXPECT_NEAR(r.camera_matrix.at<double>(0, 0), 1800.0, 1800.0 * 0.005);
    EXPECT_NEAR(r.camera_matrix.at<double>(1, 1), 1798.0, 1798.0 * 0.005);
    EXPECT_NEAR(r.camera_matrix.at<double>(0, 2), 844.0, 2.0);
    EXPECT_NEAR(r.camera_matrix.at<double>(1, 2), 700.0, 2.0);
    for (size_t i = 0; i < s.img.size(); ++i) {   // 逐帧位姿对应（同序、同物点系）
        std::vector<cv::Point2f> prj;
        cv::projectPoints(s.obj[i], r.rvecs[i], r.tvecs[i], r.camera_matrix, r.dist_coeffs, prj);
        double mx = 0.0;
        for (size_t k = 0; k < prj.size(); ++k) mx = std::max(mx, cv::norm(prj[k] - s.img[i][k]));
        EXPECT_LT(mx, 1.0) << "frame " << i;
    }
    // 规则棋盘接口不受影响：点数≠totalCorners 的帧照旧被剔（剔空即失败，不抛异常）
    MonocularCalibResult r2;
    EXPECT_FALSE(op.Execute(s.img, r2));
    EXPECT_FALSE(r2.success);
}

// 像点帧数≠物点帧数 → 整体失败（不部分求解）
TEST(IntrinsicCalibCpuClientTest, FrameCountMismatchFails) {
    auto s = makeClientSynthetic(6);
    s.obj.pop_back();
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_FALSE(op.Execute(s.img, s.obj, r));
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("frame count mismatch"), std::string::npos);
    EXPECT_TRUE(r.rvecs.empty());
}

// 某帧像点数≠物点数 → 整体失败
TEST(IntrinsicCalibCpuClientTest, PointCountMismatchFailsWhole) {
    auto s = makeClientSynthetic(6);
    s.obj[3].pop_back();                          // 第 3 帧物点少一个
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_FALSE(op.Execute(s.img, s.obj, r));    // 整体失败、不剔帧
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("Frame 3 point count mismatch"), std::string::npos);
    EXPECT_TRUE(r.rvecs.empty());
}

// 某帧点数 <4 → 整体失败
TEST(IntrinsicCalibCpuClientTest, TooFewPointsFailsWhole) {
    auto s = makeClientSynthetic(6);
    s.img[2].resize(3);                           // 不足 4 点定不了单应
    s.obj[2].resize(3);
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_FALSE(op.Execute(s.img, s.obj, r));
    EXPECT_NE(r.message.find("fewer than 4 points"), std::string::npos);
}

// 空输入 → 失败
TEST(IntrinsicCalibCpuClientTest, EmptyInputFails) {
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_FALSE(op.Execute({}, {}, r));
    EXPECT_FALSE(r.success);
    EXPECT_FALSE(r.message.empty());
}

// 含 NaN/Inf 点 → 整体失败
TEST(IntrinsicCalibCpuClientTest, NonFinitePointFailsWhole) {
    auto s = makeClientSynthetic(6);
    s.img[1][5].x = std::numeric_limits<float>::quiet_NaN();
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult r;
    EXPECT_FALSE(op.Execute(s.img, s.obj, r));
    EXPECT_NE(r.message.find("non-finite"), std::string::npos);
}

// 非平面物点：不给内参初值失败、给初值（五参重载）成功
TEST(IntrinsicCalibCpuClientTest, NonPlanarPointsNeedInitialGuess) {
    // 板点修正后的物点带离面分量：无初值接口须失败（OpenCV 拒绝非平面标定架）；带上一轮内参
    // 作初值的重载须成功，且内参与平面解一致量级
    auto s = makeClientSynthetic(10);
    IntrinsicCalibCPU op(clientParams());
    MonocularCalibResult planar;
    ASSERT_TRUE(op.Execute(s.img, s.obj, planar));
    for (size_t f = 0; f < s.obj.size(); ++f) {               // 物点加离面起伏，图像按新物点重投影
        for (size_t k = 0; k < s.obj[f].size(); ++k)
            s.obj[f][k].z += 0.1f * static_cast<float>((k % 5) - 2);   // ±0.2mm
        cv::projectPoints(s.obj[f], s.rvecs[f], s.tvecs[f], s.K, s.D, s.img[f]);
    }
    MonocularCalibResult noGuess;
    EXPECT_FALSE(op.Execute(s.img, s.obj, noGuess));
    MonocularCalibResult guessed;
    EXPECT_TRUE(op.Execute(s.img, s.obj, planar.camera_matrix, planar.dist_coeffs, guessed));
    ASSERT_TRUE(guessed.success);
    EXPECT_EQ(guessed.rvecs.size(), s.img.size());
    EXPECT_NEAR(guessed.camera_matrix.at<double>(0, 0), planar.camera_matrix.at<double>(0, 0),
                planar.camera_matrix.at<double>(0, 0) * 0.005);
    // 初值缺失（空矩阵）须明确失败
    MonocularCalibResult bad;
    EXPECT_FALSE(op.Execute(s.img, s.obj, cv::Mat(), cv::Mat(), bad));
    EXPECT_NE(bad.message.find("initial camera matrix"), std::string::npos);
}
