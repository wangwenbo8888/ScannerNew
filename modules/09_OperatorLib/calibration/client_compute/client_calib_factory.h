// client_calib_factory.h -- 客户端标定结果 → 厂家格式标定档（261128）
//
// 为什么要有它：设备扫描链只认厂家格式——06 CalibrationRepository::load 识别
// schema "factory_calib.*" 做键路径适配，07 扫描流水线直接读 config/camera_calib.json
// 取"最近温度档"，激光匹配按固定文件名读 CMTT 温表二进制。「确认保存后更新前面的
// 标定参数」＝用本模块产出的文件替换 config/ 下现役文件（调用方先备份）。
//
// 产出（name＝config/ 下相对文件名；bytes＝文件内容）：
//   calibration.json ＋ camera_calib.json   相机档（同内容；schema factory_calib.camera_calib.v1）
//   laser_calib.json（T 组）/ laser_calib_right_skew.json（V 组）
//                                           激光档（schema factory_calib.laser_calib.v2）
//   curve_map_temp_table.bin（T）/ _V.bin / _C.bin / _D.bin   激光温度表（CMTT sidecar）
// 某激光组拟合/温表失败的，该组文件不产出（notes 记原因）——调用方保留原档并提示。
// 口径与厂家现役一致：矫正 α=1、相机温表 61 档（22.5℃ ±15℃ / 0.5℃）、
//   激光温表 10 档 × 4℃（下 2 上 7）、深度窗 [200,500]、行距随激光链（0.67）。
#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

#include "client_calib_compute.h"   // ClientCalibFile
#include "pipeline/calib_pipeline.h"

namespace Scanner {
namespace calibration {

struct ClientCalibFactoryFiles {
    bool cameraOk = false;
    std::string message;
    std::vector<ClientCalibFile> files;
    std::vector<std::string> notes;     // 未产出的文件及原因
};

// 管线输出 → 厂家格式全套
ClientCalibFactoryFiles buildFactoryCalibFiles(const scal::PipelineOutput& out,
                                               const cv::Size& imageSize);

// 厂家相机档 JSON（calibration.json / camera_calib.json 同内容）
std::string buildFactoryCameraJson(const scal::CameraChainOutput& c, int totalViews,
                                   const cv::Size& imageSize);

// 厂家激光档 JSON：一个激光组的 PJC＋外参温表（＋温表文件名/哈希信息）
std::string buildFactoryLaserJson(const calib::laser::LaserGroupResult& g,
                                  const calib::CurveMapTempTableResult* cmtt,
                                  const std::string& binName, double epipolarRowStep);

}  // namespace calibration
}  // namespace Scanner
