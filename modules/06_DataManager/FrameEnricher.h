#pragma once
// ============================================================================
// FrameEnricher.h — 出口查表器（DataPlane · 扫描工作流 02-⑤）
//
// 按帧温每帧查两张补偿表（立体矫正表 + 激光平面映射表），选最近档（阶梯
// 0.2℃）填 CalibSnapshot，随帧附带产出 EnhancedFrame——算子无查表动作。
//
// 选档规则：tiers 按 tempC 升序（实现内防御排序）；取 |t - tier.tempC| 最小
// 者，并列取低温档（确定性）。
// 滞回规则（261125 边界抖动修复）：传入前帧档（prev*Tier，-1/越界＝无前帧走
// 原逻辑）时加滞回——新档须比前档近出「档距×50%」才切换；帧温亚噪声在档边
// 界抖动（实测 29.8℃ 下 44↔45 连翻）时保持当前档。保持档的温度偏差上界
// ＝0.75×档距（0.2℃ 档距下 0.15℃）；帧温正落在新档温上（dNear=0）
// 恒切换——档心处标定精确不受滞回影响。
// 降级规则：单表空 → 对应 tier=-1 且返回 warning；两表全空 → fail；
//           帧温越出表范围 → clamp 首/末档 + warning；命中 → ok。
// 输入契约：空 Mat 输入透传空帧（上游 08/02 侧保证非空）。
// ============================================================================

#include "base/types.h"
#include "EnhancedFrame.h"
#include "TempTableTypes.h"

namespace Scanner::data {

/// 出口查表：填充 out（gray 深拷贝 + snapshot 档数据/档索引 + 帧温/帧号）。
/// prevStereoTier/prevLaserTier：上一帧选中的档索引（调用方会话态；-1 或
/// 越界＝无前帧，跳过滞回）。带默认值——既有调用（单参）行为不变。
Result enrich(const cv::Mat& grayL, const cv::Mat& grayR, double temperatureC,
              const StereoTempTable& stereoTable, const PlaneMapTempTableRef& laserTable,
              uint64_t frameId, EnhancedFrame& out,
              int prevStereoTier = -1, int prevLaserTier = -1);

} // namespace Scanner::data
