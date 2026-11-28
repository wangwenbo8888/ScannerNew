#pragma once

#include <osg/Group>
#include <QImage>
#include <QRectF>
#include <QString>
#include <QWidget>

#include <vector>

namespace scal { struct BoardSpec; }   // 09 客户端标定板定义（仅 .cpp 需要完整类型）

namespace calib_display {

osg::Group* buildCalibScene(const std::string& stlPath);

// 2D 标定板控件（Qt 绘制，无 3D 渲染）
// 261128 扩展为客户端标定实时面板：setLiveActive(true) 后 paintEvent 画
//   ① 标题行（站位 N/总·已采）② 目标姿态 ③ 换位提示 ④ 三项读数（逐项达标着色）
//   ⑤ 左相机标记帧（等比缩放）＋编号成功的点（锚点加粗带序号）
// 未激活时保持原静态示意图（旧五态循环采集流程回退用）。数据由 app 装配层 UI 线程灌入。
class CalibBoard2D : public QWidget {
public:
    explicit CalibBoard2D(QWidget* parent = nullptr);

    void setLiveActive(bool on) { live_ = on; update(); }
    // 标记帧（空 QImage＝尚无画面）＋编号成功的点（帧像素坐标）＋锚点下标（-1＝网格小点）
    void setLiveFrame(const QImage& frame, const std::vector<QPointF>& dots,
                      const std::vector<int>& anchorIdx, bool numberingOk);
    void setLiveText(const QString& title, const QString& target, const QString& hint);
    // 三项读数：距离/左右/前后（text 为空＝该行不显示）
    void setLiveReadings(const QString& distText, bool distOk,
                         const QString& yawText, bool yawOk,
                         const QString& pitchText, bool pitchOk);

protected:
    void paintEvent(QPaintEvent*) override;

private:
    bool live_ = false;
    QImage frame_;
    std::vector<QPointF> dots_;
    std::vector<int> anchor_;
    bool numberingOk_ = false;
    QString title_, target_, hint_;
    QString distText_, yawText_, pitchText_;
    bool distOk_ = false, yawOk_ = false, pitchOk_ = false;
};

// 标定板标志点状态图（261128：客户端标定分屏右半边的"棋盘"）
// 按真实板定义（scal::BoardSpec：网格/双间距/缺孔/锚点）画板，实时标出最新标记帧
// 检测到的标志点——绿＝本帧检出、红＝未检出、虚线圈＝缺孔、A~D＝锚点。
// 261128 用户指令：棋盘沿 Y 轴翻转（左右镜像，与左侧相机画面同向）。
// 未设板定义（客户端标定启动失败→回退旧流程，无检测数据）时保持原静态示意图。
// 数据由 app 装配层 UI 线程灌入。
class CalibBoardStatus : public QWidget {
public:
    explicit CalibBoardStatus(QWidget* parent = nullptr);

    // 板定义（设置后按真实板画；格位锚落格位、网格外锚按板 mm）
    void setBoardSpec(const scal::BoardSpec& spec);
    // 最新标记帧的检测结果：三者等长、与 09 GateReading::dotAnchorIdx/dotCol/dotRow
    // 同序（网格外锚点 col=row=-1）；numberingOk=false＝该帧未识别到板（全部按未检出画）
    void setDetected(const std::vector<int>& anchorIdx, const std::vector<int>& col,
                     const std::vector<int>& row, bool numberingOk);
    // 板下方提示条（空＝不显示；warning＝红底，用于"未识别到标定板"）
    void setNotice(const QString& text, bool warning = false) { notice_ = text; noticeWarn_ = warning; update(); }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    // setBoardSpec 换算的纯几何（真实板系 mm：x 沿列、y 沿行；绘制时 x 镜像——见 .cpp）
    int cols_ = 0, rows_ = 0;
    std::vector<char> cellKind_;      // 行主序 r*cols+c：0 小点 / 1 缺孔 / 2 格位锚
    std::vector<int> cellAnchor_;     // 格位锚的统一锚表下标（其余 -1）
    std::vector<QPointF> cellMm_;     // 格位板系 mm
    std::vector<QPointF> anchorMm_;   // 统一锚表（格位锚在前、网格外锚在后）
    std::vector<char> anchorInGrid_;  // 该锚是否落在格位上（落格者随格位画，不另画）
    QRectF boardMm_;                  // 板外形（非空＝板定义已就位；网格＋锚外扩留边）
    double dotR_ = 0.0, bigR_ = 0.0;  // 小点/锚点半径 mm
    double pitchMinMm_ = 0.0;         // 双间距取小者（点径封顶防重叠用）
    std::vector<char> gridHit_, anchorHit_;   // 本帧检出标志
    bool numberingOk_ = false;
    QString notice_;
    bool noticeWarn_ = false;
};

} // namespace calib_display
