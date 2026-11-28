#pragma once

#include <osg/Group>
#include <QImage>
#include <QString>
#include <QWidget>

#include <vector>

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

} // namespace calib_display
