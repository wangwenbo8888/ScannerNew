// zfo_stages.cpp — 【261129 原版复刻引擎 ZFO】前处理、关键帧门、阶段 1～3 的实现。
// 依据：docs/plans/orig-port/05-stages-and-weights.md（伪码＋反汇编）；对账：tests/test_zfo_parity.cpp。
// 浮点一律按原版的单精度次序书写，不做任何重排或合并——逐位对账依赖这一点。
#include "zfo/zfo_stages.h"

#include <cmath>
#include <limits>

namespace zfo {

namespace {
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kScoreBase = -10000.0f;

inline bool Valid(const Pnf& p) { return (p.status & 0xFFu) != 0u; }

/// |a − b|²（float；dx²+dy²+dz²）
inline float Dist2(const Pnf& a, const Pnf& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}
}  // namespace

std::vector<Range> Partition(int n, int threads) {
    std::vector<Range> out;
    if (threads <= 0) threads = 1;
    const int per = n / threads;
    for (int t = 0; t < threads; ++t) {
        Range r;
        r.begin = t * per;
        r.chunk = (t < threads - 1) ? per : per + n % threads;
        out.push_back(r);
    }
    return out;
}

float PreprocessWparam(const Pnf* pts, int n, float wIn, float wPrev) {
    float sum = 0.0f;
    for (int k = 0; k + 1 < n; ++k) {
        if (!Valid(pts[k]) || !Valid(pts[k + 1])) continue;
        const float d = std::sqrt(Dist2(pts[k + 1], pts[k]));
        if (d < 10.0f) sum += d;
    }
    if (0.0f < sum) {
        const float t = sum * 0.0015f - 3.5f;
        const float hi = (2.5f <= t) ? 2.5f : t;
        const float f = (0.6666667f < hi) ? hi : 0.6666667f;
        const float q = wIn / f;
        const float w1 = (1.0f <= q) ? 1.0f : q;
        return (0.2f < w1) ? w1 : 0.2f;
    }
    return wPrev;
}

bool KeyframeGate(const Pose& cur, const Pose& prev, float grid, int divisor, float angleDeg) {
    const double dx = cur.t(0) - prev.t(0);
    const double dy = cur.t(1) - prev.t(1);
    const double dz = cur.t(2) - prev.t(2);
    const double d2 = (dx * dx + dy * dy) + dz * dz;
    if (static_cast<float>(d2) > grid / static_cast<float>(divisor)) return true;
    const double dot = (cur.m[1] * prev.m[1] + cur.m[0] * prev.m[0]) + cur.m[2] * prev.m[2];
    const double ang = std::acos(dot) * 180.0 / 3.1415926535;
    return static_cast<float>(ang) > angleDeg;
}

void Stage1Transform(Pnf* pts, int n, const Pose& pose, float f, float camW, float camH, float* bufZ, float* bufR2) {
    const float whf = camW * camW + camH * camH;
    const double k4 = 4.0 / static_cast<double>(whf);
    const double* M = pose.m;
    for (int i = 0; i < n; ++i) {
        Pnf& p = pts[i];
        bufZ[i] = p.z;
        const double x = p.x, y = p.y, z = p.z;
        const double u = static_cast<double>(f) * x * (1.0 / z);
        const double v = static_cast<double>(f) * y * (1.0 / z);
        bufR2[i] = static_cast<float>((v * v + u * u) * k4);
        const double nx = p.nx, ny = p.ny, nz = p.nz;
        p.nz = static_cast<float>(M[8] * nx + M[9] * ny + M[10] * nz);
        p.x = static_cast<float>(((x * M[0] + y * M[1]) + z * M[2]) + M[3]);
        p.y = static_cast<float>(((x * M[4] + y * M[5]) + z * M[6]) + M[7]);
        p.z = static_cast<float>(((x * M[8] + y * M[9]) + z * M[10]) + M[11]);
        p.nx = static_cast<float>(M[0] * nx + M[1] * ny + M[2] * nz);
        p.ny = static_cast<float>(M[4] * nx + M[5] * ny + M[6] * nz);
    }
}

Stage2Result Stage2Neighbours(const Pnf* pts, int begin, int chunk, int n, float thr2, float* tangent, float* score) {
    Stage2Result res;
    if (chunk <= 2) return res;
    float sum = 0.0f;
    int cnt = 0;
    for (int i = 0; i < chunk; ++i) {
        const int idx = begin + i;
        float sc = kScoreBase, dist = 0.0f;
        bool ok = false;
        Pnf prev, next;
        const Pnf& p = pts[i];
        if (idx == 0) {
            next = pts[1];
            if (Valid(pts[0]) && Valid(pts[1])) {
                const float d2 = Dist2(pts[1], pts[0]);
                if (d2 < thr2) { sc = d2 * kScoreBase; prev = pts[0]; ok = true; }
            }
        } else if (idx == n - 1) {
            prev = pts[i - 1];
            if (Valid(p) && Valid(pts[i - 1])) {
                const float d2 = Dist2(pts[i - 1], p);
                if (d2 < thr2) { sc = d2 * kScoreBase; next = p; ok = true; }
            }
        } else {
            prev = pts[i - 1];
            next = pts[i + 1];
            if (Valid(p)) {
                if (Valid(pts[i - 1])) {
                    const float dPrev2 = Dist2(pts[i - 1], p);
                    const float dNext2 = Dist2(pts[i + 1], p);
                    if (dPrev2 < thr2) {
                        if (dNext2 < thr2) {
                            dist = dNext2; sc = 0.0f; ok = true;
                        } else {
                            sc = dPrev2 * kScoreBase; next = p; ok = true;
                        }
                    } else if (dNext2 < thr2) {
                        sc = dNext2 * kScoreBase; prev = p; ok = true;
                    }
                } else if (Valid(pts[i + 1])) {
                    const float dNext2 = Dist2(pts[i + 1], p);
                    if (dNext2 < thr2) { sc = dNext2 * kScoreBase; prev = p; ok = true; }
                }
            }
        }
        float tx, ty, tz;
        if (ok) {
            tx = next.x - prev.x;
            ty = next.y - prev.y;
            tz = next.z - prev.z;
            const float d2 = ty * ty + tx * tx + tz * tz;
            if (0.0f < d2) {
                const float inv = 1.0f / std::sqrt(d2);
                tx *= inv; ty *= inv; tz *= inv;
            }
            sum = dist + sum;
            ++cnt;
        } else {
            tx = kNegInf; ty = 0.0f; tz = 0.0f;
        }
        tangent[3 * i] = tx;
        tangent[3 * i + 1] = ty;
        tangent[3 * i + 2] = tz;
        score[i] = sc;
    }
    res.sumDsq = sum;
    res.valid = cnt;
    return res;
}

float Stage2Reduce(const std::vector<Stage2Result>& partials, float o1c, float* outMean) {
    float s = 0.0f;
    int c = 0;
    for (const Stage2Result& r : partials) {
        s += r.sumDsq;
        c += r.valid;
    }
    const float mean = s / static_cast<float>(c);
    if (outMean) *outMean = mean;
    return (o1c * mean) * o1c;
}

void Stage3Smooth(const float* T, const float* S, int begin, int chunk, int n, float* out) {
    for (int k = 0; k < chunk; ++k) {
        const int idx = begin + k;
        float ox = T[3 * (begin + k)], oy = T[3 * (begin + k) + 1], oz = T[3 * (begin + k) + 2];
        if (idx != 0 && idx < n - 1 && T[3 * (idx - 1)] != kNegInf && T[3 * idx] != kNegInf && T[3 * (idx + 1)] != kNegInf &&
            S[idx] > -1e-9f) {
            float sx = (T[3 * idx] + T[3 * (idx - 1)]) + T[3 * (idx + 1)];
            float sy = (T[3 * idx + 1] + T[3 * (idx - 1) + 1]) + T[3 * (idx + 1) + 1];
            float sz = (T[3 * (idx - 1) + 2] + T[3 * idx + 2]) + T[3 * (idx + 1) + 2];
            const float s2 = sx * sx + sy * sy + sz * sz;
            if (0.0f < s2) {
                const float inv = 1.0f / std::sqrt(s2);
                sx *= inv; sy *= inv; sz *= inv;
            }
            ox = sx; oy = sy; oz = sz;
        }
        out[3 * k] = ox;
        out[3 * k + 1] = oy;
        out[3 * k + 2] = oz;
    }
}

}  // namespace zfo
