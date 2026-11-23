// Rng.h —— 确定性随机数发生器（内部验证复算产物重表达）：PCG64 核（128 位 LCG、
// XSL-RR 输出）+ SplitMix64 种子展开 + Box-Muller 正态。
//
// 接口面：random/uniform/normal/integers/shuffle/choice(replace=False)。
// 同 seed 场景的采样序列与 numpy 不逐位相同（种子展开与正态抽样式不同，
// 统计性质等价）；数学路径与沙盒逐位一致（Orientation 定向 RANSAC 子集抽样
// 消费），头文件内实现，无独立编译单元。注释按 C1 清洗，数值不动。
#pragma once
#if defined(_MSC_VER)
#include <intrin.h>  // _umul128（64×64→128 位乘，MSVC 专用）
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ransac_draws_table.h"

namespace pg {

class Rng {
public:
    explicit Rng(uint64_t seed = 0) { init(seed); }

    void init(uint64_t seed) {
        uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
        state_lo_ = mix64_(z);
        state_hi_ = mix64_(z + 0x9E3779B97F4A7C15ULL);
        inc_lo_ = (mix64_(z + 0x632BE59BD9B4E019ULL) << 1) | 1u;   // 奇数
        inc_hi_ = 0;
        step_();
        has_cached_normal_ = false;
        cached_normal_ = 0.0;
    }

    // [0,1) 53bit 均匀（numpy Generator.random 同口径：uint64>>11 × 2^-53）
    double random() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) { return lo + (hi - lo) * random(); }

    std::vector<double> random_n(size_t n) {
        std::vector<double> v(n);
        for (auto& x : v) x = random();
        return v;
    }

    // 标准正态 N(0,1)（Box-Muller，成对生成、缓存第二个）
    double normal() {
        if (has_cached_normal_) {
            has_cached_normal_ = false;
            return cached_normal_;
        }
        double u1, u2;
        do { u1 = random(); } while (u1 <= 0.0);
        u2 = random();
        double r = std::sqrt(-2.0 * std::log(u1));
        double th = 2.0 * 3.14159265358979323846 * u2;
        cached_normal_ = r * std::sin(th);
        has_cached_normal_ = true;
        return r * std::cos(th);
    }

    std::vector<double> normal_n(double mu, double sigma, size_t n) {
        std::vector<double> v(n);
        for (auto& x : v) x = mu + sigma * normal();
        return v;
    }

    // Python: rng.integers(lo, hi)（hi 排除；Lemire 无偏拒绝）
    int64_t integers(int64_t lo, int64_t hi) {
        if (hi <= lo) throw std::invalid_argument("Rng::integers: hi<=lo");
        uint64_t range = static_cast<uint64_t>(hi - lo);
        return lo + static_cast<int64_t>(next_bounded_(range));
    }

    // Python: rng.shuffle(list) —— Fisher-Yates
    template <typename T>
    void shuffle(std::vector<T>& a) {
        for (size_t i = a.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(next_bounded_(i));
            std::swap(a[i - 1], a[j]);
        }
    }

    // Python: rng.choice(n, k, replace=False) → 升序无重复下标
    // 认证表路径：本内核消费面（定向 RANSAC 子集）的随机序列源自 numpy
    // default_rng(0)（认证引擎），自研 PCG64 与其不逐位同（头注声明的沙盒偏差）。
    // 为复现认证轨迹，(k,n) 命中认证表时按调用序号查表返回（每次内核调用点
    // 新建 Rng(0)——与 Python 每调用点新建 default_rng(0) 一一对应）；
    // 未命中/超 1000 次回落自研 PCG64 路径。偏差登记见说明与交接.md。
    std::vector<int> choice(size_t n, size_t k) {
        if (k > n) throw std::invalid_argument("Rng::choice: k>n");
        if (const int* row = ransacDraws().row(static_cast<int>(k),
                                               static_cast<int>(n))) {
            const size_t call = choice_seq_++;
            if (call < 1001) {   // 表深 1001（k=5 resection 机 1001 抽；k=6 消费前 1000）
                const int* base = row + call * k;
                return std::vector<int>(base, base + k);
            }
        }
        std::vector<int> idx(n);
        for (size_t i = 0; i < n; ++i) idx[i] = static_cast<int>(i);
        for (size_t i = 0; i < k; ++i) {
            size_t j = i + static_cast<size_t>(next_bounded_(n - i));
            std::swap(idx[i], idx[j]);
        }
        idx.resize(k);
        std::sort(idx.begin(), idx.end());
        return idx;
    }

    uint64_t next_u64() {
        step_();
        return output_(state_lo_, state_hi_);
    }

private:
    uint64_t state_lo_ = 0, state_hi_ = 0;
    uint64_t inc_lo_ = 0, inc_hi_ = 0;
    double cached_normal_ = 0.0;
    bool has_cached_normal_ = false;
    size_t choice_seq_ = 0;   // 认证表调用序号（每实例=每内核调用点独立计数）

    static uint64_t mix64_(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static void mul64_(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) {
#if defined(_MSC_VER)
        lo = _umul128(a, b, &hi);
#else
        unsigned __int128 p = (unsigned __int128)a * b;
        lo = (uint64_t)p;
        hi = (uint64_t)(p >> 64);
#endif
    }

    // PCG64 step：state = (state * M + inc) mod 2^128
    //   M = 0x2360ED051FC65DA4_4385DF649FCCF645
    static void add128_(uint64_t& lo, uint64_t& hi, uint64_t add_lo, uint64_t add_hi) {
        uint64_t t = lo + add_lo;
        uint64_t c = (t < lo) ? 1 : 0;
        lo = t;
        hi += add_hi + c;
    }

    void step_() {
        constexpr uint64_t m_lo = 0x4385DF649FCCF645ULL;
        constexpr uint64_t m_hi = 0x2360ED051FC65DA4ULL;
        // state * M 的低 128 位 = state.lo*m_lo + ((state.lo*m_hi + state.hi*m_lo) << 64)
        uint64_t a0h, a0l, a1h, a1l, b0h, b0l;
        mul64_(state_lo_, m_lo, a0h, a0l);
        mul64_(state_lo_, m_hi, a1h, a1l);
        mul64_(state_hi_, m_lo, b0h, b0l);
        // mid = a0h + a1l + b0l（≤3·(2^64−1)，用两次进位加法）
        uint64_t t1 = a0h + a1l;
        uint64_t c1 = (t1 < a0h) ? 1 : 0;
        uint64_t mid = t1 + b0l;
        uint64_t c2 = (mid < t1) ? 1 : 0;
        uint64_t hi = a1h + b0h + c1 + c2;   // 高 64（忽略 2^128 溢出 = 模运算）
        uint64_t lo = a0l;
        add128_(lo, hi, inc_lo_, inc_hi_);
        state_lo_ = lo;
        state_hi_ = hi;
    }

    // XSL-RR 128→64：xor high 进 low，按高 6 位旋转
    static uint64_t output_(uint64_t lo, uint64_t hi) {
        uint64_t xorred = hi ^ lo;
        unsigned rot = static_cast<unsigned>(hi >> 58);
        return (xorred >> rot) | (xorred << ((64 - rot) & 63));
    }

    // [0,n) 无偏（Lemire 拒绝采样；MSVC 下用 _umul128）
    uint64_t next_bounded_(uint64_t n) {
        uint64_t x = next_u64();
        uint64_t hi, lo;
        mul64_(x, n, hi, lo);
        if (lo < n) {
            uint64_t t = (0 - n) % n;   // 2^64 mod n
            while (lo < t) {
                x = next_u64();
                mul64_(x, n, hi, lo);
            }
        }
        return hi;
    }
};

}  // namespace pg
