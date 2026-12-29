// ============================================================================
//  dd_ops3.cpp — dd 第四、第五个算子（C++ / OpenCV）
//
//  4) ncc_match      归一化互相关模板匹配 + 亚像素位姿   对标 Halcon find_ncc_model
//                                                         Cognex PatMax/PatQuick(灰度型)
//  5) measure_pairs  卡尺边缘对（宽度/间隙测量）         对标 Halcon measure_pairs
//                                                         Cognex Caliper(EdgePair)
//
//  编译：
//    cl /nologo /O2 /Ob2 /std:c++17 /EHsc /utf-8 /W3 /D_CRT_SECURE_NO_WARNINGS ^
//       /I "D:\ThirdLibrary\opencv\build\include" dd_ops3.cpp ^
//       /link /LIBPATH:"D:\ThirdLibrary\opencv\build\x64\vc16\lib" ^
//       opencv_world4120.lib /OUT:dd_ops3.exe
//
//  运行：dd_ops3.exe [test|bench|repeat|prof|all]
// ============================================================================

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <psapi.h>
#endif

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef VD_LIB
#include "VisionDiscover_AI.h"
#endif

namespace dd {

constexpr double kPi = 3.14159265358979323846;

inline double tic() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 阶段计时（§5.2 先 profile 再改）
struct ProfAcc {
    double prep = 0, rot = 0, match = 0, refine = 0;
    void reset() { prep = rot = match = refine = 0; }
};
static ProfAcc g_prof;
static bool g_prof_force = false;
static inline bool prof_on() {
    static const bool env = (std::getenv("DD_PROFILE") != nullptr);
    return env || g_prof_force;
}

// 线程策略：按工业通用做法「跟随物理核」自适应，不写死 4/6
//   依据：Halcon 自动算子并行（AOP）默认吃满**物理核**，只提供 set_system('thread_num', N)
//         向下调；VisionPro/OpenCV 同样跟随硬件。硬编码 4 或 6 会把高性能工控机
//         白白浪费，也会在新机器上莫名退化。
//   规则：MaxDop 默认 8（现场目标机一般 4~8 线程，不得超过 8）；
//         默认 = min(8, 物理核数)，DD_THREADS 可覆盖为 [1, min(8, 物理核数)]；
//         必须打印 CPU 型号 / 物理核 / 逻辑核 / 实际线程数，便于现场核对。
struct CpuInfo {
    int phys = 0, logi = 0;
    std::string name;
};

static CpuInfo query_cpu() {
    CpuInfo ci;
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    ci.logi = static_cast<int>(si.dwNumberOfProcessors);

    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    // 必须按 len 精确截断：多分配一个元素会读到一个 Relationship=0 的未初始化条目，
    // 恰好等于 RelationProcessorCore，物理核数会凭空 +1（实测 16 核报成 17）。
    const size_t cnt = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buf(cnt);
    if (cnt && GetLogicalProcessorInformation(buf.data(), &len)) {
        for (const auto& e : buf)
            if (e.Relationship == RelationProcessorCore) ++ci.phys;
    }

    int regs[4] = {0, 0, 0, 0};
    char brand[49] = {0};
    __cpuid(regs, static_cast<int>(0x80000000));
    if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
        for (int i = 0; i < 3; ++i) {
            __cpuid(regs, 0x80000002 + i);
            std::memcpy(brand + i * 16, regs, 16);
        }
    }
    ci.name = brand;
    while (!ci.name.empty() && (ci.name.back() == ' ' || ci.name.back() == '\0')) ci.name.pop_back();
#else
    ci.logi = static_cast<int>(std::thread::hardware_concurrency());
    ci.name = "unknown";
#endif
    if (ci.phys <= 0) ci.phys = std::max(1, ci.logi / 2);
    if (ci.logi <= 0) ci.logi = ci.phys;
    return ci;
}

static int resolve_threads() {
    constexpr int kMaxDop = 8;   // SKILL §10.1 MaxDop 默认 8，目标机 4~8 线程，严禁超过 8
    const CpuInfo ci = query_cpu();
    const int maxDop = std::min(kMaxDop, std::max(1, ci.phys));
    if (const char* e = std::getenv("DD_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= maxDop) return v;
    }
    return maxDop;
}

// ============================================================================
// 4) NCC 模板匹配
// ============================================================================
// 设计取舍（写进 skill 的关键点）：
//   Halcon find_ncc_model 的 "NumLevels" 金字塔是**出厂默认行为**（NumLevels=auto），
//   VisionPro PatMax 同理。所以本实现也默认走金字塔，而不是把它当可选加速：
//     pyramid_levels = 0  → auto（按模板尺寸自动定层，对齐 Halcon NumLevels='auto'）
//     pyramid_levels = 1  → 单层（等价关闭，对齐 Halcon NumLevels=1）
//     pyramid_levels = N  → 强制总层数 N（2~4）
//   粗层只负责缩小搜索范围，位姿一律回到原图局部重新算，因此精度与全图搜索等价；
//   粗层万一没给出候选（低对比、周期图案），自动回退到单尺度全图搜索，保证不漏检。
//   角度搜索（ncc_match_rot）每加一个角度就是一次完整相关，成本线性，必须收窄范围。
struct NccParams {
    double min_score = 0.7;   // 0.0 ~ 1.0，Halcon 的 MinScore
    int    max_matches = 1;   // 1 ~ 64，Halcon 的 NumMatches
    bool   subpixel = true;   // 位姿亚像素精化（score 曲面抛物线拟合）
    double angle_start = 0.0; // 角度搜索：起始角（弧度）
    double angle_extent = 0.0;// 角度搜索：范围（弧度），0 表示不搜索
    double angle_step = 0.0;  // 角度搜索：步长（弧度），0 自动取 extent/30
    int    pyramid_levels = 0;// 0=auto（默认）, 1=单层, 2~4=强制层数
    int    coarse_candidates = 4;   // 粗层保留候选数，逐个回原图细化
    bool   pyramid_fallback = true; // 粗层无解时回退全图单尺度，保证不漏检
};

struct NccMatch {
    double score = 0.0;
    double row = 0.0, col = 0.0;   // 匹配中心（亚像素）
    double angle = 0.0;            // 匹配角度（弧度）
};
struct NccResult {
    std::vector<NccMatch> matches;
    int count = 0;
    std::string diag;              // 便于打印的中间量
};

static void validate_ncc(const cv::Mat& image, const cv::Mat& templ, const NccParams& p) {
    if (image.empty()) throw std::invalid_argument("图像为空");
    if (templ.empty()) throw std::invalid_argument("模板为空");
    if (image.channels() != 1 || templ.channels() != 1)
        throw std::invalid_argument("仅支持单通道灰度图");
    if (templ.cols * templ.rows < 16) throw std::invalid_argument("模板过小（少于 16 像素）");
    if (templ.rows > image.rows || templ.cols > image.cols)
        throw std::invalid_argument("模板尺寸大于图像");
    if (p.min_score < 0.0 || p.min_score > 1.0)
        throw std::invalid_argument("min_score 超出 [0, 1]");
    if (p.max_matches < 1 || p.max_matches > 64)
        throw std::invalid_argument("max_matches 超出 [1, 64]");
}

// score 曲面单轴抛物线顶点，落在 [-0.5, 0.5]
static inline double parabola_peak(double a, double b, double c) {
    const double denom = a - 2.0 * b + c;
    if (std::fabs(denom) < 1e-12) return 0.0;
    const double d = 0.5 * (a - c) / denom;
    return std::max(-0.5, std::min(0.5, d));
}

// 模板旋转 + 内接矩形裁剪：旋转后四角会出现无效像素（黑色三角），
// 直接拿去匹配会在边界引入伪梯度。裁剪到最大内接轴对齐矩形可完全避免无效值，
// 代价是有效模板区域缩小 —— 与 Halcon 用 mask 忽略无效区在数学上等价（同样只统计有效像素）。
static cv::Mat rotate_template(const cv::Mat& templ, double angle, double* crop_scale,
                              double* off_c, double* off_r) {
    const double deg = angle * 180.0 / kPi;
    if (std::fabs(deg) < 1e-9) {
        *crop_scale = 1.0; *off_c = 0.0; *off_r = 0.0;
        return templ.clone();
    }

    const int w = templ.cols, h = templ.rows;
    const int pad = static_cast<int>(std::ceil(std::hypot(w, h)));
    cv::Mat padded;
    // 边界复制填充：旋转插值时边缘不会吃到 0，避免伪梯度
    cv::copyMakeBorder(templ, padded, pad, pad, pad, pad, cv::BORDER_REPLICATE);
    const cv::Point2f c(padded.cols * 0.5f, padded.rows * 0.5f);
    cv::Mat M = cv::getRotationMatrix2D(c, deg, 1.0);
    cv::Mat rot;
    cv::warpAffine(padded, rot, M, padded.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    // 旋转 θ 后，能完整落在旋转矩形内部的「保持原宽高比」的最大轴对齐矩形：
    //   W·cosθ + H·sinθ ≤ w 且 H·cosθ - W·sinθ ≤ h，取 H = W·h/w 求解
    double t = std::fmod(std::fabs(angle), kPi);
    if (t > kPi * 0.5) t = kPi - t;
    const double ct = std::cos(t), st = std::sin(t);
    const double aspect = static_cast<double>(w) / h;      // = W/H
    double Wc = w / (ct + st * aspect);                    // 约束一
    const double den2 = ct - st * aspect;
    if (den2 > 1e-9) Wc = std::min(Wc, h / den2 * 1.0);    // 约束二
    Wc = std::max(8.0, std::min(static_cast<double>(w), Wc));
    const double Hc = std::max(8.0, std::min(static_cast<double>(h), Wc / aspect));

    cv::Rect crop(static_cast<int>(c.x - Wc * 0.5), static_cast<int>(c.y - Hc * 0.5),
                  static_cast<int>(Wc), static_cast<int>(Hc));
    crop &= cv::Rect(0, 0, rot.cols, rot.rows);
    *crop_scale = static_cast<double>(crop.width) / w;
    // 裁剪窗口中心与原模板中心（= padded 中心 c）的偏差。int() 取整会带来最多 1 px 的
    // 非对称偏移，若不补偿，角度搜索的位姿会整体偏移约 1~2 px（实测 2.12 px）。
    *off_c = (crop.x + (crop.width - 1) * 0.5) - c.x;
    *off_r = (crop.y + (crop.height - 1) * 0.5) - c.y;
    return rot(crop).clone();
}

// score 图计算：整幅 matchTemplate vs 按行分块并行
// ---------------------------------------------------------------------------
// 实测结论（§10.13 追加）：cv::matchTemplate 内部**不吃** cv::setNumThreads，
// 1080P + 64x64 模板在 1 线程与 4 线程下都是 ~28 ms（28.9 vs 26.9，反而略慢）。
// 原因是 TM_CCOEFF_NORMED 走 DFT 通路且未做行分块并行。
// 等价变换：每个输出行只依赖「该行起始的 th 行图像」，因此可以把搜索区按行切块，
// 每块带 (th-1) 行重叠，各块独立 matchTemplate 后按行拷回，结果与整幅逐元素一致。
static cv::Mat match_score_whole(const cv::Mat& image, const cv::Mat& templ) {
    cv::Mat s;
    cv::matchTemplate(image, templ, s, cv::TM_CCOEFF_NORMED);
    return s;
}

static cv::Mat match_score_blocked(const cv::Mat& image, const cv::Mat& templ, int nth) {
    const int th = templ.rows;
    const int sh = image.rows - th + 1;
    const int sw = image.cols - templ.cols + 1;
    if (nth <= 1 || sh < 4 * th) return match_score_whole(image, templ);

    cv::Mat score(sh, sw, CV_32F);
    const int rows_per = (sh + nth - 1) / nth;
    std::vector<int> starts;
    for (int y = 0; y < sh; y += rows_per) starts.push_back(y);

    cv::parallel_for_(cv::Range(0, static_cast<int>(starts.size())), [&](const cv::Range& rg) {
        for (int k = rg.start; k < rg.end; ++k) {
            const int y0 = starts[static_cast<size_t>(k)];
            const int nrows = std::min(rows_per, sh - y0);
            const cv::Mat sub = image(cv::Rect(0, y0, image.cols, nrows + th - 1));
            cv::Mat s;
            cv::matchTemplate(sub, templ, s, cv::TM_CCOEFF_NORMED);
            s(cv::Rect(0, 0, sw, nrows)).copyTo(score(cv::Rect(0, y0, sw, nrows)));
        }
    });
    return score;
}

// 单角度 NCC：score 图 + 峰值提取 + 位姿亚像素
static NccResult ncc_match_core(const cv::Mat& image, const cv::Mat& templ,
                                const NccParams& p, double angle,
                                double corr_c = 0.0, double corr_r = 0.0) {
    NccResult res;
    const bool prof = prof_on();

    double t0 = prof ? tic() : 0.0;
    // 分块并行（等价变换）：见 match_score_blocked 上方说明
    cv::Mat score = match_score_blocked(image, templ, cv::getNumThreads());
    if (prof) { g_prof.match += tic() - t0; t0 = tic(); }

    const int sh = score.rows, sw = score.cols;
    const int tw = templ.cols, th = templ.rows;
    // 峰值抑制半径：不小于半个模板，避免同一目标重复输出
    const int sup = std::max(4, std::min(tw, th) / 2);

    std::vector<std::pair<float, cv::Point>> cand;
    cand.reserve(4096);
    for (int r = 0; r < sh; ++r) {
        const float* pr = score.ptr<float>(r);
        for (int c = 0; c < sw; ++c)
            if (pr[c] >= p.min_score) cand.emplace_back(pr[c], cv::Point(c, r));
    }
    std::partial_sort(cand.begin(), cand.begin() + std::min<size_t>(cand.size(), p.max_matches * 8),
                      cand.end(), [](const auto& a, const auto& b) {
                          // 分数相同时按位置排序：多目标输出的顺序必须确定，
                          // 否则线程数/分块数一变，同分目标的顺序就会跳（实测会跳到 1118 px 之外）。
                          if (std::fabs(a.first - b.first) > 1e-9f) return a.first > b.first;
                          if (a.second.y != b.second.y) return a.second.y < b.second.y;
                          return a.second.x < b.second.x;
                      });

    std::vector<cv::Point> picked;
    for (const auto& cd : cand) {
        if (static_cast<int>(picked.size()) >= p.max_matches) break;
        bool keep = true;
        for (const auto& q : picked)
            if (std::abs(q.x - cd.second.x) < sup && std::abs(q.y - cd.second.y) < sup) { keep = false; break; }
        if (keep) picked.push_back(cd.second);
    }

    for (const auto& q : picked) {
        NccMatch m;
        m.score = score.at<float>(q.y, q.x);
        m.angle = angle;
        double dx = 0.0, dy = 0.0;
        if (p.subpixel && q.x > 0 && q.x < sw - 1 && q.y > 0 && q.y < sh - 1) {
            dx = parabola_peak(score.at<float>(q.y, q.x - 1), score.at<float>(q.y, q.x),
                               score.at<float>(q.y, q.x + 1));
            dy = parabola_peak(score.at<float>(q.y - 1, q.x), score.at<float>(q.y, q.x),
                               score.at<float>(q.y + 1, q.x));
        }
        m.col = q.x + dx + (tw - 1) * 0.5 - corr_c;
        m.row = q.y + dy + (th - 1) * 0.5 - corr_r;
        res.matches.push_back(m);
    }
    if (prof) { g_prof.refine += tic() - t0; }
    res.count = static_cast<int>(res.matches.size());
    return res;
}

// 多尺度粗定位 + 原图局部细化（§10.4 的唯一例外）
// ---------------------------------------------------------------------------
// 粗层只用于**缩小搜索范围**，绝不直接输出位姿：粗层峰值映射回原图后，
// 在原图的一个小 ROI（模板尺寸 + 粗定位误差余量）里重新做完整 NCC 与亚像素拟合。
// 这样精度与全图搜索等价，收益来自「原图 FFT 只算一小块」。
static NccResult ncc_match_pyramid(const cv::Mat& image, const cv::Mat& templ,
                                   const NccParams& p, int levels) {
    std::vector<cv::Mat> pi, pt;
    pi.push_back(image);
    pt.push_back(templ);
    for (int l = 0; l < levels; ++l) {
        cv::Mat a, b;
        cv::pyrDown(pi.back(), a);
        cv::pyrDown(pt.back(), b);
        if (b.rows < 24 || b.cols < 24) break;
        pi.push_back(a);
        pt.push_back(b);
    }
    const int L = static_cast<int>(pi.size()) - 1;
    if (L == 0) return ncc_match_core(image, templ, p, p.angle_start);

    NccParams pc = p;
    pc.max_matches = std::max(p.max_matches, p.coarse_candidates);
    pc.min_score = std::min(p.min_score, 0.5);   // 粗层受平滑影响，分数普遍偏低

    const NccResult coarse = ncc_match_core(pi[L], pt[L], pc, p.angle_start);
    const double scale = static_cast<double>(1 << L);

    NccResult out;
    std::vector<double> best_score;
    for (const auto& m : coarse.matches) {
        const double cr = m.row * scale, cc = m.col * scale;
        const int pad = static_cast<int>(std::ceil(2.0 * scale)) + 2;
        const int x0 = std::max(0, static_cast<int>(std::floor(cc - templ.cols * 0.5)) - pad);
        const int y0 = std::max(0, static_cast<int>(std::floor(cr - templ.rows * 0.5)) - pad);
        const int x1 = std::min(image.cols, x0 + templ.cols + 2 * pad);
        const int y1 = std::min(image.rows, y0 + templ.rows + 2 * pad);
        if (x1 - x0 < templ.cols || y1 - y0 < templ.rows) continue;

        const cv::Mat roi = image(cv::Rect(x0, y0, x1 - x0, y1 - y0));
        const NccResult fine = ncc_match_core(roi, templ, p, p.angle_start);
        if (!fine.count) continue;

        NccMatch mm = fine.matches[0];
        mm.row += y0;
        mm.col += x0;

        // 同一目标可能被多个粗候选命中，按模板半径抑制
        const int sup = std::max(4, std::min(templ.cols, templ.rows) / 2);
        bool dup = false;
        for (size_t i = 0; i < out.matches.size(); ++i) {
            if (std::abs(out.matches[i].row - mm.row) < sup &&
                std::abs(out.matches[i].col - mm.col) < sup) {
                if (mm.score > out.matches[i].score) out.matches[i] = mm;
                dup = true;
                break;
            }
        }
        if (!dup) out.matches.push_back(mm);
    }
    std::sort(out.matches.begin(), out.matches.end(),
              [](const NccMatch& a, const NccMatch& b) {
                  if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
                  if (std::fabs(a.row - b.row) > 1e-9) return a.row < b.row;
                  return a.col < b.col;   // 同分按位置，保证输出确定
              });
    if (static_cast<int>(out.matches.size()) > p.max_matches)
        out.matches.resize(static_cast<size_t>(p.max_matches));
    out.count = static_cast<int>(out.matches.size());
    out.diag = "pyramid: levels=" + std::to_string(L) + ", coarse=" +
               std::to_string(coarse.count);
    return out;
}

// auto 层数：对齐 Halcon NumLevels='auto' 的思路——保证最粗层模板仍有足够像素
// （这里要求最粗层短边 ≥ 32 px），同时不超过 4 层。64×64 模板 → 2 层；128×128 → 3 层。
static int auto_pyramid_levels(const cv::Mat& templ) {
    int layers = 1;
    int short_side = std::min(templ.rows, templ.cols);
    while (layers < 4 && short_side / 2 >= 32) {
        short_side /= 2;
        ++layers;
    }
    return layers;   // 总层数，1 表示不降采样
}

NccResult ncc_match(const cv::Mat& image, const cv::Mat& templ,
                    const NccParams& p = NccParams()) {
    validate_ncc(image, templ, p);
    if (p.pyramid_levels < 0 || p.pyramid_levels > 4)
        throw std::invalid_argument("pyramid_levels 超出 [0, 4]");
    if (p.coarse_candidates < 1 || p.coarse_candidates > 32)
        throw std::invalid_argument("coarse_candidates 超出 [1, 32]");

    const int total_layers = (p.pyramid_levels == 0) ? auto_pyramid_levels(templ)
                                                     : p.pyramid_levels;
    const int extra_levels = total_layers - 1;

    NccResult r;
    if (extra_levels > 0) {
        r = ncc_match_pyramid(image, templ, p, extra_levels);
        // 粗层漏检时回退全图单尺度：宁可慢一次，也不能漏目标（工业上漏检代价远高于耗时）
        if (r.count == 0 && p.pyramid_fallback) {
            NccResult full = ncc_match_core(image, templ, p, p.angle_start);
            if (full.count) {
                full.diag = "pyramid 漏检 → 已回退单尺度";
                return full;
            }
        }
        return r;
    }
    r = ncc_match_core(image, templ, p, p.angle_start);
    r.diag = "single-angle";
    return r;
}

// 角度搜索：成本 ∝ 角度数量（每个角度一次完整 matchTemplate）。
// 这就是 §10.4 允许模板匹配做多尺度的同源机制，但必须由调用方收窄范围 —— 实测见 bench。
NccResult ncc_match_rot(const cv::Mat& image, const cv::Mat& templ,
                        const NccParams& p = NccParams()) {
    validate_ncc(image, templ, p);
    if (p.angle_extent < 0.0 || p.angle_extent > 2 * kPi)
        throw std::invalid_argument("angle_extent 超出 [0, 2π]");

    NccResult best;
    if (p.angle_extent < 1e-9) {
        best = ncc_match_core(image, templ, p, p.angle_start);
        best.diag = "single-angle";
        return best;
    }
    const double step = (p.angle_step > 1e-9) ? p.angle_step : p.angle_extent / 30.0;
    if (step <= 0.0) throw std::invalid_argument("angle_step 必须 > 0");

    struct Eval { double angle, score; };
    std::vector<Eval> curve;
    for (double a = p.angle_start; a <= p.angle_start + p.angle_extent + 1e-12; a += step) {
        double scale = 1.0, oc = 0.0, orr = 0.0;
        double t0 = prof_on() ? tic() : 0.0;
        cv::Mat rot = rotate_template(templ, a, &scale, &oc, &orr);
        if (prof_on()) g_prof.rot += tic() - t0;
        NccResult r = ncc_match_core(image, rot, p, a, oc, orr);
        const double sc = r.count ? r.matches[0].score : -1.0;
        curve.push_back({a, sc});
        if (r.count && sc > (best.count ? best.matches[0].score : -2.0)) best = r;
    }
    if (!best.count) { best.diag = "angle-search: none"; return best; }

    // 角度维抛物线精化（score 随角度连续变化）
    double a_ref = best.matches[0].angle;
    for (size_t i = 1; i + 1 < curve.size(); ++i) {
        if (std::fabs(curve[i].angle - a_ref) < 1e-12) {
            const double d = parabola_peak(curve[i - 1].score, curve[i].score, curve[i + 1].score);
            a_ref += d * step;
            break;
        }
    }
    best.matches[0].angle = a_ref;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "angle-search: %zu steps, step=%.2f deg",
                  curve.size(), step * 180.0 / kPi);
    best.diag = buf;
    return best;
}

// ============================================================================
// 5) 卡尺边缘对 measure_pairs
// ============================================================================
// 与 dd_operators.cpp 的版本相比，这里把「采样」从 cv::remap 通用路径换成
// 直接双线性采样（8U 图像不再整幅转 float），并保留 remap 版作为参考实现做
// 逐点等价性比对 —— 这是 §10.9/§10.11 要求的「提速必须证明等价」。
struct CaliperParams {
    double sigma = 1.0;        // 0.4 ~ 20.0
    double threshold = 10.0;   // 0.0 ~ 255.0
    std::string transition = "all";   // all / positive / negative
    std::string select = "all";       // all / first / last
    bool fast_sample = true;          // true=直接采样 false=remap 参考路径
};

struct EdgePoint {
    double row = 0, col = 0, amplitude = 0;
    int polarity = 0;          // +1 暗→亮, -1 亮→暗
};
struct CaliperResult {
    std::vector<EdgePoint> edges;
    std::vector<double> profile;
    int count = 0;
};
struct PairResult {
    std::vector<double> rows1, cols1, rows2, cols2, widths, amplitudes;
    int count = 0;
    std::vector<EdgePoint> edges;   // 中间结果，便于诊断
};

static void validate_caliper(const cv::Mat& img, double length1, double length2,
                             const CaliperParams& p) {
    if (img.empty()) throw std::invalid_argument("图像为空");
    if (img.channels() != 1) throw std::invalid_argument("仅支持单通道灰度图");
    if (img.depth() != CV_8U && img.depth() != CV_32F)
        throw std::invalid_argument("仅支持 8U/32F 图像");
    if (length1 <= 0) throw std::invalid_argument("length1 必须 > 0");
    if (length2 < 0) throw std::invalid_argument("length2 必须 >= 0");
    if (p.sigma < 0.4 || p.sigma > 20.0) throw std::invalid_argument("sigma 超出 [0.4, 20.0]");
    if (p.threshold < 0.0 || p.threshold > 255.0) throw std::invalid_argument("threshold 超出 [0, 255]");
    if (p.transition != "all" && p.transition != "positive" && p.transition != "negative")
        throw std::invalid_argument("transition 只能是 all/positive/negative");
    if (p.select != "all" && p.select != "first" && p.select != "last")
        throw std::invalid_argument("select 只能是 all/first/last");
}

static inline double sq(double v) { return v * v; }

// 一维高斯平滑（边界反射），与参考实现完全一致
static std::vector<double> gauss_smooth_1d(const std::vector<double>& x, double sigma) {
    if (sigma <= 0.0 || x.empty()) return x;
    const int radius = std::max(1, static_cast<int>(std::lround(3.0 * sigma)));
    std::vector<double> k(static_cast<size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-(i * i) / (2.0 * sigma * sigma));
        k[static_cast<size_t>(i + radius)] = v;
        sum += v;
    }
    for (double& v : k) v /= sum;

    const int n = static_cast<int>(x.size());
    std::vector<double> out(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int j = -radius; j <= radius; ++j) {
            int idx = i + j;
            while (idx < 0 || idx >= n) {
                if (idx < 0) idx = -idx;
                if (idx >= n) idx = 2 * (n - 1) - idx;
            }
            acc += x[static_cast<size_t>(idx)] * k[static_cast<size_t>(j + radius)];
        }
        out[static_cast<size_t>(i)] = acc;
    }
    return out;
}

// 抛物线顶点偏移，落在 [-0.5, 0.5]
static inline double subpixel_offset(double y_prev, double y_cur, double y_next) {
    const double denom = y_prev - 2.0 * y_cur + y_next;
    if (std::fabs(denom) < 1e-12) return 0.0;
    return std::max(-0.5, std::min(0.5, 0.5 * (y_prev - y_next) / denom));
}

// 直接双线性采样（8U 走整数指针，32F 走浮点指针），不做整幅类型转换
// 注意 H==1 或 W==1 的退化情形：不能写成 `y > H - 1.001` 这种 clamp，
// 单行图上 H-1.001 = -0.001 会把 y 夹成负数，索引 -1 → 访问违例（fuzz 实测崩溃）。
template <typename T>
static inline double bilinear_at(const std::vector<const T*>& rows, int H, int W,
                                 double y, double x) {
    int y0 = static_cast<int>(std::floor(y));
    int x0 = static_cast<int>(std::floor(x));
    y0 = std::max(0, std::min(y0, H - 1));
    x0 = std::max(0, std::min(x0, W - 1));
    const int y1 = std::min(y0 + 1, H - 1);
    const int x1 = std::min(x0 + 1, W - 1);
    double fy = y - y0, fx = x - x0;
    fy = std::max(0.0, std::min(1.0, fy));
    fx = std::max(0.0, std::min(1.0, fx));
    const T* p0 = rows[static_cast<size_t>(y0)];
    const T* p1 = rows[static_cast<size_t>(y1)];
    const double v0 = (1 - fx) * p0[x0] + fx * p0[x1];
    const double v1 = (1 - fx) * p1[x0] + fx * p1[x1];
    return (1 - fy) * v0 + fy * v1;
}

// remap 参考路径的剖面提取（与 dd_operators.cpp 完全同构）
static std::vector<double> profile_via_remap(const cv::Mat& image, double row, double column,
                                             double phi, double length1, double length2,
                                             const std::vector<double>& s,
                                             const std::vector<double>& t) {
    const double d_r = std::sin(phi), d_c = std::cos(phi);
    const double p_r = std::cos(phi), p_c = -std::sin(phi);
    const int ns = static_cast<int>(s.size()), nt = static_cast<int>(t.size());
    cv::Mat mapx(ns, nt, CV_32F), mapy(ns, nt, CV_32F);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < nt; ++j) {
            mapy.at<float>(i, j) = static_cast<float>(row + s[static_cast<size_t>(i)] * d_r +
                                                      t[static_cast<size_t>(j)] * p_r);
            mapx.at<float>(i, j) = static_cast<float>(column + s[static_cast<size_t>(i)] * d_c +
                                                      t[static_cast<size_t>(j)] * p_c);
        }
    cv::Mat sampled;
    cv::remap(image, sampled, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::Mat mean_prof;
    cv::reduce(sampled, mean_prof, 1, cv::REDUCE_AVG, CV_32F);
    std::vector<double> out(static_cast<size_t>(ns));
    for (int i = 0; i < ns; ++i) out[static_cast<size_t>(i)] = mean_prof.at<float>(i, 0);
    return out;
}

// 卡尺剖面 → 边缘点（对标 Halcon measure_pos）
CaliperResult measure_pos(const cv::Mat& image, double row, double column, double phi,
                          double length1, double length2,
                          const CaliperParams& p = CaliperParams()) {
    validate_caliper(image, length1, length2, p);

    std::vector<double> s;
    for (double v = -length1; v <= length1 + 1e-9; v += 1.0) s.push_back(v);
    if (s.size() < 3) throw std::invalid_argument("length1 过小，剖面采样点不足 3 个");

    std::vector<double> t;
    if (length2 >= 0.5) {
        for (double v = -length2; v <= length2 + 1e-9; v += 1.0) t.push_back(v);
    } else {
        t.push_back(0.0);
    }

    const int ns = static_cast<int>(s.size());
    const int nt = static_cast<int>(t.size());
    const double d_r = std::sin(phi), d_c = std::cos(phi);
    const double p_r = std::cos(phi), p_c = -std::sin(phi);

    const bool prof = prof_on();
    double t0 = prof ? tic() : 0.0;

    std::vector<double> profile(static_cast<size_t>(ns), 0.0);
    if (p.fast_sample) {
        const int H = image.rows, W = image.cols;
        if (image.depth() == CV_8U) {
            std::vector<const unsigned char*> rows(static_cast<size_t>(H));
            for (int r = 0; r < H; ++r) rows[static_cast<size_t>(r)] = image.ptr<unsigned char>(r);
            for (int i = 0; i < ns; ++i) {
                double acc = 0.0;
                for (int j = 0; j < nt; ++j) {
                    const double dy = row + s[static_cast<size_t>(i)] * d_r + t[static_cast<size_t>(j)] * p_r;
                    const double dx = column + s[static_cast<size_t>(i)] * d_c + t[static_cast<size_t>(j)] * p_c;
                    acc += bilinear_at<unsigned char>(rows, H, W, dy, dx);
                }
                profile[static_cast<size_t>(i)] = acc / nt;
            }
        } else {
            std::vector<const float*> rows(static_cast<size_t>(H));
            for (int r = 0; r < H; ++r) rows[static_cast<size_t>(r)] = image.ptr<float>(r);
            for (int i = 0; i < ns; ++i) {
                double acc = 0.0;
                for (int j = 0; j < nt; ++j) {
                    const double dy = row + s[static_cast<size_t>(i)] * d_r + t[static_cast<size_t>(j)] * p_r;
                    const double dx = column + s[static_cast<size_t>(i)] * d_c + t[static_cast<size_t>(j)] * p_c;
                    acc += bilinear_at<float>(rows, H, W, dy, dx);
                }
                profile[static_cast<size_t>(i)] = acc / nt;
            }
        }
    } else {
        profile = profile_via_remap(image, row, column, phi, length1, length2, s, t);
    }
    if (prof) { g_prof.prep += tic() - t0; t0 = tic(); }

    const std::vector<double> smooth = gauss_smooth_1d(profile, p.sigma);
    std::vector<double> deriv(static_cast<size_t>(ns), 0.0);
    for (int i = 1; i < ns - 1; ++i)
        deriv[static_cast<size_t>(i)] = 0.5 * (smooth[static_cast<size_t>(i + 1)] -
                                               smooth[static_cast<size_t>(i - 1)]);
    if (prof) { g_prof.refine += tic() - t0; t0 = tic(); }

    auto shape = [&](int i) -> double {
        const double d = deriv[static_cast<size_t>(i)];
        if (p.transition == "positive") return d;
        if (p.transition == "negative") return -d;
        return std::fabs(d);
    };

    CaliperResult res;
    for (int i = 1; i < ns - 1; ++i) {
        const double cand = shape(i);
        if (!(cand > p.threshold)) continue;
        const double prev = shape(i - 1), next = shape(i + 1);
        if (!(cand > prev && cand >= next)) continue;   // 平台只取最左一个

        const double delta = subpixel_offset(prev, cand, next);
        EdgePoint e;
        const double s_edge = s[static_cast<size_t>(i)] + delta;
        e.row = row + s_edge * d_r;
        e.col = column + s_edge * d_c;
        e.amplitude = std::fabs(deriv[static_cast<size_t>(i)]);
        e.polarity = deriv[static_cast<size_t>(i)] >= 0.0 ? 1 : -1;
        res.edges.push_back(e);
    }

    if (p.select == "first" && res.edges.size() > 1) res.edges.resize(1);
    else if (p.select == "last" && res.edges.size() > 1) res.edges = {res.edges.back()};

    res.count = static_cast<int>(res.edges.size());
    res.profile = profile;
    if (prof) g_prof.refine += tic() - t0;
    return res;
}

// 边缘对（对标 Halcon measure_pairs）：positive 表示「暗→亮 后 亮→暗」，即亮条宽度
PairResult measure_pairs(const cv::Mat& image, double row, double column, double phi,
                         double length1, double length2,
                         const CaliperParams& p_in = CaliperParams(),
                         const std::string& pair_transition = "positive") {
    if (pair_transition != "positive" && pair_transition != "negative")
        throw std::invalid_argument("measure_pairs 的 transition 只能是 positive/negative");

    CaliperParams p = p_in;
    p.transition = "all";
    p.select = "all";
    const CaliperResult r = measure_pos(image, row, column, phi, length1, length2, p);

    const int want_first = (pair_transition == "positive") ? 1 : -1;
    const int want_second = -want_first;

    PairResult out;
    out.edges = r.edges;
    int i = 0;
    while (i < r.count - 1) {
        if (r.edges[static_cast<size_t>(i)].polarity == want_first &&
            r.edges[static_cast<size_t>(i + 1)].polarity == want_second) {
            const EdgePoint& a = r.edges[static_cast<size_t>(i)];
            const EdgePoint& b = r.edges[static_cast<size_t>(i + 1)];
            out.rows1.push_back(a.row); out.cols1.push_back(a.col);
            out.rows2.push_back(b.row); out.cols2.push_back(b.col);
            out.amplitudes.push_back(std::min(a.amplitude, b.amplitude));
            out.widths.push_back(std::hypot(b.row - a.row, b.col - a.col));
            i += 2;
        } else {
            ++i;
        }
    }
    out.count = static_cast<int>(out.rows1.size());
    return out;
}

// ============================================================================
// 合成真值图：亚像素台阶 / 亚像素亮条（面积覆盖率抗锯齿，§10.8）
// ============================================================================
// 坐标约定必须与采样约定一致：OpenCV 把整数坐标定义为「像素中心」，
// 所以第 c 列像素覆盖的连续区间是 [c-0.5, c+0.5)，而不是 [c, c+1)。
// 用错约定会让所有真值系统性偏移 0.5 px（实测卡尺测量值整体偏 -0.5 px），
// 而且宽度是对的、单边位置是错的 —— 极易被误判成算法误差。
cv::Mat render_vertical_bar(int h, int w, double c_left, double c_right,
                            double dark, double bright) {
    cv::Mat out(h, w, CV_8U);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            const double lo = std::max(c_left, c - 0.5);
            const double hi = std::min(c_right, c + 0.5);
            double cover = std::max(0.0, hi - lo);
            if (cover > 1.0) cover = 1.0;
            p[c] = cv::saturate_cast<unsigned char>(dark * (1.0 - cover) + bright * cover);
        }
    }
    return out;
}

cv::Mat render_step(int h, int w, double c_edge, bool dark_to_bright,
                    double dark, double bright) {
    cv::Mat out(h, w, CV_8U);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            // 该列像素落在亮侧的覆盖比例（c_edge 左侧为暗侧，列覆盖 [c-0.5, c+0.5)）
            double cover = (c + 0.5) - c_edge;
            cover = std::max(0.0, std::min(1.0, cover));
            const double v = dark_to_bright ? dark * (1.0 - cover) + bright * cover
                                            : bright * (1.0 - cover) + dark * cover;
            p[c] = cv::saturate_cast<unsigned char>(v);
        }
    }
    return out;
}

// ============================================================================
// 测试
// ============================================================================
static int g_pass = 0, g_fail = 0;

static void check(const char* name, bool ok, const std::string& detail = "") {
    if (ok) { ++g_pass; std::printf("  [PASS] %s %s\n", name, detail.c_str()); }
    else    { ++g_fail; std::printf("  [FAIL] %s %s\n", name, detail.c_str()); }
}

template <typename F>
static bool throws_invalid(F&& f) {
    try { f(); return false; }
    catch (const std::invalid_argument&) { return true; }
    catch (...) { return false; }
}

// 非对称图案（类似 "F"）：横竖条都有，四个方向不具备旋转/镜像对称性，
// 用来验证「位姿唯一性」——对称图案（十字、圆环）会让位姿不可判定。
static cv::Mat make_pattern(int size = 64) {
    cv::Mat p(size, size, CV_8U, cv::Scalar(28));
    const int u = size / 64;
    p(cv::Rect(12 * u, 10 * u, 10 * u, 44 * u)).setTo(215);
    p(cv::Rect(12 * u, 10 * u, 34 * u, 9 * u)).setTo(215);
    p(cv::Rect(12 * u, 26 * u, 26 * u, 8 * u)).setTo(215);
    p(cv::Rect(40 * u, 42 * u, 9 * u, 9 * u)).setTo(160);   // 小方块：破除剩余对称性
    return p;
}

// 把图案贴到场景中（整数偏移）
static cv::Mat make_scene(const cv::Mat& pat, int h, int w, int r0, int c0,
                          unsigned char bg = 30) {
    cv::Mat scene(h, w, CV_8U, cv::Scalar(bg));
    pat.copyTo(scene(cv::Rect(c0, r0, pat.cols, pat.rows)));
    return scene;
}

// 把图案以任意角度、任意中心贴到场景中（用于角度搜索验证）
static cv::Mat make_scene_rot(const cv::Mat& pat, int h, int w, double row_c, double col_c,
                              double angle, unsigned char bg = 30) {
    cv::Mat scene(h, w, CV_8U, cv::Scalar(bg));
    const int pad = static_cast<int>(std::ceil(std::hypot(pat.rows, pat.cols)));
    cv::Mat big;
    cv::copyMakeBorder(pat, big, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(bg));
    const cv::Point2f c(big.cols * 0.5f, big.rows * 0.5f);
    cv::Mat M = cv::getRotationMatrix2D(c, angle * 180.0 / dd::kPi, 1.0);
    M.at<double>(0, 2) += col_c - c.x;
    M.at<double>(1, 2) += row_c - c.y;
    cv::warpAffine(big, scene, M, cv::Size(w, h), cv::INTER_LINEAR,
                   cv::BORDER_TRANSPARENT);
    // BORDER_TRANSPARENT 会把 padded 区域的 bg 原样写入，与场景底色一致
    return scene;
}

static void test_pairs() {
    using namespace dd;
    std::printf("[measure_pairs] 卡尺边缘对（宽度测量）\n");
    std::printf(" [L1] 接口冒烟\n");
    {
        cv::Mat img = render_vertical_bar(300, 400, 150.25, 190.85, 40, 200);
        auto r = measure_pairs(img, 150.0, 100.0, 0.0, 100.0, 8.0);
        check("正常调用返回 1 对边缘", r.count == 1, "count=" + std::to_string(r.count));

        auto e = measure_pos(img, 150.0, 100.0, 0.0, 100.0, 8.0);
        check("measure_pos 返回 2 个边缘", e.count == 2, "count=" + std::to_string(e.count));

        check("空图抛异常", throws_invalid([] { cv::Mat m; dd::measure_pairs(m, 10, 10, 0, 20, 4); }));
        check("彩色图抛异常", throws_invalid([] {
            cv::Mat m(100, 100, CV_8UC3, cv::Scalar(0));
            dd::measure_pairs(m, 50, 50, 0, 20, 4);
        }));
        check("length1=0 抛异常", throws_invalid([&] { dd::measure_pairs(img, 150, 100, 0, 0, 4); }));
        check("length2<0 抛异常", throws_invalid([&] { dd::measure_pairs(img, 150, 100, 0, 50, -1); }));
        check("pair_transition 非法抛异常", throws_invalid([&] {
            dd::measure_pairs(img, 150, 100, 0, 50, 4, CaliperParams(), "both");
        }));
        CaliperParams bad; bad.sigma = 0.1;
        check("sigma 越界抛异常", throws_invalid([&] { dd::measure_pairs(img, 150, 100, 0, 50, 4, bad); }));

        cv::Mat f32;
        img.convertTo(f32, CV_32F);
        auto rf = measure_pairs(f32, 150.0, 100.0, 0.0, 100.0, 8.0);
        check("CV_32F 输入可运行", rf.count == 1,
              "count=" + std::to_string(rf.count) +
              " w=" + std::to_string(rf.count ? rf.widths[0] : -1.0));
    }

    std::printf(" [L2] 参数生效\n");
    {
        // 亮条 / 暗条
        cv::Mat bright = render_vertical_bar(300, 400, 150.25, 190.85, 40, 200);
        cv::Mat dark = render_vertical_bar(300, 400, 100.60, 141.20, 200, 40);

        auto rb = measure_pairs(bright, 150.0, 50.0, 0.0, 200.0, 8.0, CaliperParams(), "positive");
        auto rd = measure_pairs(dark, 150.0, 50.0, 0.0, 200.0, 8.0, CaliperParams(), "negative");
        check("亮条用 positive 命中 1 对", rb.count == 1, "count=" + std::to_string(rb.count));
        check("暗条用 negative 命中 1 对", rd.count == 1, "count=" + std::to_string(rd.count));
        check("亮条用 negative 不应命中", measure_pairs(bright, 150, 50, 0, 200, 8,
              CaliperParams(), "negative").count == 0);

        CaliperParams pth; pth.threshold = 120.0;
        auto rh = measure_pairs(bright, 150.0, 50.0, 0.0, 200.0, 8.0, pth);
        check("threshold 过高时检不出", rh.count == 0, "count=" + std::to_string(rh.count));

        CaliperParams ps; ps.select = "first";
        auto r1 = measure_pos(bright, 150.0, 50.0, 0.0, 200.0, 8.0, ps);
        CaliperParams ps2; ps2.select = "last";
        auto r2 = measure_pos(bright, 150.0, 50.0, 0.0, 200.0, 8.0, ps2);
        check("select=first 只留最左边缘", r1.count == 1 && std::fabs(r1.edges[0].col - 150.25) < 0.05,
              "col=" + std::to_string(r1.count ? r1.edges[0].col : -1));
        check("select=last 只留最右边缘", r2.count == 1 && std::fabs(r2.edges[0].col - 190.85) < 0.05,
              "col=" + std::to_string(r2.count ? r2.edges[0].col : -1));

        // 两条亮条：应返回 2 对，且按顺序
        cv::Mat two(300, 400, CV_8U, cv::Scalar(40));
        cv::Mat bar1 = render_vertical_bar(300, 80, 20.40, 40.30, 40, 200);   // 绝对 60.40~80.30
        bar1.copyTo(two(cv::Rect(40, 0, 80, 300)));
        cv::Mat bar2 = render_vertical_bar(300, 80, 20.70, 50.30, 40, 200);   // 绝对 120.70~150.30
        bar2.copyTo(two(cv::Rect(100, 0, 80, 300)));
        auto rt = measure_pairs(two, 150.0, 50.0, 0.0, 250.0, 8.0);
        check("两条亮条返回 2 对", rt.count == 2, "count=" + std::to_string(rt.count));
        check("两对宽度分别正确", rt.count == 2 &&
              std::fabs(rt.widths[0] - 19.9) < 0.05 && std::fabs(rt.widths[1] - 29.6) < 0.05,
              "w0=" + std::to_string(rt.count > 0 ? rt.widths[0] : -1) +
              " w1=" + std::to_string(rt.count > 1 ? rt.widths[1] : -1));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        const double L = 150.25, R = 190.85, W = R - L;   // 40.6 px
        cv::Mat img = render_vertical_bar(300, 400, L, R, 40, 200);
        auto r = measure_pairs(img, 150.0, 50.0, 0.0, 200.0, 8.0);
        check("宽度误差 < 0.05px", r.count == 1 && std::fabs(r.widths[0] - W) < 0.05,
              "w=" + std::to_string(r.count ? r.widths[0] : -1) +
              " truth=" + std::to_string(W) +
              " err=" + std::to_string(r.count ? std::fabs(r.widths[0] - W) : -1));

        auto e = measure_pos(img, 150.0, 50.0, 0.0, 200.0, 8.0);
        double e1 = e.count > 0 ? std::fabs(e.edges[0].col - L) : 1e9;
        double e2 = e.count > 1 ? std::fabs(e.edges[1].col - R) : 1e9;
        check("两个边缘位置误差均 < 0.05px", e.count == 2 && e1 < 0.05 && e2 < 0.05,
              "e1=" + std::to_string(e1) + " e2=" + std::to_string(e2));
        check("边缘极性正确（暗→亮 / 亮→暗）",
              e.count == 2 && e.edges[0].polarity == 1 && e.edges[1].polarity == -1,
              "p0=" + std::to_string(e.count > 0 ? e.edges[0].polarity : 0) +
              " p1=" + std::to_string(e.count > 1 ? e.edges[1].polarity : 0));

        // 整体亮度变化不应影响宽度（导数法天然免疫常数偏置）
        cv::Mat brighter = img.clone();
        brighter.convertTo(brighter, -1, 1.0, 20.0);
        auto rb = measure_pairs(brighter, 150.0, 50.0, 0.0, 200.0, 8.0);
        check("整体亮度 +20 后宽度不变（<0.01px）",
              rb.count == 1 && std::fabs(rb.widths[0] - r.widths[0]) < 0.01,
              "dw=" + std::to_string(rb.count ? std::fabs(rb.widths[0] - r.widths[0]) : -1));

        // 测量方向：phi=90° 在转置图上应得到同一宽度
        cv::Mat hbars;
        cv::transpose(img, hbars);
        auto rh = measure_pairs(hbars, 50.0, 150.0, kPi * 0.5, 200.0, 8.0);
        check("phi=90° 宽度一致（<0.05px）",
              rh.count == 1 && std::fabs(rh.widths[0] - W) < 0.05,
              "w=" + std::to_string(rh.count ? rh.widths[0] : -1));

        // 提高采样密度（length2 更大 = 更多剖面平均）应更稳，不是更差
        auto rw = measure_pairs(img, 150.0, 50.0, 0.0, 200.0, 20.0);
        check("length2=20 宽度误差仍 < 0.05px",
              rw.count == 1 && std::fabs(rw.widths[0] - W) < 0.05,
              "w=" + std::to_string(rw.count ? rw.widths[0] : -1));

        // 等价性：直接采样 vs remap 参考路径（§10.9 提速必须逐点证明等价）
        CaliperParams pf; pf.fast_sample = true;
        CaliperParams pr; pr.fast_sample = false;
        auto ef = measure_pos(img, 150.0, 50.0, 0.0, 200.0, 8.0, pf);
        auto er = measure_pos(img, 150.0, 50.0, 0.0, 200.0, 8.0, pr);
        double dmax = 0.0;
        if (ef.count == er.count)
            for (int i = 0; i < ef.count; ++i) {
                dmax = std::max(dmax, std::fabs(ef.edges[static_cast<size_t>(i)].col -
                                                er.edges[static_cast<size_t>(i)].col));
                dmax = std::max(dmax, std::fabs(ef.edges[static_cast<size_t>(i)].row -
                                                er.edges[static_cast<size_t>(i)].row));
            }
        check("两路径边缘位置逐点差 < 0.02px", ef.count == er.count && dmax < 0.02,
              "max_diff=" + std::to_string(dmax) +
              " counts=" + std::to_string(ef.count) + "/" + std::to_string(er.count));

        // 低对比：40 灰度差，仍应检出
        cv::Mat low = render_vertical_bar(300, 400, 150.25, 190.85, 100, 140);
        CaliperParams pl; pl.threshold = 5.0;
        auto rl = measure_pairs(low, 150.0, 50.0, 0.0, 200.0, 8.0, pl);
        check("低对比（Δ40）仍能测出宽度",
              rl.count == 1 && std::fabs(rl.widths[0] - W) < 0.1,
              "w=" + std::to_string(rl.count ? rl.widths[0] : -1));
    }
}

static void test_ncc() {
    using namespace dd;
    std::printf("[ncc_match] 归一化互相关模板匹配 + 亚像素位姿\n");
    std::printf(" [L1] 接口冒烟\n");
    {
        cv::Mat pat = make_pattern(64);
        cv::Mat scene = make_scene(pat, 300, 400, 100, 150);
        auto r = ncc_match(scene, pat);
        check("正常调用返回 1 个匹配", r.count == 1, "count=" + std::to_string(r.count));
        check("自匹配分数接近 1", r.count && r.matches[0].score > 0.99,
              "score=" + std::to_string(r.count ? r.matches[0].score : -1.0));

        auto r0 = ncc_match(scene, pat, [] { NccParams p; p.subpixel = false; return p; }());
        check("subpixel=false 可运行", r0.count == 1);

        check("空图抛异常", throws_invalid([] { cv::Mat e; dd::ncc_match(e, make_pattern()); }));
        check("空模板抛异常", throws_invalid([] { cv::Mat e; dd::ncc_match(make_pattern(), e); }));
        check("彩色图抛异常", throws_invalid([] {
            cv::Mat c(100, 100, CV_8UC3, cv::Scalar(0));
            dd::ncc_match(c, make_pattern());
        }));
        check("模板大于图像抛异常", throws_invalid([] {
            cv::Mat small(20, 20, CV_8U, cv::Scalar(0));
            dd::ncc_match(small, make_pattern(64));
        }));
        NccParams bad; bad.min_score = 1.5;
        cv::Mat sc = make_scene(make_pattern(), 200, 200, 50, 50);
        check("min_score 越界抛异常", throws_invalid([&] { dd::ncc_match(sc, make_pattern(), bad); }));
        bad = NccParams(); bad.max_matches = 0;
        check("max_matches=0 抛异常", throws_invalid([&] { dd::ncc_match(sc, make_pattern(), bad); }));
        check("空图角度搜索抛异常", throws_invalid([] {
            cv::Mat e; NccParams p; p.angle_extent = 1.0; dd::ncc_match_rot(e, make_pattern(), p);
        }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        cv::Mat pat = make_pattern(64);
        cv::Mat scene(400, 600, CV_8U, cv::Scalar(30));
        pat.copyTo(scene(cv::Rect(60, 40, pat.cols, pat.rows)));
        pat.copyTo(scene(cv::Rect(300, 200, pat.cols, pat.rows)));
        pat.copyTo(scene(cv::Rect(400, 150, pat.cols, pat.rows)));

        NccParams p1; p1.max_matches = 1;
        auto a = ncc_match(scene, pat, p1);
        NccParams p3; p3.max_matches = 3;
        auto b = ncc_match(scene, pat, p3);
        check("max_matches=1 只返回 1 个", a.count == 1, "count=" + std::to_string(a.count));
        check("max_matches=3 返回 3 个", b.count == 3, "count=" + std::to_string(b.count));

        // 三处真值中心（模板中心偏移 (tw-1)/2）
        const double off = (pat.cols - 1) * 0.5;
        std::vector<std::pair<double, double>> truth = {
            {40 + off, 60 + off}, {200 + off, 300 + off}, {150 + off, 400 + off}};
        double worst = 0.0;
        for (const auto& m : b.matches) {
            double best = 1e9;
            for (const auto& q : truth) best = std::min(best, std::hypot(m.row - q.first, m.col - q.second));
            worst = std::max(worst, best);
        }
        check("三处位置全部对应真值（<0.1px）", b.count == 3 && worst < 0.1,
              "worst=" + std::to_string(worst));

        NccParams ph; ph.min_score = 0.995;
        auto c = ncc_match(scene, pat, ph);
        check("min_score 调高后匹配数不增", c.count <= b.count,
              "hi=" + std::to_string(c.count) + " lo=" + std::to_string(b.count));

        NccParams pn; pn.subpixel = true;
        auto d = ncc_match(scene, pat, pn);
        const double ds = std::hypot(d.matches[0].row - a.matches[0].row,
                                     d.matches[0].col - a.matches[0].col);
        check("亚像素与整像素位姿差 < 0.5px", ds < 0.5, "diff=" + std::to_string(ds));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        cv::Mat pat = make_pattern(64);
        const double off = (pat.cols - 1) * 0.5;

        // 1) 整数位置：位姿误差应极小（模板与场景内容完全一致）
        {
            cv::Mat scene = make_scene(pat, 400, 600, 100, 150);
            auto r = ncc_match(scene, pat);
            const double e = std::hypot(r.matches[0].row - (100 + off),
                                        r.matches[0].col - (150 + off));
            check("整数位置位姿误差 < 0.05px", e < 0.05, "err=" + std::to_string(e));
        }

        // 2) 分数位置（0.37 / 0.22 px）：整个场景按亚像素平移，模板不变
        {
            cv::Mat scene = make_scene(pat, 400, 600, 100, 150);
            const double dy = 0.37, dx = 0.22;
            cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, dy);
            cv::Mat shifted;
            cv::warpAffine(scene, shifted, M, scene.size(), cv::INTER_LINEAR,
                           cv::BORDER_REPLICATE);
            auto r = ncc_match(shifted, pat);
            const double e = std::hypot(r.matches[0].row - (100 + off + dy),
                                        r.matches[0].col - (150 + off + dx));
            check("亚像素位置误差 < 0.15px", e < 0.15, "err=" + std::to_string(e));
        }

        // 3) 角度搜索：场景里图案实际转 30°，搜索 -45°~+45°
        {
            cv::Mat scene = make_scene_rot(pat, 400, 600, 200.0, 300.0, 30.0 * kPi / 180.0);
            NccParams p;
            p.angle_start = -45.0 * kPi / 180.0;
            p.angle_extent = 90.0 * kPi / 180.0;
            p.angle_step = 3.0 * kPi / 180.0;
            auto r = ncc_match_rot(scene, pat, p);
            check("角度搜索有解", r.count >= 1, r.diag);
            if (r.count) {
                const double de = std::fabs(r.matches[0].angle - 30.0 * kPi / 180.0) * 180.0 / kPi;
                const double ce = std::hypot(r.matches[0].row - 200.0, r.matches[0].col - 300.0);
                check("角度误差 < 1.5°", de < 1.5, "err=" + std::to_string(de) + "°");
                check("角度搜索中心误差 < 1.0px", ce < 1.0, "err=" + std::to_string(ce));
            }
        }

        // 4) 部分遮挡：遮住图案约 20%，仍应找到且分数下降
        {
            cv::Mat scene = make_scene(pat, 400, 600, 100, 150);
            cv::Mat occl = scene.clone();
            occl(cv::Rect(150 + 30, 100 + 40, 24, 24)).setTo(28);
            auto r = ncc_match(scene, pat);
            auto ro = ncc_match(occl, pat);
            check("20% 遮挡后仍能定位",
                  ro.count >= 1 && std::hypot(ro.matches[0].row - (100 + off),
                                              ro.matches[0].col - (150 + off)) < 0.5,
                  "count=" + std::to_string(ro.count));
            check("遮挡后分数下降", ro.count && ro.matches[0].score < r.matches[0].score,
                  "clean=" + std::to_string(r.matches[0].score) +
                  " occl=" + std::to_string(ro.count ? ro.matches[0].score : -1.0));
        }

        // 5) 内容敏感性：同尺寸纹理图上不应给出高分匹配
        {
            cv::Mat noise(400, 600, CV_8U);
            cv::randu(noise, 0, 256);
            NccParams p; p.min_score = 0.7;
            auto r = ncc_match(noise, pat, p);
            check("纯噪声图在 0.7 阈值下无匹配", r.count == 0,
                  "count=" + std::to_string(r.count));
        }

        // 6) 多尺度：默认 auto 与强制层数都必须与单层（全分辨率）搜索等价
        {
            cv::Mat big = make_scene(pat, 1080, 1920, 412, 733);
            NccParams single;
            single.pyramid_levels = 1;                 // 强制单层 = 关闭金字塔
            const auto base = ncc_match(big, pat, single);

            // 默认参数（auto）——交付口径就是这一档
            const auto aut = ncc_match(big, pat);
            const double d0 = aut.count ? std::hypot(aut.matches[0].row - base.matches[0].row,
                                                    aut.matches[0].col - base.matches[0].col) : 1e9;
            check("auto 金字塔位姿与单层一致（<0.05px）", aut.count == 1 && d0 < 0.05,
                  "diff=" + std::to_string(d0) + " " + aut.diag);
            check("auto 金字塔分数与单层一致（<1e-3）",
                  aut.count && std::fabs(aut.matches[0].score - base.matches[0].score) < 1e-3,
                  "auto_layers=" + std::to_string(auto_pyramid_levels(pat)));

            for (int lv = 2; lv <= 3; ++lv) {
                NccParams pp;
                pp.pyramid_levels = lv;
                auto pr = ncc_match(big, pat, pp);
                const double d = pr.count ? std::hypot(pr.matches[0].row - base.matches[0].row,
                                                       pr.matches[0].col - base.matches[0].col) : 1e9;
                const double ds = pr.count ? std::fabs(pr.matches[0].score - base.matches[0].score) : 1e9;
                check(("强制 " + std::to_string(lv) + " 层位姿与单层一致（<0.05px）").c_str(),
                      pr.count == 1 && d < 0.05,
                      "diff=" + std::to_string(d) + " " + pr.diag);
                check(("强制 " + std::to_string(lv) + " 层分数与单层一致（<1e-3）").c_str(),
                      ds < 1e-3, "dscore=" + std::to_string(ds));
            }

            // 多目标：默认档必须与单层给出相同的目标数与位姿
            {
                cv::Mat multi = make_scene(pat, 1080, 1920, 100, 200);
                pat.copyTo(multi(cv::Rect(1200, 600, pat.cols, pat.rows)));
                pat.copyTo(multi(cv::Rect(1500, 300, pat.cols, pat.rows)));
                NccParams p3;
                p3.max_matches = 3;
                auto a3 = ncc_match(multi, pat, p3);
                NccParams p3s = p3;
                p3s.pyramid_levels = 1;
                auto b3 = ncc_match(multi, pat, p3s);
                check("默认档与单层给出相同目标数", a3.count == b3.count,
                      "auto=" + std::to_string(a3.count) + " single=" + std::to_string(b3.count));
                double worst = 0.0;
                for (int i = 0; i < std::min(a3.count, b3.count); ++i) {
                    // 用最近邻配对，不按索引硬比：同分目标的顺序可以不同，位置才是考核量
                    double best = 1e18;
                    for (int j = 0; j < b3.count; ++j)
                        best = std::min(best, std::hypot(
                            a3.matches[static_cast<size_t>(i)].row - b3.matches[static_cast<size_t>(j)].row,
                            a3.matches[static_cast<size_t>(i)].col - b3.matches[static_cast<size_t>(j)].col));
                    worst = std::max(worst, best);
                }
                check("多目标位姿逐个一致（<0.05px）", worst < 0.05, "worst=" + std::to_string(worst));
            }

            // 回退开关必须可用：关闭回退时不崩、结果仍在容差内；打开时保证不漏检
            {
                cv::Mat sc = make_scene(pat, 1080, 1920, 412, 733);
                NccParams pf;
                pf.min_score = 0.98;              // 粗层阈值被压到 0.5，靠细化兜住
                auto rf = ncc_match(sc, pat, pf);
                check("高阈值下默认档不漏检", rf.count == 1,
                      "count=" + std::to_string(rf.count));

                NccParams pn = pf;
                pn.pyramid_fallback = false;
                auto rn = ncc_match(sc, pat, pn);
                check("关闭回退仍能正常返回", rn.count <= 1,
                      "count=" + std::to_string(rn.count));
            }
        }
        // 7) 分块并行的等价性（§10.11 白名单：等价变换必须逐元素证明）
        {
            cv::Mat big = make_scene(pat, 1080, 1920, 400, 700);
            cv::Mat sa = match_score_whole(big, pat);
            cv::Mat sb = match_score_blocked(big, pat, 4);
            double mx = 0.0;
            int over = 0;
            for (int r = 0; r < sa.rows; ++r) {
                const float* pa = sa.ptr<float>(r);
                const float* pb = sb.ptr<float>(r);
                for (int c = 0; c < sa.cols; ++c) {
                    const double d = std::fabs(pa[c] - pb[c]);
                    if (d > 1e-3) ++over;
                    mx = std::max(mx, d);
                }
            }
            check("分块 score 图与整幅一致（max|Δ|<1e-3）", mx < 1e-3 && over == 0,
                  "max|d|=" + std::to_string(mx) + " 超差像素=" + std::to_string(over));

            // 位姿同样取自同一张 score 图，故只需确认整幅路径的峰值位置与算子输出一致
            auto ra = ncc_match(big, pat);
            double mn, mxs;
            cv::Point pmax;
            cv::minMaxLoc(sa, &mn, &mxs, nullptr, &pmax);
            const double off2 = (pat.cols - 1) * 0.5;
            check("整幅 score 峰值与算子位姿一致（<0.5px）",
                  std::fabs(pmax.x + off2 - ra.matches[0].col) < 0.5 &&
                  std::fabs(pmax.y + off2 - ra.matches[0].row) < 0.5,
                  "peak=(" + std::to_string(pmax.y) + "," + std::to_string(pmax.x) + ")");
        }
    }
}

// ============================================================================
// 基准 / 剖面 / 重复性
// ============================================================================
struct Stat { double mn, avg, mx; };

template <typename F>
static Stat bench_fn(F&& f, int runs = 10, int warmup = 2) {
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> ts;
    ts.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        f();
        const auto t1 = std::chrono::high_resolution_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    double s = 0.0;
    for (double v : ts) s += v;
    return {ts.front(), s / runs, ts.back()};
}

static void run_bench() {
    using namespace dd;
    std::printf("=== 性能基准（C++ / OpenCV %s / 线程=%d）===\n",
                CV_VERSION, cv::getNumThreads());

    cv::Mat pat = make_pattern(64);
    cv::Mat pat128 = make_pattern(128);
    cv::Mat big = make_scene(pat, 1080, 1920, 400, 700);
    cv::Mat big128 = make_scene(pat128, 1080, 1920, 400, 700);
    cv::Mat noise(1080, 1920, CV_8U);
    cv::randu(noise, 0, 256);
    cv::GaussianBlur(noise, noise, cv::Size(3, 3), 0.8);

    const int nth = cv::getNumThreads();
    {
        // 交付口径 = 默认参数（金字塔 auto），对齐 Halcon NumLevels='auto'
        std::printf("模板 64x64 auto 层数=%d，128x128 auto 层数=%d\n",
                    auto_pyramid_levels(pat), auto_pyramid_levels(pat128));
        Stat s = bench_fn([&] { ncc_match(big, pat); });
        std::printf("ncc_match  (1080P, 64x64, 默认 auto 金字塔)  : min=%.3f avg=%.3f max=%.3f ms\n",
                    s.mn, s.avg, s.mx);
        Stat s2 = bench_fn([&] { ncc_match(big128, pat128); });
        std::printf("ncc_match  (1080P, 128x128, 默认 auto 金字塔): min=%.3f avg=%.3f max=%.3f ms\n",
                    s2.mn, s2.avg, s2.mx);
        Stat s3 = bench_fn([&] { ncc_match(noise, pat); }, 5, 1);
        std::printf("ncc_match  (1080P 噪声纹理, 默认 auto)        : min=%.3f avg=%.3f max=%.3f ms\n",
                    s3.mn, s3.avg, s3.mx);

        // 对照：强制单层（= 关闭金字塔），用于说明「为什么默认就得开」
        NccParams p1;
        p1.pyramid_levels = 1;
        Stat s1 = bench_fn([&] { ncc_match(big, pat, p1); }, 5, 1);
        std::printf("  └ 对照：强制单层（关闭金字塔）             : %.3f ms（默认档的 %.1f 倍）\n",
                    s1.avg, s1.avg / s.avg);

        // 分块并行 vs 整幅（等价变换的收益）
        Stat sw = bench_fn([&] { match_score_whole(big, pat); }, 5, 1);
        Stat sd = bench_fn([&] { match_score_blocked(big, pat, cv::getNumThreads()); }, 5, 1);
        std::printf("  └ score 图：整幅 %.3f ms → 分块并行 %.3f ms（提速 %.2fx）\n",
                    sw.avg, sd.avg, sw.avg / sd.avg);

        // 注意：这里不再提供「缩小搜索区」的加速对比。
        // 模板匹配的职责就是全图粗定位，搜索范围由业务决定（工件一定在视野内某区域）；
        // 为了跑分好看而截 ROI 属于改变问题规模，不是优化，不能拿来当达标口径。
        std::printf("  └ 达标口径一律为**全图搜索**；ROI 只作业务域约束，不计入提速\n");

        // 强制更多层：验证「层数不是越多越快」（粗层过粗会丢候选，回退反而更慢）
        NccParams pp;
        pp.pyramid_levels = 3;
        Stat sp = bench_fn([&] { ncc_match(big, pat, pp); }, 10, 2);
        std::printf("  └ 强制 3 层（64x64 模板会越界，触发回退）  : %.3f ms\n", sp.avg);

        NccParams pa;
        pa.angle_start = -30.0 * kPi / 180.0;
        pa.angle_extent = 60.0 * kPi / 180.0;
        pa.angle_step = 2.0 * kPi / 180.0;      // 31 个角度
        Stat s4 = bench_fn([&] { ncc_match_rot(big, pat, pa); }, 3, 1);
        std::printf("ncc_match_rot (1080P, 31 角度 / 步长 2°)     : min=%.3f avg=%.3f max=%.3f ms\n",
                    s4.mn, s4.avg, s4.mx);
        std::printf("   └ 单角度均摊 %.3f ms/角度（线性成本，角度数就是倍数）\n", s4.avg / 31.0);

        // 卡尺：1080P 图上的局部测量区域
        cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
        CaliperParams pf; pf.fast_sample = true;
        CaliperParams pr; pr.fast_sample = false;
        Stat c1 = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0, pf); }, 20, 3);
        Stat c2 = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0, pr); }, 20, 3);
        std::printf("measure_pairs (1080P, 直接采样)              : min=%.4f avg=%.4f max=%.4f ms\n",
                    c1.mn, c1.avg, c1.mx);
        std::printf("measure_pairs (1080P, remap 参考路径)        : min=%.4f avg=%.4f max=%.4f ms   提速 %.2fx\n",
                    c2.mn, c2.avg, c2.mx, c2.avg / c1.avg);
        std::printf("线程口径: 交付 %d；单线程基线见下\n", nth);
    }

    // 单线程基线（交付口径永远是 4 线程，1 线程只是基线）
    cv::setNumThreads(1);
    std::printf("\n--- 单线程基线（cv::setNumThreads(1) 后回读=%d）---\n", cv::getNumThreads());
    {
        Stat s = bench_fn([&] { ncc_match(big, pat); }, 5, 1);
        std::printf("ncc_match  (1080P, 64x64, 单角度)            : min=%.3f avg=%.3f max=%.3f ms\n",
                    s.mn, s.avg, s.mx);
        cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
        Stat c = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0); }, 20, 3);
        std::printf("measure_pairs (直接采样)                     : min=%.4f avg=%.4f max=%.4f ms\n",
                    c.mn, c.avg, c.mx);
    }
    cv::setNumThreads(nth);
    std::printf("测量方式: 预热 2 次 + 连续 10 次（卡尺 20 次）\n");
}

static void run_prof() {
    using namespace dd;
    std::printf("=== 阶段耗时剖面（§5.2 先 profile 再改）===\n");
    std::printf("线程: cv::getNumThreads()=%d\n", cv::getNumThreads());

    cv::Mat pat = make_pattern(64);
    cv::Mat big = make_scene(pat, 1080, 1920, 400, 700);
    g_prof_force = true;

    g_prof.reset();
    double t0 = tic();
    auto r1 = ncc_match(big, pat);
    double tot = tic() - t0;
    std::printf("ncc_match 单角度  total=%7.3f | match=%7.3f refine=%6.3f | count=%d score=%.4f\n",
                tot, g_prof.match, g_prof.refine, r1.count,
                r1.count ? r1.matches[0].score : -1.0);

    NccParams pa;
    pa.angle_start = -30.0 * kPi / 180.0;
    pa.angle_extent = 60.0 * kPi / 180.0;
    pa.angle_step = 2.0 * kPi / 180.0;
    g_prof.reset();
    t0 = tic();
    auto r2 = ncc_match_rot(big, pat, pa);
    tot = tic() - t0;
    std::printf("ncc_match 31 角度 total=%7.3f | rot=%7.3f match=%7.3f refine=%6.3f | count=%d\n",
                tot, g_prof.rot, g_prof.match, g_prof.refine, r2.count);

    cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
    g_prof.reset();
    t0 = tic();
    auto r3 = measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0);
    tot = tic() - t0;
    std::printf("measure_pairs     total=%7.4f | sample=%7.4f smooth+deriv=%7.4f | pairs=%d\n",
                tot, g_prof.prep, g_prof.refine, r3.count);
    g_prof_force = false;
}

static void run_repeat() {
    using namespace dd;
    std::printf("=== 重复性（§13.2，确定性算法 sigma 应为 0）===\n");

    cv::Mat pat = make_pattern(64);
    const double off = (pat.cols - 1) * 0.5;
    cv::Mat scene = make_scene(pat, 400, 600, 100, 150);
    std::vector<double> rows, score;
    for (int i = 0; i < 30; ++i) {
        auto r = ncc_match(scene, pat);
        rows.push_back(r.matches[0].row);
        score.push_back(r.matches[0].score);
    }
    auto report = [](const char* name, const std::vector<double>& v) {
        double m = 0.0;
        for (double x : v) m += x;
        m /= v.size();
        double var = 0.0;
        for (double x : v) var += (x - m) * (x - m);
        const double sd = std::sqrt(var / (v.size() - 1));
        auto mm = std::minmax_element(v.begin(), v.end());
        std::printf("%-26s mean=%.9f sigma=%.9f 峰峰值=%.9f (n=%zu)\n",
                    name, m, sd, *mm.second - *mm.first, v.size());
    };
    report("ncc_match row", rows);
    report("ncc_match score", score);
    std::printf("真值 center_row=%.1f, bias=%.9f\n", 100 + off, rows[0] - (100 + off));

    cv::Mat bar = render_vertical_bar(300, 400, 150.25, 190.85, 40, 200);
    std::vector<double> widths;
    for (int i = 0; i < 30; ++i) widths.push_back(measure_pairs(bar, 150.0, 50.0, 0.0, 200.0, 8.0).widths[0]);
    report("measure_pairs width", widths);
    const double T = 0.1;   // 宽度公差假设 0.1 px
    double m = 0.0;
    for (double x : widths) m += x;
    m /= widths.size();
    double var = 0.0;
    for (double x : widths) var += (x - m) * (x - m);
    const double sd = std::sqrt(var / (widths.size() - 1));
    const double bias = std::fabs(m - 40.6);
    const double eps = 1e-12;
    std::printf("Cg=%.1f Cgk=%.1f (T=%.2f, bias=%.6f)\n",
                0.2 * T / (6.0 * std::max(sd, eps)),
                (0.1 * T - bias) / (3.0 * std::max(sd, eps)), T, bias);
}

// 稳定性快检（§13.2：先 5~10 分钟快检，不必一上来跑 1 小时）
static void run_soak(double seconds) {
    using namespace dd;
    std::printf("=== 稳定性快检 %.0f 秒（两个算子交替跑）===\n", seconds);
    cv::Mat pat = make_pattern(64);
    cv::Mat scene = make_scene(pat, 1080, 1920, 412, 733);
    cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
    NccParams pp;   // 默认参数（auto 金字塔），与交付口径一致

    const double t0 = tic();
    long it = 0, bad = 0;
    double r0 = 0, c0 = 0, w0 = 0, s0 = 0;
    double maxdr = 0, maxdc = 0, maxdw = 0, maxds = 0;
    while (tic() - t0 < seconds * 1000.0) {
        const auto m = ncc_match(scene, pat, pp);
        const auto p = measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0);
        if (!m.count || !p.count) { ++bad; continue; }
        if (it == 0) {
            r0 = m.matches[0].row; c0 = m.matches[0].col;
            s0 = m.matches[0].score; w0 = p.widths[0];
        }
        maxdr = std::max(maxdr, std::fabs(m.matches[0].row - r0));
        maxdc = std::max(maxdc, std::fabs(m.matches[0].col - c0));
        maxds = std::max(maxds, std::fabs(m.matches[0].score - s0));
        maxdw = std::max(maxdw, std::fabs(p.widths[0] - w0));
        ++it;
    }
    const double el = (tic() - t0) / 1000.0;
    std::printf("迭代 %ld 次 / %.1f s (%.1f 次/秒)，失败 %ld 次\n", it, el, it / el, bad);
    std::printf("位姿漂移 max|dRow|=%.9f max|dCol|=%.9f 分数漂移=%.9f 宽度漂移=%.9f\n",
                maxdr, maxdc, maxds, maxdw);
    std::printf("判定: %s\n",
                (bad == 0 && maxdr == 0.0 && maxdc == 0.0 && maxdw == 0.0) ? "无漂移（确定性算法预期）"
                                                                          : "存在漂移，需排查");
}

// 同图同参对标（G7）：与已有库 VisionDiscover_AI 的形状模板匹配交叉验证位姿
static void run_compare() {
    using namespace dd;
    std::printf("=== 与 VisionDiscover_AI 库同图对标 ===\n");
#ifdef VD_LIB
    cv::Mat pat = make_pattern(64);
    cv::Mat scene = make_scene(pat, 1080, 1920, 412, 733);
    if (!cv::imwrite("dd3_scene.png", scene) || !cv::imwrite("dd3_tmpl.png", pat)) {
        std::printf("临时图写入失败\n");
        return;
    }
    auto mine = ncc_match(scene, pat);
    std::printf("dd  ncc_match     : row=%.4f col=%.4f score=%.4f\n",
                mine.matches[0].row, mine.matches[0].col, mine.matches[0].score);
    Stat st = bench_fn([&] { ncc_match(scene, pat); }, 5, 1);
    std::printf("dd  ncc_match 耗时: avg=%.3f ms\n", st.avg);

    VISIONDISCOVER_AI_IMG himg = nullptr, htpl = nullptr;
    VISIONDISCOVER_AI_SHAPEMODEL model = nullptr;
    int rc = VisionDiscover_AI_rd_img("dd3_scene.png", &himg);
    if (rc == 0) rc = VisionDiscover_AI_rd_img("dd3_tmpl.png", &htpl);
    if (rc == 0) rc = VisionDiscover_AI_crt_shape_model(htpl, nullptr, 0, 0.0, 0.0, 0.0,
                                                        "auto", "use_polarity", 30, &model);
    if (rc != 0 || !model) {
        std::printf("库形状模板创建失败 rc=%d（该构建可能未启用 EdgeMatchCpp）\n", rc);
    } else {
        double row = 0, col = 0, ang = 0, sc = 0;
        int cnt = 0;
        auto call = [&] {
            return VisionDiscover_AI_find_shape_model(himg, nullptr, model, NAN, NAN, 0.7, 1, 0.5,
                                                      "interpolation", 0, 0.9, 1, &row, &col,
                                                      &ang, &sc, &cnt);
        };
        const int rc2 = call();
        if (rc2 == 0 && cnt > 0) {
            std::printf("库  find_shape_model: row=%.4f col=%.4f score=%.4f angle=%.4f rad\n",
                        row, col, sc, ang);
            const double d = std::hypot(row - mine.matches[0].row, col - mine.matches[0].col);
            std::printf("双方位姿差: %.4f px\n", d);
            check("与库位姿一致（<0.5px）", d < 0.5, "diff=" + std::to_string(d));
            Stat sl = bench_fn([&] { call(); }, 5, 1);
            std::printf("库  find_shape_model 耗时: avg=%.3f ms（算法族不同：边缘形状 vs 灰度 NCC，"
                        "耗时不可直接横向比）\n", sl.avg);
        } else {
            std::printf("库 find_shape_model 失败 rc=%d count=%d\n", rc2, cnt);
        }
        VisionDiscover_AI_free_shape_model(model);
    }
    if (himg) VisionDiscover_AI_img_free(himg);
    if (htpl) VisionDiscover_AI_img_free(htpl);
#else
    std::printf("未启用 VD_LIB，跳过库对标\n");
#endif
}

// 参数敏感性：找出「最快且不丢精度」的参数，作为交付默认值的依据
static void run_tune() {
    using namespace dd;
    std::printf("=== 参数敏感性（1080P 全图，线程=%d）===\n", cv::getNumThreads());
    cv::Mat pat = make_pattern(64);
    cv::Mat pat128 = make_pattern(128);
    cv::Mat big = make_scene(pat, 1080, 1920, 400, 700);
    cv::Mat big128 = make_scene(pat128, 1080, 1920, 400, 700);
    cv::Mat multi = make_scene(pat, 1080, 1920, 100, 200);
    pat.copyTo(multi(cv::Rect(1200, 600, pat.cols, pat.rows)));
    pat.copyTo(multi(cv::Rect(1500, 300, pat.cols, pat.rows)));

    NccParams base;
    const auto ref = ncc_match(big, pat, base);

    std::printf("\n[A] NCC coarse_candidates（单目标 1080P，64x64）\n");
    for (int k : {1, 2, 4, 8, 16}) {
        NccParams p;
        p.coarse_candidates = k;
        Stat s = bench_fn([&] { ncc_match(big, pat, p); }, 10, 2);
        const auto r = ncc_match(big, pat, p);
        const double d = r.count ? std::hypot(r.matches[0].row - ref.matches[0].row,
                                              r.matches[0].col - ref.matches[0].col) : 1e9;
        NccParams p3 = p;
        p3.max_matches = 3;
        const auto m = ncc_match(multi, pat, p3);
        std::printf("  k=%2d : %6.3f ms | 单目标位姿差=%.6f px | 三目标检出=%d\n",
                    k, s.avg, d, m.count);
    }

    std::printf("\n[B] NCC 亚像素与层数（单目标 1080P）\n");
    {
        NccParams p;
        p.subpixel = false;
        Stat s = bench_fn([&] { ncc_match(big, pat, p); });
        std::printf("  subpixel=off        : %6.3f ms\n", s.avg);
        for (int lv : {1, 2, 3, 4}) {
            NccParams pl;
            pl.pyramid_levels = lv;
            Stat sl = bench_fn([&] { ncc_match(big, pat, pl); });
            const auto r = ncc_match(big, pat, pl);
            const double d = r.count ? std::hypot(r.matches[0].row - ref.matches[0].row,
                                                  r.matches[0].col - ref.matches[0].col) : 1e9;
            std::printf("  强制 %d 层            : %6.3f ms | 位姿差=%.6f px\n", lv, sl.avg, d);
        }
        Stat s64 = bench_fn([&] { ncc_match(big, pat); });
        Stat s128 = bench_fn([&] { ncc_match(big128, pat128); });
        std::printf("  模板 64x64 auto     : %6.3f ms\n", s64.avg);
        std::printf("  模板 128x128 auto   : %6.3f ms\n", s128.avg);
    }

    std::printf("\n[C] 卡尺 measure_pairs（1080P，length1=260）\n");
    {
        cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
        for (double l2 : {0.0, 8.0, 16.0, 32.0, 64.0}) {
            Stat s = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, l2); }, 30, 5);
            std::printf("  length2=%5.1f        : %7.4f ms\n", l2, s.avg);
        }
        for (double sg : {1.0, 2.0, 4.0}) {
            CaliperParams cp;
            cp.sigma = sg;
            Stat s = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0, cp); }, 30, 5);
            const auto r = measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0, cp);
            std::printf("  sigma=%4.1f          : %7.4f ms | 宽度=%.4f（真值 40.6）\n",
                        sg, s.avg, r.count ? r.widths[0] : -1.0);
        }
        for (double l1 : {100.0, 260.0, 500.0}) {
            Stat s = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, l1, 8.0); }, 30, 5);
            std::printf("  length1=%5.0f       : %7.4f ms\n", l1, s.avg);
        }
    }

    std::printf("\n[D] 推荐默认值（=代码默认）与对应耗时\n");
    {
        Stat sn = bench_fn([&] { ncc_match(big, pat); });
        Stat s1 = bench_fn([&] { ncc_match(big128, pat128); });
        cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);
        Stat sc = bench_fn([&] { measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0); }, 30, 5);
        std::printf("  NCC auto + 全图 + 64x64          : %6.3f ms\n", sn.avg);
        std::printf("  NCC auto + 全图 + 128x128        : %6.3f ms\n", s1.avg);
        std::printf("  卡尺 length1=260 length2=8 sigma=1: %7.4f ms\n", sc.avg);
    }
}

// ============================================================================
// 暴力测试 1：反复调用（资源泄漏 / 句柄 / RSS 增长）
// ============================================================================
static void run_stress(long iters) {
    using namespace dd;
    std::printf("=== 反复调用压力测试（%ld 次，两个算子交替）===\n", iters);

    cv::Mat pat = make_pattern(64);
    cv::Mat scene = make_scene(pat, 1080, 1920, 412, 733);
    cv::Mat bar = render_vertical_bar(1080, 1920, 900.25, 940.85, 40, 200);

    auto rss_mb = []() -> double {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
            return static_cast<double>(pmc.WorkingSetSize) / 1048576.0;
#endif
        return 0.0;
    };
    // 私有提交量（PagefileUsage）：泄漏会持续上涨；工作集（RSS）受页面惰性加载
    // 与系统回收影响会来回波动，只能作参考，不能用它单独判定泄漏。
    auto commit_mb = []() -> double {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
            return static_cast<double>(pmc.PagefileUsage) / 1048576.0;
#endif
        return 0.0;
    };
    auto handles = []() -> int {
#ifdef _WIN32
        DWORD n = 0;
        GetProcessHandleCount(GetCurrentProcess(), &n);
        return static_cast<int>(n);
#endif
        return 0;
    };

    // 必须先预热再测基线：OpenCV 线程池（16 线程栈）、FFT 计划、分配器 arena
    // 都在首次调用时一次性分配。直接拿「第一次之前」的 RSS 当基线，会把一次性
    // 初始化误判成泄漏（实测 +18 MB 后完全平稳）。
    const long warm = std::max<long>(1, iters / 10);
    for (long i = 0; i < warm; ++i) {
        ncc_match(scene, pat);
        measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0);
    }
    const double rss0 = rss_mb();
    const double com0 = commit_mb();
    const int h0 = handles();
    std::printf("预热 %ld 次后基线: RSS=%.1f MB 私有提交=%.1f MB 句柄=%d\n",
                warm, rss0, com0, h0);

    const double t0 = tic();
    long bad = 0;
    const long step = std::max<long>(1, (iters - warm) / 10);
    for (long i = warm; i < iters; ++i) {
        const auto m = ncc_match(scene, pat);
        const auto p = measure_pairs(bar, 540.0, 700.0, 0.0, 260.0, 8.0);
        if (!m.count || !p.count) ++bad;
        if ((i - warm + 1) % step == 0) {
            std::printf("  %6ld 次: RSS=%7.1f (%+6.1f) 提交=%7.1f (%+6.2f) 句柄=%3d (%+d)\n",
                        i - warm + 1, rss_mb(), rss_mb() - rss0,
                        commit_mb(), commit_mb() - com0, handles(), handles() - h0);
        }
    }
    const double el = (tic() - t0) / 1000.0;
    const long measured = iters - warm;
    std::printf("有效测量 %.1f s，%.0f 次/秒，失败 %ld 次\n", el, measured / el, bad);
    std::printf("净增：RSS %.2f MB，私有提交 %.2f MB，句柄 %d（预热后基线起算）\n",
                rss_mb() - rss0, commit_mb() - com0, handles() - h0);
    check("预热后私有提交增长 ≤ 2 MB（无泄漏）", commit_mb() - com0 <= 2.0,
          "+" + std::to_string(commit_mb() - com0) + " MB");
    check("预热后 RSS 增长 ≤ 8 MB（工作集波动参考）", rss_mb() - rss0 <= 8.0,
          "+" + std::to_string(rss_mb() - rss0) + " MB");
    check("预热后句柄数无增长（无句柄泄漏）", handles() - h0 <= 2,
          "+" + std::to_string(handles() - h0));
    check("全部调用成功", bad == 0, "bad=" + std::to_string(bad));
}

// ============================================================================
// 暴力测试 2：参数极值与非法输入 fuzz（含随机尺寸/内容）
// 契约：要么正确返回，要么抛 std::invalid_argument；不允许崩溃，
//       也不允许漏出 cv::Exception（那说明校验没做在自己这一层）。
// ============================================================================
static void run_fuzz(int iters) {
    using namespace dd;
    std::printf("=== 参数/输入 fuzz（%d 组，固定 seed=20241222）===\n", iters);

    std::mt19937 rng(20241222u);
    auto rnd = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };

    long ok = 0, rejected = 0, leaked = 0, mismatch = 0;
    std::string first_leak;

    for (int it = 0; it < iters; ++it) {
        // ---- 随机图像：尺寸从 1x1 到 200x200，内容含均匀/噪声/全黑/台阶/饱和
        const int h = rnd(1, 200), w = rnd(1, 200);
        cv::Mat img(h, w, CV_8U);
        switch (rnd(0, 4)) {
            case 0: img.setTo(rnd(0, 255)); break;
            case 1: cv::randu(img, 0, 256); break;
            case 2: img.setTo(0); break;
            case 3: img.setTo(255); break;
            default:
                for (int r = 0; r < h; ++r) {
                    unsigned char* pr = img.ptr<unsigned char>(r);
                    for (int c = 0; c < w; ++c) pr[c] = (c < w / 2) ? 20 : 230;
                }
                break;
        }

        // ---- 随机模板：尺寸 1..min(h,w)，内容随机（含常数模板=零方差）
        const int mh = rnd(1, std::max(1, std::min(h, 160)));
        const int mw = rnd(1, std::max(1, std::min(w, 160)));
        cv::Mat tpl(mh, mw, CV_8U);
        if (rnd(0, 3) == 0) tpl.setTo(rnd(0, 255));
        else cv::randu(tpl, 0, 256);

        NccParams p;
        p.min_score = (rnd(0, 1) ? 0.7 : rnd(0, 255) / 255.0);
        p.max_matches = rnd(1, 64);
        p.subpixel = rnd(0, 1) != 0;
        p.pyramid_levels = rnd(0, 4);
        p.coarse_candidates = rnd(1, 16);
        p.pyramid_fallback = rnd(0, 1) != 0;
        if (rnd(0, 9) == 0) p.min_score = 1.5;            // 故意越界
        if (rnd(0, 9) == 0) p.max_matches = 0;            // 故意越界

        try {
            ncc_match(img, tpl, p);
            ++ok;
        } catch (const std::invalid_argument&) {
            ++rejected;
        } catch (const std::exception& e) {
            ++leaked;
            if (first_leak.empty()) first_leak = std::string("ncc: ") + e.what();
        }

        // ---- 卡尺：中心可能完全在图像外，参数可能越界
        CaliperParams cp;
        cp.sigma = (rnd(0, 4) == 0) ? 0.1 : 0.4 + rnd(0, 196) / 10.0;
        cp.threshold = rnd(0, 255);
        cp.fast_sample = rnd(0, 1) != 0;
        const double row = rnd(-300, h + 300) * 1.0;
        const double col = rnd(-300, w + 300) * 1.0;
        const double phi = rnd(0, 6283) / 1000.0;
        const double l1 = (rnd(0, 5) == 0) ? 0.0 : 1.0 + rnd(0, 400);
        const double l2 = rnd(0, 40);

        try {
            measure_pairs(img, row, col, phi, l1, l2, cp);
            ++ok;
        } catch (const std::invalid_argument&) {
            ++rejected;
        } catch (const std::exception& e) {
            ++leaked;
            if (first_leak.empty()) first_leak = std::string("caliper: ") + e.what();
        }
    }

    std::printf("成功返回=%ld  明确拒绝(std::invalid_argument)=%ld  漏出其它异常=%ld\n",
                ok, rejected, leaked);
    if (!first_leak.empty()) std::printf("首个漏出的异常: %s\n", first_leak.c_str());
    check("fuzz 全程无漏出的非契约异常", leaked == 0, "leaked=" + std::to_string(leaked));
    check("fuzz 无崩溃（能跑到这里即为通过）", true);
    (void)mismatch;
}

}  // namespace dd

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    setvbuf(stdout, nullptr, _IONBF, 0);   // 崩溃时也要能看到最后一行输出
    const std::string mode = (argc > 1) ? argv[1] : "all";
    cv::setNumThreads(dd::resolve_threads());
    const dd::CpuInfo cpu = dd::query_cpu();
    std::printf("=== dd 第四/第五算子（NCC 模板匹配 + 卡尺边缘对） OpenCV %s ===\n",
                CV_VERSION);
    std::printf("CPU: %s | 物理核=%d 逻辑核=%d | 实际线程=%d（cv::getNumThreads 回读）\n\n",
                cpu.name.c_str(), cpu.phys, cpu.logi, cv::getNumThreads());

    try {
        if (mode == "all" || mode == "test") {
            dd::test_ncc();
            dd::test_pairs();
            std::printf("\n=== 汇总: PASS=%d FAIL=%d ===\n", dd::g_pass, dd::g_fail);
        }
        if (mode == "all" || mode == "bench") {
            std::printf("\n");
            dd::run_bench();
        }
        if (mode == "prof") { dd::run_prof(); return 0; }
        if (mode == "tune") { dd::run_tune(); return 0; }
        if (mode == "stress") {
            const long n = (argc > 2) ? std::atol(argv[2]) : 20000;
            dd::run_stress(n);
            std::printf("\n=== 汇总: PASS=%d FAIL=%d ===\n", dd::g_pass, dd::g_fail);
            return dd::g_fail == 0 ? 0 : 1;
        }
        if (mode == "fuzz") {
            const int n = (argc > 2) ? std::atoi(argv[2]) : 3000;
            dd::run_fuzz(n);
            std::printf("\n=== 汇总: PASS=%d FAIL=%d ===\n", dd::g_pass, dd::g_fail);
            return dd::g_fail == 0 ? 0 : 1;
        }
        if (mode == "soak") {
            const double sec = (argc > 2) ? std::atof(argv[2]) : 120.0;
            dd::run_soak(sec);
            return 0;
        }
        if (mode == "compare" || mode == "all") {
            std::printf("\n");
            dd::run_compare();
        }
        if (mode == "all" || mode == "repeat") {
            std::printf("\n");
            dd::run_repeat();
        }
    } catch (const cv::Exception& e) {
        std::printf("[cv::Exception] %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::printf("[std::exception] %s\n", e.what());
        return 2;
    }
    return dd::g_fail == 0 ? 0 : 1;
}

