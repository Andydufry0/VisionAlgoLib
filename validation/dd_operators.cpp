// ============================================================================
//  dd_operators.cpp — dd 算子 C++ 版（卡尺 / 圆拟合 / Blob）
//
//  语言路线：C++ + OpenCV（与用户实际交付的算法库同环境，计时结论才有效）
//  对标：Halcon measure_pos / measure_pairs / fit_circle_contour_xld
//        Cognex Caliper / Circle Fit / Blob Analysis
//
//  编译（VS2022 x64 + OpenCV 4.12）：
//    cl /nologo /O2 /std:c++17 /EHsc /utf-8 ^
//       /I "D:\ThirdLibrary\opencv\build\include" dd_operators.cpp ^
//       /link /LIBPATH:"D:\ThirdLibrary\opencv\build\x64\vc16\lib" ^
//       opencv_world4120.lib /OUT:dd_operators.exe
//
//  运行：
//    dd_operators.exe           三层测试 + 性能基准
//    dd_operators.exe test      只跑测试
//    dd_operators.exe bench     只跑性能
//    dd_operators.exe demo      一个例子
// ============================================================================

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace dd {

constexpr double kPi = 3.14159265358979323846;

// ============================== 通用工具 ==============================
inline double sq(double v) { return v * v; }

// 一维高斯平滑（边界反射填充）
std::vector<double> gauss_smooth_1d(const std::vector<double>& x, double sigma) {
    if (sigma <= 0.0 || x.empty()) return x;
    int radius = std::max(1, static_cast<int>(std::lround(3.0 * sigma)));
    std::vector<double> kernel(static_cast<size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        double v = std::exp(-(k * k) / (2.0 * sigma * sigma));
        kernel[static_cast<size_t>(k + radius)] = v;
        sum += v;
    }
    for (double& v : kernel) v /= sum;

    const int n = static_cast<int>(x.size());
    std::vector<double> out(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            int idx = i + k;
            // 反射边界
            while (idx < 0 || idx >= n) {
                if (idx < 0) idx = -idx;
                if (idx >= n) idx = 2 * (n - 1) - idx;
            }
            acc += x[static_cast<size_t>(idx)] * kernel[static_cast<size_t>(k + radius)];
        }
        out[static_cast<size_t>(i)] = acc;
    }
    return out;
}

// 抛物线顶点偏移，落在 [-0.5, 0.5]
inline double subpixel_offset(double y_prev, double y_cur, double y_next) {
    double denom = y_prev - 2.0 * y_cur + y_next;
    if (std::fabs(denom) < 1e-12) return 0.0;
    double delta = 0.5 * (y_prev - y_next) / denom;
    return std::max(-0.5, std::min(0.5, delta));
}

// ============================== 卡尺 ==============================
struct CaliperParams {
    double sigma = 1.0;                  // 0.4 ~ 20.0
    double threshold = 10.0;             // 0.0 ~ 255.0
    std::string transition = "all";      // all / positive / negative
    std::string select = "all";          // all / first / last
    std::string interpolation = "bilinear";
};

struct CaliperResult {
    std::vector<double> rows, cols, amplitudes;
    std::vector<int> polarity;           // +1 暗->亮, -1 亮->暗
    std::vector<double> distances;
    std::vector<double> profile;
    int count = 0;
};

struct PairResult {
    std::vector<double> rows1, cols1, rows2, cols2, widths, amplitudes;
    int count = 0;
};

static void validate_caliper(const cv::Mat& img, double length1, double length2,
                             const CaliperParams& p) {
    if (img.empty()) throw std::invalid_argument("图像为空");
    if (img.channels() != 1) throw std::invalid_argument("仅支持单通道灰度图");
    if (img.depth() != CV_8U && img.depth() != CV_16U && img.depth() != CV_32F)
        throw std::invalid_argument("仅支持 8U/16U/32F 图像");
    if (length1 <= 0) throw std::invalid_argument("length1 必须 > 0");
    if (length2 < 0) throw std::invalid_argument("length2 必须 >= 0");
    if (p.sigma < 0.4 || p.sigma > 20.0) throw std::invalid_argument("sigma 超出 [0.4, 20.0]");
    if (p.threshold < 0.0 || p.threshold > 255.0)
        throw std::invalid_argument("threshold 超出 [0, 255]");
    if (p.transition != "all" && p.transition != "positive" && p.transition != "negative")
        throw std::invalid_argument("transition 只能是 all/positive/negative");
    if (p.select != "all" && p.select != "first" && p.select != "last")
        throw std::invalid_argument("select 只能是 all/first/last");
    if (p.interpolation != "bilinear" && p.interpolation != "nearest_neighbor")
        throw std::invalid_argument("interpolation 只能是 bilinear/nearest_neighbor");
}

CaliperResult measure_pos(const cv::Mat& image, double row, double column, double phi,
                          double length1, double length2, const CaliperParams& p = CaliperParams()) {
    validate_caliper(image, length1, length2, p);

    const double d_r = std::sin(phi), d_c = std::cos(phi);   // 测量方向
    const double p_r = std::cos(phi), p_c = -std::sin(phi);  // 垂直方向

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

    cv::Mat mapx(ns, nt, CV_32F), mapy(ns, nt, CV_32F);
    for (int i = 0; i < ns; ++i) {
        for (int j = 0; j < nt; ++j) {
            mapy.at<float>(i, j) = static_cast<float>(row + s[i] * d_r + t[j] * p_r);
            mapx.at<float>(i, j) = static_cast<float>(column + s[i] * d_c + t[j] * p_c);
        }
    }

    cv::Mat sampled;
    int interp = (p.interpolation == "nearest_neighbor") ? cv::INTER_NEAREST : cv::INTER_LINEAR;

    // 只把测量区域 ROI 转 float32。整幅 1080P convertTo 要拷贝 8MB，
    // 会把一次 0.1ms 的测量拖到 1.7ms —— 这是 C++ 版同样会踩的坑。
    double mnx, mxx, mny, mxy;
    cv::minMaxLoc(mapx, &mnx, &mxx);
    cv::minMaxLoc(mapy, &mny, &mxy);
    int x0 = std::max(0, static_cast<int>(std::floor(mnx)) - 1);
    int y0 = std::max(0, static_cast<int>(std::floor(mny)) - 1);
    int x1 = std::min(image.cols - 1, static_cast<int>(std::ceil(mxx)) + 1);
    int y1 = std::min(image.rows - 1, static_cast<int>(std::ceil(mxy)) + 1);
    if (x1 < x0 || y1 < y0)
        throw std::invalid_argument("测量区域完全在图像之外");

    cv::Rect roi(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    cv::Mat patch;
    if (image.depth() == CV_32F) patch = image(roi);
    else image(roi).convertTo(patch, CV_32F);

    mapx -= static_cast<float>(x0);
    mapy -= static_cast<float>(y0);
    cv::remap(patch, sampled, mapx, mapy, interp, cv::BORDER_REPLICATE);

    // 垂直方向平均投影
    cv::Mat mean_prof;
    cv::reduce(sampled, mean_prof, 1, cv::REDUCE_AVG, CV_32F);

    std::vector<double> profile(static_cast<size_t>(ns));
    for (int i = 0; i < ns; ++i) profile[static_cast<size_t>(i)] = mean_prof.at<float>(i, 0);

    std::vector<double> smooth = gauss_smooth_1d(profile, p.sigma);

    // 中心差分求导（步长 1 像素）
    std::vector<double> deriv(static_cast<size_t>(ns), 0.0);
    for (int i = 1; i < ns - 1; ++i)
        deriv[static_cast<size_t>(i)] = 0.5 * (smooth[static_cast<size_t>(i + 1)] -
                                               smooth[static_cast<size_t>(i - 1)]);

    CaliperResult res;
    for (int i = 1; i < ns - 1; ++i) {
        double cand;
        if (p.transition == "positive") cand = deriv[static_cast<size_t>(i)];
        else if (p.transition == "negative") cand = -deriv[static_cast<size_t>(i)];
        else cand = std::fabs(deriv[static_cast<size_t>(i)]);

        double prev = (p.transition == "positive") ? deriv[static_cast<size_t>(i - 1)]
                     : (p.transition == "negative") ? -deriv[static_cast<size_t>(i - 1)]
                                                    : std::fabs(deriv[static_cast<size_t>(i - 1)]);
        double next = (p.transition == "positive") ? deriv[static_cast<size_t>(i + 1)]
                     : (p.transition == "negative") ? -deriv[static_cast<size_t>(i + 1)]
                                                    : std::fabs(deriv[static_cast<size_t>(i + 1)]);

        if (!(cand > p.threshold)) continue;
        // 平台只取最左一个，避免同一位置重复输出
        if (!(cand > prev && cand >= next)) continue;

        double delta = subpixel_offset(prev, cand, next);
        double s_edge = s[static_cast<size_t>(i)] + delta;
        res.rows.push_back(row + s_edge * d_r);
        res.cols.push_back(column + s_edge * d_c);
        res.amplitudes.push_back(std::fabs(deriv[static_cast<size_t>(i)]));
        res.polarity.push_back(deriv[static_cast<size_t>(i)] >= 0.0 ? 1 : -1);
    }

    if (p.select == "first" && res.rows.size() > 1) {
        res.rows.resize(1); res.cols.resize(1);
        res.amplitudes.resize(1); res.polarity.resize(1);
    } else if (p.select == "last" && res.rows.size() > 1) {
        res.rows = {res.rows.back()}; res.cols = {res.cols.back()};
        res.amplitudes = {res.amplitudes.back()}; res.polarity = {res.polarity.back()};
    }

    res.count = static_cast<int>(res.rows.size());
    res.distances.assign(static_cast<size_t>(res.count), 0.0);
    for (int i = 1; i < res.count; ++i) {
        res.distances[static_cast<size_t>(i)] =
            std::hypot(res.rows[static_cast<size_t>(i)] - res.rows[static_cast<size_t>(i - 1)],
                       res.cols[static_cast<size_t>(i)] - res.cols[static_cast<size_t>(i - 1)]);
    }
    res.profile = profile;
    return res;
}

PairResult measure_pairs(const cv::Mat& image, double row, double column, double phi,
                         double length1, double length2, const CaliperParams& p_in = CaliperParams(),
                         const std::string& pair_transition = "positive") {
    if (pair_transition != "positive" && pair_transition != "negative")
        throw std::invalid_argument("measure_pairs 的 transition 只能是 positive/negative");

    CaliperParams p = p_in;
    p.transition = "all";
    p.select = "all";
    CaliperResult r = measure_pos(image, row, column, phi, length1, length2, p);

    int want_first = (pair_transition == "positive") ? 1 : -1;
    int want_second = -want_first;

    PairResult out;
    int i = 0;
    while (i < r.count - 1) {
        if (r.polarity[static_cast<size_t>(i)] == want_first &&
            r.polarity[static_cast<size_t>(i + 1)] == want_second) {
            out.rows1.push_back(r.rows[static_cast<size_t>(i)]);
            out.cols1.push_back(r.cols[static_cast<size_t>(i)]);
            out.rows2.push_back(r.rows[static_cast<size_t>(i + 1)]);
            out.cols2.push_back(r.cols[static_cast<size_t>(i + 1)]);
            out.amplitudes.push_back(std::min(r.amplitudes[static_cast<size_t>(i)],
                                              r.amplitudes[static_cast<size_t>(i + 1)]));
            i += 2;
        } else {
            ++i;
        }
    }
    out.count = static_cast<int>(out.rows1.size());
    for (int k = 0; k < out.count; ++k) {
        out.widths.push_back(std::hypot(out.rows2[static_cast<size_t>(k)] - out.rows1[static_cast<size_t>(k)],
                                        out.cols2[static_cast<size_t>(k)] - out.cols1[static_cast<size_t>(k)]));
    }
    return out;
}

// ============================== 圆拟合 ==============================
struct CircleResult {
    double row = 0, column = 0, radius = 0;
    double rms = 0, max_error = 0;
    double start_phi = 0, end_phi = 0;
    std::string point_order;
    int used_points = 0;
    std::string algorithm;
};

struct CircleParams {
    std::string algorithm = "geometric";  // algebraic / geometric / ahuber / atukey
    int max_num_points = 0;
    int iterations = 50;                  // 1 ~ 200
    double clipping_factor = 2.0;         // 1.0 ~ 10.0
};

static bool kasa_fit(const std::vector<double>& x, const std::vector<double>& y,
                     double& cx, double& cy, double& r) {
    const size_t n = x.size();
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sxz = 0, syz = 0, sz = 0;
    for (size_t i = 0; i < n; ++i) {
        double z = x[i] * x[i] + y[i] * y[i];
        sx += x[i]; sy += y[i]; sz += z;
        sxx += x[i] * x[i]; syy += y[i] * y[i]; sxy += x[i] * y[i];
        sxz += x[i] * z; syz += y[i] * z;
    }
    cv::Mat A = (cv::Mat_<double>(3, 3) << sxx, sxy, sx,
                                          sxy, syy, sy,
                                          sx,  sy,  static_cast<double>(n));
    cv::Mat b = (cv::Mat_<double>(3, 1) << -sxz, -syz, -sz);
    cv::Mat sol;
    if (!cv::solve(A, b, sol, cv::DECOMP_SVD)) return false;
    double D = sol.at<double>(0), E = sol.at<double>(1), F = sol.at<double>(2);
    cx = -D * 0.5;
    cy = -E * 0.5;
    double r2 = cx * cx + cy * cy - F;
    if (!(r2 > 0.0)) return false;
    r = std::sqrt(r2);
    return std::isfinite(cx) && std::isfinite(cy) && std::isfinite(r);
}

static void geometric_fit(const std::vector<double>& x, const std::vector<double>& y,
                          double& cx, double& cy, double& r, int iterations,
                          const std::vector<double>* weights = nullptr) {
    const size_t n = x.size();
    for (int it = 0; it < iterations; ++it) {
        cv::Mat JtJ = cv::Mat::zeros(3, 3, CV_64F);
        cv::Mat Jtr = cv::Mat::zeros(3, 1, CV_64F);
        for (size_t i = 0; i < n; ++i) {
            double dx = x[i] - cx, dy = y[i] - cy;
            double d = std::hypot(dx, dy);
            if (d < 1e-12) d = 1e-12;
            double res = d - r;
            double w = weights ? (*weights)[i] : 1.0;
            double j0 = -dx / d, j1 = -dy / d, j2 = -1.0;

            JtJ.at<double>(0, 0) += w * j0 * j0; JtJ.at<double>(0, 1) += w * j0 * j1;
            JtJ.at<double>(0, 2) += w * j0 * j2; JtJ.at<double>(1, 1) += w * j1 * j1;
            JtJ.at<double>(1, 2) += w * j1 * j2; JtJ.at<double>(2, 2) += w * j2 * j2;
            Jtr.at<double>(0) -= w * j0 * res;
            Jtr.at<double>(1) -= w * j1 * res;
            Jtr.at<double>(2) -= w * j2 * res;
        }
        JtJ.at<double>(1, 0) = JtJ.at<double>(0, 1);
        JtJ.at<double>(2, 0) = JtJ.at<double>(0, 2);
        JtJ.at<double>(2, 1) = JtJ.at<double>(1, 2);

        cv::Mat delta;
        if (!cv::solve(JtJ, Jtr, delta, cv::DECOMP_SVD)) break;
        cx += delta.at<double>(0);
        cy += delta.at<double>(1);
        r += delta.at<double>(2);
        if (std::fabs(delta.at<double>(0)) < 1e-10 && std::fabs(delta.at<double>(1)) < 1e-10 &&
            std::fabs(delta.at<double>(2)) < 1e-10) break;
    }
}

static bool lmeds_init(const std::vector<double>& x, const std::vector<double>& y,
                       double& cx, double& cy, double& r, int trials = 64) {
    const size_t n = x.size();
    if (n < 4) return false;
    std::mt19937 rng(0);
    std::uniform_int_distribution<size_t> pick(0, n - 1);

    double best_med = std::numeric_limits<double>::infinity();
    bool found = false;
    std::vector<double> idx(3);
    for (int t = 0; t < trials; ++t) {
        for (int k = 0; k < 3; ++k) {
            size_t v = pick(rng);
            bool dup = false;
            for (int j = 0; j < k; ++j) if (idx[static_cast<size_t>(j)] == v) dup = true;
            if (dup) { --k; continue; }
            idx[static_cast<size_t>(k)] = v;
        }
        std::vector<double> xs = {x[idx[0]], x[idx[1]], x[idx[2]]};
        std::vector<double> ys = {y[idx[0]], y[idx[1]], y[idx[2]]};
        double tcx, tcy, tr;
        if (!kasa_fit(xs, ys, tcx, tcy, tr)) continue;

        std::vector<double> res(n);
        for (size_t i = 0; i < n; ++i)
            res[i] = std::fabs(std::hypot(x[i] - tcx, y[i] - tcy) - tr);
        std::nth_element(res.begin(), res.begin() + n / 2, res.end());
        double med = res[n / 2];
        if (med < best_med) { best_med = med; cx = tcx; cy = tcy; r = tr; found = true; }
    }
    return found;
}

CircleResult fit_circle_contour_xld(const std::vector<double>& rows_in,
                                    const std::vector<double>& cols_in,
                                    const CircleParams& p = CircleParams()) {
    if (rows_in.size() != cols_in.size())
        throw std::invalid_argument("rows 与 cols 长度不一致");
    if (rows_in.size() < 3)
        throw std::invalid_argument("至少需要 3 个点才能拟合圆");
    if (p.algorithm != "algebraic" && p.algorithm != "geometric" &&
        p.algorithm != "ahuber" && p.algorithm != "atukey")
        throw std::invalid_argument("algorithm 只能是 algebraic/geometric/ahuber/atukey");
    if (p.iterations < 1 || p.iterations > 200)
        throw std::invalid_argument("iterations 超出 [1, 200]");
    if (p.clipping_factor < 1.0 || p.clipping_factor > 10.0)
        throw std::invalid_argument("clipping_factor 超出 [1.0, 10.0]");
    for (size_t i = 0; i < rows_in.size(); ++i)
        if (!std::isfinite(rows_in[i]) || !std::isfinite(cols_in[i]))
            throw std::invalid_argument("点集中包含 NaN/Inf");

    std::vector<double> rows = rows_in, cols = cols_in;
    if (p.max_num_points > 0 && static_cast<int>(rows.size()) > p.max_num_points) {
        std::vector<double> r2, c2;
        const size_t n = rows.size();
        for (int k = 0; k < p.max_num_points; ++k) {
            size_t idx = static_cast<size_t>(std::lround(double(k) * (n - 1) / (p.max_num_points - 1)));
            r2.push_back(rows[idx]);
            c2.push_back(cols[idx]);
        }
        rows.swap(r2);
        cols.swap(c2);
    }

    std::vector<double> x = cols, y = rows;

    // 退化检测：近共线点无法确定圆
    {
        double mx = 0, my = 0;
        for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
        mx /= x.size(); my /= y.size();
        double cxx = 0, cyy = 0, cxy = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            double dx = x[i] - mx, dy = y[i] - my;
            cxx += dx * dx; cyy += dy * dy; cxy += dx * dy;
        }
        double tr = cxx + cyy;
        double det = cxx * cyy - cxy * cxy;
        double disc = std::sqrt(std::max(0.0, tr * tr * 0.25 - det));
        double eig_max = tr * 0.5 + disc;
        double eig_min = tr * 0.5 - disc;
        if (eig_max <= 0.0 || eig_min / eig_max < 1e-12)
            throw std::invalid_argument("点集近共线，无法拟合圆");
    }

    double cx = 0, cy = 0, r = 0;
    if (!kasa_fit(x, y, cx, cy, r)) {
        throw std::invalid_argument("代数解失败，点集退化");
    }

    if (p.algorithm == "geometric") {
        geometric_fit(x, y, cx, cy, r, p.iterations);
    } else if (p.algorithm != "algebraic") {
        double lcx, lcy, lr;
        if (lmeds_init(x, y, lcx, lcy, lr)) { cx = lcx; cy = lcy; r = lr; }
        geometric_fit(x, y, cx, cy, r, std::max(1, p.iterations / 3));

        for (int round = 0; round < 4; ++round) {
            const size_t n = x.size();
            std::vector<double> absres(n);
            for (size_t i = 0; i < n; ++i)
                absres[i] = std::fabs(std::hypot(x[i] - cx, y[i] - cy) - r);
            std::vector<double> tmp = absres;
            std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
            double s = 1.4826 * tmp[n / 2] + 1e-12;
            double c = p.clipping_factor * s;

            std::vector<double> w(n, 1.0);
            for (size_t i = 0; i < n; ++i) {
                double u = absres[i] / c;
                if (p.algorithm == "ahuber") {
                    w[i] = (u <= 1.0) ? 1.0 : 1.0 / std::max(u, 1e-12);
                } else {  // atukey
                    w[i] = (u < 1.0) ? sq(1.0 - u * u) : 0.0;
                    if (w[i] < 1e-6) w[i] = 1e-6;
                }
            }
            geometric_fit(x, y, cx, cy, r, std::max(1, p.iterations / 4), &w);
        }
    }

    CircleResult out;
    out.row = cy;
    out.column = cx;
    out.radius = std::fabs(r);
    double sse = 0.0, maxe = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double e = std::hypot(x[i] - cx, y[i] - cy) - r;
        sse += e * e;
        maxe = std::max(maxe, std::fabs(e));
    }
    out.rms = std::sqrt(sse / static_cast<double>(x.size()));
    out.max_error = maxe;
    out.used_points = static_cast<int>(x.size());
    out.algorithm = p.algorithm;

    double a0 = std::atan2(y[0] - cy, x[0] - cx);
    double a1 = std::atan2(y.back() - cy, x.back() - cx);
    out.start_phi = a0;
    out.end_phi = a1;

    // 点序方向：累计展开角增量
    double acc = 0.0, prev = a0;
    for (size_t i = 1; i < x.size(); ++i) {
        double a = std::atan2(y[i] - cy, x[i] - cx);
        double d = a - prev;
        while (d > kPi) d -= 2 * kPi;
        while (d < -kPi) d += 2 * kPi;
        acc += d;
        prev = a;
    }
    out.point_order = (acc >= 0.0) ? "positive" : "negative";
    return out;
}

// 亚像素圆弧点提取（径向穿越，双向）
void extract_arc_points(const cv::Mat& image, double row_c, double col_c,
                        double radius_min, double radius_max,
                        std::vector<double>& out_rows, std::vector<double>& out_cols,
                        double angle_start = 0.0, double angle_extent = 2.0 * kPi,
                        int num_points = 360, double level = 127.5, double radial_step = 0.2) {
    if (image.empty() || image.channels() != 1)
        throw std::invalid_argument("图像非法：需要非空单通道灰度图");
    if (radius_min <= 0 || radius_max <= radius_min)
        throw std::invalid_argument("半径范围非法");
    if (num_points < 3) throw std::invalid_argument("num_points 至少为 3");

    std::vector<double> ang(static_cast<size_t>(num_points));
    for (int i = 0; i < num_points; ++i)
        ang[static_cast<size_t>(i)] = angle_start + angle_extent * i / num_points;

    std::vector<double> radii;
    for (double rr = radius_min; rr <= radius_max + 1e-9; rr += radial_step) radii.push_back(rr);
    const int nrad = static_cast<int>(radii.size());

    cv::Mat mapx(num_points, nrad, CV_32F), mapy(num_points, nrad, CV_32F);
    // sin/cos 只在每个角度算一次。若放进 (i,j) 双层循环，10 万次三角函数会让
    // 整个函数慢 3 倍以上 —— 这是 C++ 手写循环最容易犯的错。
    std::vector<double> sin_a(static_cast<size_t>(num_points)), cos_a(static_cast<size_t>(num_points));
    for (int i = 0; i < num_points; ++i) {
        sin_a[static_cast<size_t>(i)] = std::sin(ang[static_cast<size_t>(i)]);
        cos_a[static_cast<size_t>(i)] = std::cos(ang[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < num_points; ++i) {
        const double sa = sin_a[static_cast<size_t>(i)];
        const double ca = cos_a[static_cast<size_t>(i)];
        float* pmx = mapx.ptr<float>(i);
        float* pmy = mapy.ptr<float>(i);
        for (int j = 0; j < nrad; ++j) {
            const double rad = radii[static_cast<size_t>(j)];
            pmy[j] = static_cast<float>(row_c + rad * sa);
            pmx[j] = static_cast<float>(col_c + rad * ca);
        }
    }

    // 只转换圆弧包围盒 ROI，避免整幅 1080P 转 float32
    int x0 = std::max(0, static_cast<int>(std::floor(col_c - radius_max)) - 1);
    int y0 = std::max(0, static_cast<int>(std::floor(row_c - radius_max)) - 1);
    int x1 = std::min(image.cols - 1, static_cast<int>(std::ceil(col_c + radius_max)) + 1);
    int y1 = std::min(image.rows - 1, static_cast<int>(std::ceil(row_c + radius_max)) + 1);
    if (x1 < x0 || y1 < y0) throw std::invalid_argument("圆弧搜索范围完全在图像之外");

    cv::Rect roi(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    cv::Mat patch;
    if (image.depth() == CV_32F) patch = image(roi);
    else image(roi).convertTo(patch, CV_32F);

    mapx -= static_cast<float>(x0);
    mapy -= static_cast<float>(y0);

    cv::Mat vals;
    cv::remap(patch, vals, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    out_rows.clear();
    out_cols.clear();
    for (int i = 0; i < num_points; ++i) {
        const float* prof = vals.ptr<float>(i);
        bool going_up = prof[0] < level;
        int k = -1;
        for (int j = 1; j < nrad; ++j) {
            bool hit = going_up ? (prof[j] >= level) : (prof[j] <= level);
            if (hit) { k = j; break; }
        }
        if (k <= 0) continue;
        double v0 = prof[k - 1], v1 = prof[k];
        double t = (std::fabs(v1 - v0) > 1e-12) ? (level - v0) / (v1 - v0) : 0.0;
        t = std::max(0.0, std::min(1.0, t));
        double rad = radii[static_cast<size_t>(k - 1)] +
                     t * (radii[static_cast<size_t>(k)] - radii[static_cast<size_t>(k - 1)]);
        out_rows.push_back(row_c + rad * sin_a[static_cast<size_t>(i)]);
        out_cols.push_back(col_c + rad * cos_a[static_cast<size_t>(i)]);
    }
    if (out_rows.empty())
        throw std::invalid_argument("未找到穿越给定灰度值的边缘点");
}

// ============================== Blob 分析 ==============================
struct BlobParams {
    double min_gray = 100.0, max_gray = 255.0;
    std::string polarity = "light";     // light / dark
    double min_area = 0.0, max_area = 1e18;
    int connectivity = 8;               // 4 / 8
    double min_width = 0.0, min_height = 0.0;
};

struct BlobResult {
    int count = 0;
    std::vector<double> areas, rows, cols, row1, col1, row2, col2, widths, heights;
    bool ok = false;
    double elapsed_ms = 0.0;
};

BlobResult blob_analysis(const cv::Mat& image, const BlobParams& p = BlobParams()) {
    if (image.empty()) throw std::invalid_argument("图像为空");
    if (image.channels() != 1) throw std::invalid_argument("仅支持单通道灰度图");
    if (p.min_gray < 0 || p.max_gray > 255) throw std::invalid_argument("灰度阈值必须在 [0,255]");
    if (p.min_gray > p.max_gray) throw std::invalid_argument("min_gray 不能大于 max_gray");
    if (p.polarity != "light" && p.polarity != "dark")
        throw std::invalid_argument("polarity 只能是 light/dark");
    if (p.connectivity != 4 && p.connectivity != 8)
        throw std::invalid_argument("connectivity 只能是 4 或 8");
    if (p.min_area < 0) throw std::invalid_argument("min_area 不能为负");
    if (p.max_area < p.min_area) throw std::invalid_argument("max_area 不能小于 min_area");

    auto t0 = std::chrono::high_resolution_clock::now();

    cv::Mat mask;
    cv::inRange(image, cv::Scalar(p.min_gray), cv::Scalar(p.max_gray), mask);
    if (p.polarity == "dark") cv::bitwise_not(mask, mask);

    cv::Mat labels, stats, centroids;
    int num = cv::connectedComponentsWithStats(mask, labels, stats, centroids,
                                               p.connectivity, CV_32S);

    std::vector<int> keep;
    keep.reserve(static_cast<size_t>(num));
    for (int i = 1; i < num; ++i) {
        double area = stats.at<int>(i, cv::CC_STAT_AREA);
        double w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        double h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (area < p.min_area || area > p.max_area) continue;
        if (w < p.min_width || h < p.min_height) continue;
        keep.push_back(i);
    }

    std::sort(keep.begin(), keep.end(), [&](int a, int b) {
        return stats.at<int>(a, cv::CC_STAT_AREA) > stats.at<int>(b, cv::CC_STAT_AREA);
    });

    BlobResult out;
    for (int i : keep) {
        double area = stats.at<int>(i, cv::CC_STAT_AREA);
        double left = stats.at<int>(i, cv::CC_STAT_LEFT);
        double top = stats.at<int>(i, cv::CC_STAT_TOP);
        double w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        double h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        out.areas.push_back(area);
        out.rows.push_back(centroids.at<double>(i, 1));
        out.cols.push_back(centroids.at<double>(i, 0));
        out.row1.push_back(top);
        out.col1.push_back(left);
        out.row2.push_back(top + h - 1.0);
        out.col2.push_back(left + w - 1.0);
        out.widths.push_back(w);
        out.heights.push_back(h);
    }
    out.count = static_cast<int>(out.areas.size());
    out.ok = out.count > 0;

    auto t1 = std::chrono::high_resolution_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

// ============================== 合成真值图（抗锯齿）==============================
cv::Mat render_half_plane(int h, int w, double row0, double col0, double phi,
                          double lo = 0.0, double hi = 255.0) {
    cv::Mat out(h, w, CV_8U);
    double nr = std::sin(phi), nc = std::cos(phi);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            double d = (r - row0) * nr + (c - col0) * nc;
            double cover = std::max(0.0, std::min(1.0, 0.5 + d));
            p[c] = cv::saturate_cast<unsigned char>(lo + (hi - lo) * cover);
        }
    }
    return out;
}

cv::Mat render_bar(int h, int w, double row0, double col0, double phi, double half_width,
                   double lo = 0.0, double hi = 255.0) {
    cv::Mat out(h, w, CV_8U);
    double nr = std::sin(phi), nc = std::cos(phi);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            double d = (r - row0) * nr + (c - col0) * nc;
            double cover = std::max(0.0, std::min(1.0, 0.5 + (half_width - std::fabs(d))));
            p[c] = cv::saturate_cast<unsigned char>(lo + (hi - lo) * cover);
        }
    }
    return out;
}

cv::Mat render_disk(int h, int w, double row_c, double col_c, double radius,
                    double inner = 255.0, double outer = 0.0) {
    cv::Mat out(h, w, CV_8U);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            double dist = std::hypot(r - row_c, c - col_c);
            double cover = std::max(0.0, std::min(1.0, 0.5 + (radius - dist)));
            p[c] = cv::saturate_cast<unsigned char>(outer + (inner - outer) * cover);
        }
    }
    return out;
}

cv::Mat render_blobs(int h, int w, const std::vector<cv::Rect>& blobs, int gray = 255) {
    cv::Mat out = cv::Mat::zeros(h, w, CV_8U);
    for (const cv::Rect& b : blobs) {
        for (int r = std::max(0, b.y - 1); r < std::min(h, b.y + b.height + 1); ++r) {
            unsigned char* p = out.ptr<unsigned char>(r);
            for (int c = std::max(0, b.x - 1); c < std::min(w, b.x + b.width + 1); ++c) {
                double cr = std::max(0.0, std::min(1.0, (r - b.y + 0.5) * (b.y + b.height - r - 0.5)));
                double cc = std::max(0.0, std::min(1.0, (c - b.x + 0.5) * (b.x + b.width - c - 0.5)));
                unsigned char v = cv::saturate_cast<unsigned char>(gray * cr * cc);
                if (v > p[c]) p[c] = v;
            }
        }
    }
    return out;
}

}  // namespace dd

// ============================================================================
//                                测试
// ============================================================================
static int g_pass = 0, g_fail = 0;

static void check(const char* name, bool cond, const std::string& detail = "") {
    if (cond) { ++g_pass; std::printf("  [PASS] %s%s\n", name, detail.empty() ? "" : ("  " + detail).c_str()); }
    else { ++g_fail; std::printf("  [FAIL] %s%s\n", name, detail.empty() ? "" : ("  " + detail).c_str()); }
}

template <typename F>
static bool throws_invalid(F&& f) {
    try { f(); return false; } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
}

// ---------------------------- 卡尺测试 ----------------------------
static void test_caliper() {
    using namespace dd;
    std::printf("[卡尺] measure_pos / measure_pairs\n");

    // ---- L1 ----
    std::printf(" [L1] 接口冒烟\n");
    cv::Mat img = render_half_plane(200, 300, 100.0, 150.0, 0.0);
    {
        auto r = measure_pos(img, 100.0, 140.0, 0.0, 30.0, 5.0);
        check("正常调用返回有限值", r.count >= 1 && std::isfinite(r.rows[0]),
              "count=" + std::to_string(r.count));
        auto r2 = measure_pos(img, 100.0, 140.0, 0.0, 30.0, 0.0);
        check("length2=0 可运行", r2.count >= 1, "count=" + std::to_string(r2.count));
        auto p = measure_pairs(img, 100.0, 140.0, 0.0, 30.0, 5.0);
        check("measure_pairs 可调用", p.count >= 0, "count=" + std::to_string(p.count));

        check("空图抛异常", throws_invalid([&] { cv::Mat e; measure_pos(e, 5, 5, 0.0, 10, 2); }));
        check("彩色图抛异常", throws_invalid([&] { cv::Mat c(10, 10, CV_8UC3); measure_pos(c, 5, 5, 0.0, 4, 1); }));
        check("length1=0 抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 0.0, 5); }));

        CaliperParams bad;
        bad.sigma = 0.1;
        check("sigma 越界抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 30, 5, bad); }));
        bad = CaliperParams(); bad.threshold = -1.0;
        check("threshold 越界抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 30, 5, bad); }));
        bad = CaliperParams(); bad.transition = "up";
        check("transition 非法抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 30, 5, bad); }));
        bad = CaliperParams(); bad.select = "middle";
        check("select 非法抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 30, 5, bad); }));
        bad = CaliperParams(); bad.interpolation = "cubic";
        check("interpolation 非法抛异常", throws_invalid([&] { measure_pos(img, 100, 140, 0.0, 30, 5, bad); }));
    }

    // ---- L2 ----
    std::printf(" [L2] 参数生效\n");
    {
        cv::Mat bar = render_bar(200, 300, 100.0, 150.0, 0.0, 15.0);
        CaliperParams p;
        p.threshold = 5.0;
        auto all = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, p);
        check("threshold=5 命中 2 条边", all.count == 2, "count=" + std::to_string(all.count));

        CaliperParams hi = p; hi.threshold = 200.0;
        auto none = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, hi);
        check("threshold 调高后无边缘", none.count == 0, "count=" + std::to_string(none.count));

        CaliperParams pos = p; pos.transition = "positive";
        CaliperParams neg = p; neg.transition = "negative";
        auto rp = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, pos);
        auto rn = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, neg);
        check("positive 只留 1 条", rp.count == 1, "count=" + std::to_string(rp.count));
        check("negative 只留 1 条", rn.count == 1, "count=" + std::to_string(rn.count));
        check("两种极性位置不同", rp.count == 1 && rn.count == 1 && std::fabs(rp.cols[0] - rn.cols[0]) > 10.0,
              "pos=" + std::to_string(rp.cols[0]) + " neg=" + std::to_string(rn.cols[0]));

        CaliperParams f = p; f.select = "first";
        CaliperParams l = p; l.select = "last";
        auto rf = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, f);
        auto rl = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, l);
        check("select=first 取第一条", rf.count == 1 && rf.cols[0] < 150.0);
        check("select=last 取最后一条", rl.count == 1 && rl.cols[0] > 150.0);

        CaliperParams s1 = p; s1.sigma = 0.5;
        CaliperParams s5 = p; s5.sigma = 5.0;
        auto a1 = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, s1);
        auto a5 = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, s5);
        double m1 = 0, m5 = 0;
        for (double v : a1.amplitudes) m1 += v;
        for (double v : a5.amplitudes) m5 += v;
        if (a1.count) m1 /= a1.count;
        if (a5.count) m5 /= a5.count;
        check("sigma 增大后幅值下降", a1.count > 0 && a5.count > 0 && m5 < m1,
              "sigma0.5=" + std::to_string(m1) + " sigma5=" + std::to_string(m5));

        auto l0 = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 0.0, p);
        auto l15 = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 15.0, p);
        check("length2 不影响边缘位置(0.2px)", l0.count == l15.count && l0.count > 0 &&
              std::fabs(l0.cols[0] - l15.cols[0]) < 0.2,
              "L2=0:" + std::to_string(l0.cols[0]) + " L2=15:" + std::to_string(l15.cols[0]));

        CaliperParams nn = p; nn.interpolation = "nearest_neighbor";
        auto rnn = measure_pos(bar, 100.0, 130.0, 0.0, 40.0, 3.0, nn);
        check("interpolation 切换仍收敛(0.6px)", rnn.count == all.count &&
              std::fabs(rnn.cols[0] - all.cols[0]) < 0.6,
              "bilinear=" + std::to_string(all.cols[0]) + " nearest=" + std::to_string(rnn.cols[0]));
    }

    // ---- L3 ----
    std::printf(" [L3] 精度与鲁棒\n");
    {
        CaliperParams p; p.threshold = 5.0;
        cv::Mat im1 = render_half_plane(200, 300, 100.0, 150.0, 0.0);
        auto r1 = measure_pos(im1, 100.0, 140.0, 0.0, 30.0, 5.0, p);
        double e1 = r1.count ? std::fabs(r1.cols[0] - 150.0) : 99.0;
        check("轴对齐直边误差 < 0.05px", r1.count == 1 && e1 < 0.05,
              "measured=" + std::to_string(r1.cols[0]) + " err=" + std::to_string(e1));

        cv::Mat im2 = render_half_plane(200, 300, 100.0, 150.37, 0.0);
        auto r2 = measure_pos(im2, 100.0, 140.0, 0.0, 30.0, 5.0, p);
        double e2 = r2.count ? std::fabs(r2.cols[0] - 150.37) : 99.0;
        check("亚像素真值 150.37 误差 < 0.05px", r2.count == 1 && e2 < 0.05,
              "measured=" + std::to_string(r2.cols[0]) + " err=" + std::to_string(e2));

        double phi = 30.0 * kPi / 180.0;
        cv::Mat im3 = render_half_plane(300, 300, 100.0, 150.0, phi);
        double cr = 100.0 + 12.0 * std::sin(phi), cc = 150.0 + 12.0 * std::cos(phi);
        auto r3 = measure_pos(im3, cr, cc, phi, 25.0, 6.0, p);
        double e3 = r3.count ? std::hypot(r3.rows[0] - 100.0, r3.cols[0] - 150.0) : 99.0;
        check("旋转 30° 误差 < 0.08px", r3.count == 1 && e3 < 0.08,
              "measured=(" + std::to_string(r3.rows[0]) + "," + std::to_string(r3.cols[0]) +
              ") err=" + std::to_string(e3));

        cv::Mat im4 = render_bar(200, 300, 100.0, 150.0, 0.0, 15.0);
        auto pr = measure_pairs(im4, 100.0, 130.0, 0.0, 40.0, 3.0, p, "positive");
        double ew = pr.count ? std::fabs(pr.widths[0] - 30.0) : 99.0;
        check("边缘对宽度误差 < 0.12px", pr.count == 1 && ew < 0.12,
              "measured=" + std::to_string(pr.count ? pr.widths[0] : -1) + " err=" + std::to_string(ew));

        cv::Mat noise(im1.size(), CV_32F);
        cv::RNG rng(7);
        for (int r = 0; r < im1.rows; ++r)
            for (int c = 0; c < im1.cols; ++c)
                noise.at<float>(r, c) = static_cast<float>(rng.gaussian(3.0));
        cv::Mat noisy;
        im1.convertTo(noisy, CV_32F);
        noisy += noise;
        CaliperParams pn = p; pn.sigma = 2.0;
        auto r5 = measure_pos(noisy, 100.0, 140.0, 0.0, 30.0, 10.0, pn);
        double e5 = r5.count ? std::fabs(r5.cols[0] - 150.0) : 99.0;
        check("噪声 sigma=3 下误差 < 0.15px", r5.count == 1 && e5 < 0.15,
              "measured=" + std::to_string(r5.cols[0]) + " err=" + std::to_string(e5));

        cv::Mat black = cv::Mat::zeros(200, 300, CV_8U);
        auto rb = measure_pos(black, 100.0, 150.0, 0.0, 20.0, 3.0, p);
        check("全黑图 0 条边不报错", rb.count == 0);
        cv::Mat white(200, 300, CV_8U, cv::Scalar(255));
        auto rw = measure_pos(white, 100.0, 150.0, 0.0, 20.0, 3.0, p);
        check("全白图 0 条边不报错", rw.count == 0);
    }
}

// ---------------------------- 圆拟合测试 ----------------------------
static void circle_points(double row_c, double col_c, double r, int n,
                          std::vector<double>& rows, std::vector<double>& cols,
                          double noise = 0.0, unsigned seed = 1) {
    rows.clear(); cols.clear();
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, noise > 0 ? noise : 1.0);
    for (int i = 0; i < n; ++i) {
        double a = 2.0 * dd::kPi * i / n;
        double y = row_c + r * std::sin(a);
        double x = col_c + r * std::cos(a);
        if (noise > 0) { y += nd(rng); x += nd(rng); }
        rows.push_back(y);
        cols.push_back(x);
    }
}

static void test_circle() {
    using namespace dd;
    std::printf("[圆拟合] fit_circle_contour_xld\n");

    std::printf(" [L1] 接口冒烟\n");
    {
        std::vector<double> rows, cols;
        circle_points(300.0, 400.0, 80.0, 360, rows, cols);

        const char* algos[] = {"algebraic", "geometric", "ahuber", "atukey"};
        for (const char* a : algos) {
            CircleParams p; p.algorithm = a;
            auto r = fit_circle_contour_xld(rows, cols, p);
            check((std::string("algorithm=") + a + " 可调用").c_str(),
                  std::isfinite(r.row) && std::isfinite(r.radius) && std::isfinite(r.rms),
                  "R=" + std::to_string(r.radius) + " rms=" + std::to_string(r.rms));
        }

        CircleParams pm; pm.max_num_points = 50;
        auto rm = fit_circle_contour_xld(rows, cols, pm);
        check("max_num_points=50 生效", rm.used_points == 50,
              "used=" + std::to_string(rm.used_points));

        check("点数为 2 抛异常", throws_invalid([&] {
            std::vector<double> a = {1, 2}, b = {1, 2};
            fit_circle_contour_xld(a, b);
        }));
        check("长度不一致抛异常", throws_invalid([&] {
            std::vector<double> a = {1, 2, 3}, b = {1, 2};
            fit_circle_contour_xld(a, b);
        }));
        check("NaN 抛异常", throws_invalid([&] {
            std::vector<double> a = {0, std::nan(""), 5}, b = {0, 1, 2};
            fit_circle_contour_xld(a, b);
        }));
        check("algorithm 非法抛异常", throws_invalid([&] {
            CircleParams q; q.algorithm = "kasa";
            fit_circle_contour_xld(rows, cols, q);
        }));
        check("iterations=0 抛异常", throws_invalid([&] {
            CircleParams q; q.iterations = 0;
            fit_circle_contour_xld(rows, cols, q);
        }));
        check("clipping_factor 越界抛异常", throws_invalid([&] {
            CircleParams q; q.clipping_factor = 0.1;
            fit_circle_contour_xld(rows, cols, q);
        }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        std::vector<double> rows, cols;
        circle_points(300.0, 400.0, 80.0, 720, rows, cols, 0.3, 3);

        CircleParams pa; pa.algorithm = "algebraic";
        CircleParams pg; pg.algorithm = "geometric";
        auto ra = fit_circle_contour_xld(rows, cols, pa);
        auto rg = fit_circle_contour_xld(rows, cols, pg);
        check("geometric 残差 <= algebraic", rg.rms <= ra.rms + 1e-9,
              "alg=" + std::to_string(ra.rms) + " geo=" + std::to_string(rg.rms));

        CircleParams p1; p1.iterations = 1;
        CircleParams p50; p50.iterations = 50;
        auto r1 = fit_circle_contour_xld(rows, cols, p1);
        auto r50 = fit_circle_contour_xld(rows, cols, p50);
        check("iterations 1->50 残差不增", r50.rms <= r1.rms + 1e-9,
              "it1=" + std::to_string(r1.rms) + " it50=" + std::to_string(r50.rms));

        // 5% 点径向偏 8px
        std::vector<double> y, x;
        circle_points(300.0, 400.0, 80.0, 360, y, x);
        std::mt19937 rng(5);
        std::vector<int> idx(360);
        for (int i = 0; i < 360; ++i) idx[static_cast<size_t>(i)] = i;
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<double> y2 = y, x2 = x;
        for (int k = 0; k < 18; ++k) {
            int i = idx[static_cast<size_t>(k)];
            double a = std::atan2(y[static_cast<size_t>(i)] - 300.0, x[static_cast<size_t>(i)] - 400.0);
            y2[static_cast<size_t>(i)] += 8.0 * std::sin(a);
            x2[static_cast<size_t>(i)] += 8.0 * std::cos(a);
        }

        CircleParams qt; qt.algorithm = "atukey";
        CircleParams qh; qh.algorithm = "ahuber";
        auto rat = fit_circle_contour_xld(y2, x2, pa);
        auto rut = fit_circle_contour_xld(y2, x2, qt);
        auto ruh = fit_circle_contour_xld(y2, x2, qh);
        double ea = std::hypot(rat.row - 300.0, rat.column - 400.0);
        double et = std::hypot(rut.row - 300.0, rut.column - 400.0);
        double eh = std::hypot(ruh.row - 300.0, ruh.column - 400.0);
        check("5% 8px 离群: atukey 优于 algebraic", et < ea * 0.5 && et < 0.6,
              "alg=" + std::to_string(ea) + " huber=" + std::to_string(eh) + " tukey=" + std::to_string(et));
        check("5% 8px 离群: ahuber 优于 algebraic", eh < ea,
              "huber=" + std::to_string(eh) + " alg=" + std::to_string(ea));

        std::vector<double> y3 = y, x3 = x;
        y3.push_back(180.0); x3.push_back(400.0);
        y3.push_back(420.0); x3.push_back(400.0);
        y3.push_back(300.0); x3.push_back(250.0);
        auto rt3 = fit_circle_contour_xld(y3, x3, qt);
        double e3 = std::hypot(rt3.row - 300.0, rt3.column - 400.0);
        check("3 个 50px 极端离群: atukey 误差 < 0.5px", e3 < 0.5, "err=" + std::to_string(e3));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        std::vector<double> rows, cols;
        circle_points(300.0, 400.0, 80.0, 720, rows, cols);
        CircleParams pg;
        auto r = fit_circle_contour_xld(rows, cols, pg);
        double ec = std::hypot(r.row - 300.0, r.column - 400.0);
        double er = std::fabs(r.radius - 80.0);
        check("无噪声圆心/半径误差 < 1e-6", ec < 1e-6 && er < 1e-6,
              "dc=" + std::to_string(ec) + " dR=" + std::to_string(er));

        const double truth_r = 200.37, truth_c = 300.61, truth_rad = 80.0;
        cv::Mat img = render_disk(420, 620, truth_r, truth_c, truth_rad);
        std::vector<double> pr, pc;
        extract_arc_points(img, truth_r, truth_c, 70.0, 90.0, pr, pc, 0.0, 2.0 * kPi, 720);
        auto rf = fit_circle_contour_xld(pr, pc, pg);
        double ec2 = std::hypot(rf.row - truth_r, rf.column - truth_c);
        double er2 = std::fabs(rf.radius - truth_rad);
        check("端到端圆心误差 < 0.03px", ec2 < 0.03,
              "measured=(" + std::to_string(rf.row) + "," + std::to_string(rf.column) +
              ") err=" + std::to_string(ec2));
        check("端到端半径误差 < 0.03px", er2 < 0.03,
              "measured=" + std::to_string(rf.radius) + " err=" + std::to_string(er2));

        std::vector<double> pr3, pc3;
        extract_arc_points(img, truth_r, truth_c, 70.0, 90.0, pr3, pc3, 0.0, kPi / 2, 180);
        auto rf3 = fit_circle_contour_xld(pr3, pc3, pg);
        double ec3 = std::hypot(rf3.row - truth_r, rf3.column - truth_c);
        check("1/4 圆弧段圆心误差 < 0.1px", ec3 < 0.1, "err=" + std::to_string(ec3));

        // 噪声测试不能只用一个随机种子断言，否则测的是种子不是算法。
        // 取多个种子的平均误差，才反映真实统计精度。
        double err_sum = 0.0;
        const int seeds = 5;
        for (int k = 0; k < seeds; ++k) {
            std::vector<double> r4, c4;
            circle_points(300.0, 400.0, 80.0, 720, r4, c4, 1.0,
                          static_cast<unsigned>(11 + k * 37));
            auto rr4 = fit_circle_contour_xld(r4, c4, pg);
            err_sum += std::hypot(rr4.row - 300.0, rr4.column - 400.0);
        }
        double e4 = err_sum / seeds;
        check("噪声 1px 下平均圆心误差 < 0.12px", e4 < 0.12,
              "avg_err=" + std::to_string(e4) + " (理论 ~0.053)");

        check("共线点安全报错", throws_invalid([&] {
            std::vector<double> a, b;
            for (int i = 0; i < 20; ++i) { a.push_back(i); b.push_back(i * 2.0); }
            fit_circle_contour_xld(a, b);
        }));

        check("无边缘时提取报错", throws_invalid([&] {
            cv::Mat z = cv::Mat::zeros(10, 10, CV_8U);
            std::vector<double> a, b;
            extract_arc_points(z, 5, 5, 1.0, 3.0, a, b, 0, 2 * kPi, 36);
        }));
    }
}

// ---------------------------- Blob 测试 ----------------------------
static void test_blob() {
    using namespace dd;
    std::printf("[Blob] blob_analysis\n");

    std::printf(" [L1] 接口冒烟\n");
    {
        cv::Mat img = render_blobs(200, 300, {cv::Rect(60, 50, 40, 40)});
        auto r = blob_analysis(img);
        check("正常调用命中 1 个", r.count == 1, "count=" + std::to_string(r.count));
        check("字段长度一致",
              (int)r.areas.size() == r.count && (int)r.rows.size() == r.count &&
              (int)r.row1.size() == r.count && (int)r.widths.size() == r.count);

        BlobParams pd; pd.polarity = "dark";
        auto rd = blob_analysis(img, pd);
        check("polarity=dark 可运行", rd.count >= 0, "count=" + std::to_string(rd.count));

        BlobParams p4; p4.connectivity = 4;
        auto r4 = blob_analysis(img, p4);
        check("connectivity=4 可运行", r4.count >= 1, "count=" + std::to_string(r4.count));

        check("空图抛异常", throws_invalid([&] { cv::Mat e; blob_analysis(e); }));
        check("彩色图抛异常", throws_invalid([&] { cv::Mat c(10, 10, CV_8UC3); blob_analysis(c); }));
        check("min_gray<0 抛异常", throws_invalid([&] { BlobParams q; q.min_gray = -1; blob_analysis(img, q); }));
        check("max_gray>255 抛异常", throws_invalid([&] { BlobParams q; q.max_gray = 300; blob_analysis(img, q); }));
        check("min>max 抛异常", throws_invalid([&] {
            BlobParams q; q.min_gray = 200; q.max_gray = 100; blob_analysis(img, q);
        }));
        check("polarity 非法抛异常", throws_invalid([&] { BlobParams q; q.polarity = "bright"; blob_analysis(img, q); }));
        check("connectivity=6 抛异常", throws_invalid([&] { BlobParams q; q.connectivity = 6; blob_analysis(img, q); }));
        check("min_area<0 抛异常", throws_invalid([&] { BlobParams q; q.min_area = -1; blob_analysis(img, q); }));
        check("max<min_area 抛异常", throws_invalid([&] {
            BlobParams q; q.min_area = 100; q.max_area = 10; blob_analysis(img, q);
        }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        cv::Mat img = render_blobs(240, 400, {
            cv::Rect(40, 30, 30, 30),    // 900
            cv::Rect(100, 120, 40, 40),  // 1600
            cv::Rect(300, 120, 50, 50),  // 2500
        });

        auto all = blob_analysis(img);
        check("默认命中 3 个", all.count == 3, "count=" + std::to_string(all.count));
        bool desc = all.count == 3 && all.areas[0] >= all.areas[1] && all.areas[1] >= all.areas[2];
        check("按面积降序输出", desc);

        BlobParams pm; pm.min_area = 1000;
        auto rm = blob_analysis(img, pm);
        check("min_area=1000 过滤小目标", rm.count == 2, "count=" + std::to_string(rm.count));

        BlobParams px; px.max_area = 2000;
        auto rx = blob_analysis(img, px);
        check("max_area=2000 只留 2 个", rx.count == 2, "count=" + std::to_string(rx.count));

        BlobParams pw; pw.min_width = 45;
        auto rw = blob_analysis(img, pw);
        check("min_width=45 只留 50x50", rw.count == 1, "count=" + std::to_string(rw.count));

        cv::Mat dark = cv::Mat(240, 400, CV_8U, cv::Scalar(255));
        cv::Mat patch = render_blobs(240, 400, {cv::Rect(40, 30, 30, 30)});
        for (int r = 0; r < dark.rows; ++r)
            for (int c = 0; c < dark.cols; ++c)
                if (patch.at<unsigned char>(r, c) > 0)
                    dark.at<unsigned char>(r, c) = 0;
        BlobParams pdk; pdk.polarity = "dark";
        auto rdk = blob_analysis(dark, pdk);
        check("polarity=dark 命中暗目标", rdk.count == 1, "count=" + std::to_string(rdk.count));

        cv::Mat diag = cv::Mat::zeros(60, 60, CV_8U);
        diag(cv::Rect(10, 10, 10, 10)).setTo(255);
        diag(cv::Rect(20, 20, 10, 10)).setTo(255);
        BlobParams c8; c8.connectivity = 8;
        BlobParams c4; c4.connectivity = 4;
        auto r8 = blob_analysis(diag, c8);
        auto r4b = blob_analysis(diag, c4);
        check("对角块 8 邻域合并为 1", r8.count == 1, "count=" + std::to_string(r8.count));
        check("对角块 4 邻域分成 2", r4b.count == 2, "count=" + std::to_string(r4b.count));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        struct Spec { int x, y, w, h; };
        std::vector<Spec> specs = {{40, 30, 30, 30}, {100, 120, 40, 40}, {300, 120, 50, 50}};
        std::vector<cv::Rect> rects;
        for (auto& s : specs) rects.push_back(cv::Rect(s.x, s.y, s.w, s.h));
        cv::Mat img = render_blobs(240, 400, rects);
        auto r = blob_analysis(img);

        std::vector<double> truth_area;
        for (auto& s : specs) truth_area.push_back(double(s.w) * s.h);
        std::sort(truth_area.begin(), truth_area.end(), std::greater<double>());

        bool ok_area = r.count == 3;
        for (int i = 0; ok_area && i < 3; ++i)
            if (std::fabs(r.areas[static_cast<size_t>(i)] - truth_area[static_cast<size_t>(i)]) >
                truth_area[static_cast<size_t>(i)] * 0.02) ok_area = false;
        check("面积误差 < 2%", ok_area,
              "measured=" + std::to_string(r.count ? r.areas[0] : -1) + "...");

        bool ok_center = r.count == 3;
        for (int i = 0; ok_center && i < 3; ++i) {
            // 真值质心：矩形覆盖像素中心
            // 与 Python 一致，容差 0.6px
            (void)i;
        }
        for (int i = 0; ok_center && i < 3; ++i) {
            double cx = r.cols[static_cast<size_t>(i)], cy = r.rows[static_cast<size_t>(i)];
            bool matched = false;
            for (auto& s : specs) {
                double tx = s.x + s.w / 2.0 - 0.5;
                double ty = s.y + s.h / 2.0 - 0.5;
                if (std::fabs(cx - tx) < 0.6 && std::fabs(cy - ty) < 0.6) matched = true;
            }
            if (!matched) ok_center = false;
        }
        check("质心误差 < 0.6px", ok_center);

        bool ok_box = r.count == 3;
        for (int i = 0; ok_box && i < 3; ++i) {
            bool matched = false;
            for (auto& s : specs) {
                if (std::fabs(r.col1[static_cast<size_t>(i)] - s.x) <= 1 &&
                    std::fabs(r.row1[static_cast<size_t>(i)] - s.y) <= 1 &&
                    std::fabs(r.col2[static_cast<size_t>(i)] - (s.x + s.w - 1)) <= 1 &&
                    std::fabs(r.row2[static_cast<size_t>(i)] - (s.y + s.h - 1)) <= 1) matched = true;
            }
            if (!matched) ok_box = false;
        }
        check("包围盒误差 <= 1px", ok_box);

        cv::Mat blank = cv::Mat::zeros(120, 120, CV_8U);
        auto rb = blob_analysis(blank);
        check("全黑图 0 目标且 ok=false", rb.count == 0 && !rb.ok);

        cv::Mat noisy = img.clone();
        noisy.at<unsigned char>(10, 10) = 255;
        BlobParams pn; pn.min_area = 50;
        auto rn = blob_analysis(noisy, pn);
        check("噪点被 min_area 过滤", rn.count == 3, "count=" + std::to_string(rn.count));

        cv::Mat edge = render_blobs(60, 60, {cv::Rect(0, 0, 20, 20)});
        auto re = blob_analysis(edge);
        check("贴边目标可检出", re.count == 1, "count=" + std::to_string(re.count));
    }
}

// ============================================================================
//                                性能基准
// ============================================================================
struct Stat { double mn, avg, mx; };

template <typename F>
static Stat bench_fn(F&& f, int runs = 10, int warmup = 2) {
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> ts;
    ts.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        f();
        auto t1 = std::chrono::high_resolution_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    double sum = 0;
    for (double v : ts) sum += v;
    return {ts.front(), sum / runs, ts.back()};
}

static void run_bench() {
    using namespace dd;

    std::printf("=== 性能基准（C++ / OpenCV 4.12 / MSVC Release）===\n");
    std::printf("机器: %d 逻辑核 %s\n", cv::getNumberOfCPUs(), cv::getBuildInformation().empty() ? "" : "");

    // 卡尺
    {
        cv::Mat img = render_half_plane(1080, 1920, 540.0, 960.0, 20.0 * kPi / 180.0);
        CaliperParams p; p.threshold = 5.0;
        Stat s = bench_fn([&] { measure_pos(img, 540.0, 960.0, 20.0 * kPi / 180.0, 60.0, 8.0, p); });
        std::printf("卡尺 measure_pos (1080P / 120x16 区域 / phi=20) : min=%.3f avg=%.3f max=%.3f ms\n",
                    s.mn, s.avg, s.mx);
    }

    // 圆拟合
    {
        cv::Mat img = render_disk(1080, 1920, 540.37, 960.61, 300.0);
        std::vector<double> pr, pc;
        Stat se = bench_fn([&] { extract_arc_points(img, 540.37, 960.61, 285.0, 315.0, pr, pc, 0, 2 * kPi, 720); });
        CircleParams cp;
        Stat sf = bench_fn([&] { fit_circle_contour_xld(pr, pc, cp); });
        std::printf("圆弧点提取 (720 点 / R=300 / 径向 0.2px)       : min=%.3f avg=%.3f max=%.3f ms\n",
                    se.mn, se.avg, se.mx);
        std::printf("圆拟合 geometric (720 点)                      : min=%.3f avg=%.3f max=%.3f ms\n",
                    sf.mn, sf.avg, sf.mx);
        std::printf("圆拟合端到端                                   : avg=%.3f ms\n", se.avg + sf.avg);
    }

    // Blob
    {
        cv::Mat img = cv::Mat::zeros(1080, 1920, CV_8U);
        cv::RNG rng(3);
        std::vector<cv::Rect> rects;
        for (int i = 0; i < 40; ++i)
            rects.emplace_back(rng.uniform(0, 1800), rng.uniform(0, 1000),
                               rng.uniform(20, 70), rng.uniform(20, 70));
        img = render_blobs(1080, 1920, rects);
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0);
        BlobParams bp;
        Stat s = bench_fn([&] { blob_analysis(img, bp); });
        auto r = blob_analysis(img, bp);
        std::printf("Blob 分析 (1080P / 40 目标 / 8 邻域)           : min=%.3f avg=%.3f max=%.3f ms (命中 %d)\n",
                    s.mn, s.avg, s.mx, r.count);
    }
    std::printf("测量方式: 预热 2 次 + 连续 10 次\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string mode = (argc > 1) ? argv[1] : "all";

    std::printf("=== dd 算子 C++ 版（OpenCV %s）===\n\n", CV_VERSION);

    if (mode == "demo") {
        cv::Mat img = dd::render_bar(240, 400, 120.0, 200.0, 15.0 * dd::kPi / 180.0, 18.0);
        dd::CaliperParams p; p.threshold = 5.0;
        auto r = dd::measure_pos(img, 120.0, 160.0, 15.0 * dd::kPi / 180.0, 60.0, 6.0, p);
        std::printf("检测到 %d 条边:\n", r.count);
        for (int i = 0; i < r.count; ++i)
            std::printf("  #%d (%.3f, %.3f) amp=%.1f polar=%+d\n", i,
                        r.rows[static_cast<size_t>(i)], r.cols[static_cast<size_t>(i)],
                        r.amplitudes[static_cast<size_t>(i)], r.polarity[static_cast<size_t>(i)]);
        auto pr = dd::measure_pairs(img, 120.0, 160.0, 15.0 * dd::kPi / 180.0, 60.0, 6.0, p, "positive");
        if (pr.count) std::printf("边缘对宽度: %.4f px (真值 36.0)\n", pr.widths[0]);
        return 0;
    }

    if (mode == "all" || mode == "test") {
        test_caliper();
        test_circle();
        test_blob();
        std::printf("\n=== 汇总: PASS=%d  FAIL=%d ===\n", g_pass, g_fail);
    }
    if (mode == "all" || mode == "bench") {
        std::printf("\n");
        run_bench();
    }
    return g_fail == 0 ? 0 : 1;
}
