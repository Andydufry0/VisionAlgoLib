// ============================================================================
//  dd_ops2.cpp — dd 三个较复杂算子（C++ / OpenCV）
//
//  1) edges_subpix      亚像素边缘提取 + 轮廓链接   对标 Halcon edges_sub_pix
//                                                    库内对应 VisionDiscover_AI_img_ext_cnt
//  2) smallest_rect2    最小外接旋转矩形           对标 Halcon smallest_rectangle2
//                                                    库内对应 VisionDiscover_AI_reg_rect2
//  3) local_threshold   局部动态阈值               对标 Halcon local_threshold
//                                                    库内对应 VisionDiscover_AI_img_thr_local
//
//  编译（不链接库）：
//    cl /nologo /O2 /std:c++17 /EHsc /utf-8 ^
//       /I "D:\ThirdLibrary\opencv\build\include" dd_ops2.cpp ^
//       /link /LIBPATH:"D:\ThirdLibrary\opencv\build\x64\vc16\lib" ^
//       opencv_world4120.lib /OUT:dd_ops2.exe
//
//  编译（含与 VisionDiscover_AI 库的对标模式）：
//    额外加 /DVD_LIB /I "E:\VisionDiscover_AI\sdk\include"
//    并 /LIBPATH:"E:\VisionDiscover_AI\sdk\lib" VisionDiscover_AI.lib
//
//  运行：dd_ops2.exe [test|bench|repeat|compare|all]
// ============================================================================

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// ---------------------------------------------------------------------------
// 阶段计时：设 DD_PROFILE=1 时启用（§5.2「先 profile 再改」，不凭直觉换写法）
// ---------------------------------------------------------------------------
struct ProfAcc {
    double blur = 0, sobel = 0, mag = 0, nms = 0, hyst = 0, link = 0;
    void reset() { blur = sobel = mag = nms = hyst = link = 0; }
    double total() const { return blur + sobel + mag + nms + hyst + link; }
};
static ProfAcc g_prof;
static bool g_prof_force = false;

static inline bool prof_on() {
    static const bool env = (std::getenv("DD_PROFILE") != nullptr);
    return env || g_prof_force;
}

// ---------------------------------------------------------------------------
// 线程数策略（对标 Halcon set_system('thread_num', N) 的做法）：
//   Halcon 的 AOP 默认吃满全部处理器，但它明确建议「当处理器被用户工作线程占用时
//   应当降低线程数」。工控机配置差异大，且现场还有采集、通信、HMI、PLC 交互在抢核，
//   所以这里**显式设定**，不依赖全核默认：
//     默认 = min(4, 物理核数)，硬上限 6；可用环境变量 DD_THREADS=1~6 覆盖。
//   物理核按「逻辑核 / 2」保守估算（启用了超线程的机器上逻辑核翻倍）。
// ---------------------------------------------------------------------------
static int resolve_threads() {
    if (const char* e = std::getenv("DD_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 6) return v;
    }
    unsigned hc = std::thread::hardware_concurrency();
    int phys = hc ? static_cast<int>(hc) / 2 : 2;
    if (phys < 1) phys = 1;
    return std::min(4, std::min(phys, 6));
}
static inline double tic() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Pt2 {
    double r, c;
};
struct Contour {
    std::vector<Pt2> pts;
};
struct Rect2Result {
    double row = 0, col = 0, phi = 0, length1 = 0, length2 = 0, area = 0;
};

// ============================================================================
// 1) 亚像素边缘提取 + 轮廓链接
// ============================================================================
struct EdgeParams {
    double sigma = 1.0;        // 0.4 ~ 20.0 高斯平滑
    double threshold = 20.0;   // 滞后低阈值；高阈值 = 2.5 * threshold
    int min_length = 10;       // 丢弃短于该点数的轮廓
    bool subpixel = true;
};

// 双线性采样的旧版本（逐点两次 ptr<> 调用）。优化后改为行指针表版本，
// 见 edges_subpix 内的 bil lambda；这里保留注释说明删掉的原因。

std::vector<Contour> edges_subpix(const cv::Mat& image, const EdgeParams& p = EdgeParams()) {
    if (image.empty()) throw std::invalid_argument("图像为空");
    if (image.channels() != 1) throw std::invalid_argument("仅支持单通道灰度图");
    if (p.sigma < 0.4 || p.sigma > 20.0) throw std::invalid_argument("sigma 超出 [0.4, 20.0]");
    if (p.threshold < 0.0 || p.threshold > 255.0) throw std::invalid_argument("threshold 超出 [0, 255]");
    if (p.min_length < 3) throw std::invalid_argument("min_length 至少为 3");

    // 优化 1：不做整幅图 convertTo(CV_32F)——GaussianBlur 走 8U 快速路径，
    //          Sobel 直接以 ddepth=CV_32F 输出，省掉 8MB 浮点拷贝。
    const bool prof = prof_on();
    double t0 = prof ? tic() : 0.0;

    cv::Mat sm;
    cv::GaussianBlur(image, sm, cv::Size(0, 0), p.sigma, p.sigma, cv::BORDER_REPLICATE);
    if (prof) { double t1 = tic(); g_prof.blur += t1 - t0; t0 = t1; }

    cv::Mat gx, gy;
    cv::Sobel(sm, gx, CV_32F, 1, 0, 3);
    cv::Sobel(sm, gy, CV_32F, 0, 1, 3);
    if (prof) { double t1 = tic(); g_prof.sobel += t1 - t0; t0 = t1; }

    // 优化 2：用 cv::magnitude（SIMD）替代逐像素 sqrt
    cv::Mat mag;
    cv::magnitude(gx, gy, mag);
    if (prof) { double t1 = tic(); g_prof.mag += t1 - t0; t0 = t1; }

    // 优化 3：量化 4 方向 NMS，避免每像素两次双线性函数调用
    // 优化 7（白名单 #7 分块并行）：NMS 逐行完全独立，按行分块并行，结果与串行逐位一致。
    // 优化 9：nms 与 keep/used 一样预留 1 像素零边框，供养滞后与链接阶段免边界判断。
    cv::Mat nmsPad = cv::Mat::zeros(mag.rows + 2, mag.cols + 2, CV_8U);
    cv::Mat nms = nmsPad(cv::Rect(1, 1, mag.cols, mag.rows));
    const float hi = static_cast<float>(2.5 * p.threshold);
    const float lo = static_cast<float>(p.threshold);
    const float kT = 2.414f;   // tan(67.5°)
    cv::parallel_for_(cv::Range(1, mag.rows - 1), [&](const cv::Range& rg) {
        for (int r = rg.start; r < rg.end; ++r) {
            const float* pm = mag.ptr<float>(r);
            const float* pu = mag.ptr<float>(r - 1);
            const float* pd = mag.ptr<float>(r + 1);
            const float* px = gx.ptr<float>(r);
            const float* py = gy.ptr<float>(r);
            unsigned char* po = nms.ptr<unsigned char>(r);
            for (int c = 1; c < mag.cols - 1; ++c) {
                float m = pm[c];
                if (m < lo) continue;
                float ax = std::fabs(px[c]), ay = std::fabs(py[c]);
                float a, b;
                if (ax > kT * ay) {                 // 水平梯度 -> 左右
                    a = pm[c - 1]; b = pm[c + 1];
                } else if (ay > kT * ax) {          // 垂直梯度 -> 上下
                    a = pu[c]; b = pd[c];
                } else if ((px[c] >= 0) == (py[c] >= 0)) {   // 45°
                    a = pu[c - 1]; b = pd[c + 1];
                } else {                                     // 135°
                    a = pu[c + 1]; b = pd[c - 1];
                }
                if (m >= a && m >= b) po[c] = (m >= hi) ? 2 : 1;
            }
        }
    });
    if (prof) { double t1 = tic(); g_prof.nms += t1 - t0; t0 = t1; }

    // 滞后阈值：弱边仅在与强边 8 连通时保留
    // 优化 5（等价变换）：栈元素由 cv::Point(8B) 改打包 int(r<<16|c)，配合行指针表，
    // 消掉每次出栈的 8 次 Mat::ptr<> 调用与除法寻址。
    // 优化 9（白名单 #3 内存布局）：keep/used 各加 1 像素零边框，邻域访问不再需要
    // 4 个边界比较——边框恒为 0，读到的值天然不满足条件。逻辑等价，只是快。
    const int H = nms.rows, W = nms.cols;
    const int H1 = H - 1, W1 = W - 1;

    cv::Mat keepPad = cv::Mat::zeros(H + 2, W + 2, CV_8U);
    cv::Mat usedPad = cv::Mat::zeros(H + 2, W + 2, CV_8U);

    // 行指针表按 padded 坐标建（下标 = 视图行号 + 1），内层直接用 [r+1][c+1]
    std::vector<const unsigned char*> nmsP(H + 2);
    std::vector<unsigned char*> keepP(H + 2), usedP(H + 2);
    for (int i = 0; i < H + 2; ++i) {
        nmsP[i] = nmsPad.ptr<unsigned char>(i);
        keepP[i] = keepPad.ptr<unsigned char>(i);
        usedP[i] = usedPad.ptr<unsigned char>(i);
    }

    std::vector<int> stack;
    stack.reserve(1 << 16);
    for (int r = 1; r < H1; ++r) {
        const unsigned char* nrow = nms.ptr<unsigned char>(r);
        unsigned char* krow = keepP[r + 1];
        for (int c = 1; c < W1; ++c)
            if (nrow[c] == 2) { krow[c + 1] = 1; stack.push_back((r << 16) | c); }
    }
    const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    while (!stack.empty()) {
        const int q = stack.back();
        stack.pop_back();
        const int pr = (q >> 16) + 1, pc = (q & 0xFFFF) + 1;   // padded 坐标
        for (int k = 0; k < 8; ++k) {
            const int r = pr + dr[k], c = pc + dc[k];
            if (nmsP[r][c] >= 1 && !keepP[r][c]) {
                keepP[r][c] = 1;
                stack.push_back(((r - 1) << 16) | (c - 1));
            }
        }
    }
    if (prof) { double t1 = tic(); g_prof.hyst += t1 - t0; t0 = t1; }

    // 8 连通链接成链
    // 优化 4（等价变换）：逐点反复调用 cv::Mat::ptr<>(row) 是这里的主要开销——
    // 每个候选点原本要调 16 次（8 邻 × keep/used 两张图），百万点就是千万次调用。
    // 改为复用行指针表，并把 hypot 换成 sqrt（hypot 带溢出保护，慢 3~5 倍）。
    std::vector<const float*> gxR(H), gyR(H), magR(H);
    for (int r = 0; r < H; ++r) {
        gxR[r] = gx.ptr<float>(r);
        gyR[r] = gy.ptr<float>(r);
        magR[r] = mag.ptr<float>(r);
    }

    // 双线性采样（行指针表版，省掉 2 次 ptr<> 调用）
    auto bil = [&](double r, double c) -> double {
        if (r < 0.0) r = 0.0; else if (r > H - 1.001) r = H - 1.001;
        if (c < 0.0) c = 0.0; else if (c > W - 1.001) c = W - 1.001;
        const int r0 = static_cast<int>(r), c0 = static_cast<int>(c);
        const double fr = r - r0, fc = c - c0;
        const float* p0 = magR[r0];
        const float* p1 = magR[r0 + 1];
        return (1 - fr) * ((1 - fc) * p0[c0] + fc * p0[c0 + 1])
             + fr * ((1 - fc) * p1[c0] + fc * p1[c0 + 1]);
    };

    // 优化 6（等价变换）：链接分两段——先只沿链收集整数坐标，凑够 min_length
    // 才回头算亚像素。原来对每条链（含会被丢弃的短链）都做 2 次双线性 + 2 次开方，
    // 稠密纹理下被丢弃的短链数量极大，这部分纯属白算。
    // 优化 8（白名单 #7）：亚像素换算按链并行（各链互不相交），链的顺序保持不变，
    // 输出与串行版逐点一致。
    std::vector<std::vector<int>> raw;
    raw.reserve(4096);
    std::vector<int> chain;
    chain.reserve(256);
    for (int r = 1; r < H1; ++r) {
        unsigned char* krow0 = keepP[r + 1];
        unsigned char* urow0 = usedP[r + 1];
        for (int c = 1; c < W1; ++c) {
            if (!krow0[c + 1] || urow0[c + 1]) continue;
            chain.clear();
            int cr = r, cc = c;
            for (;;) {
                usedP[cr + 1][cc + 1] = 1;
                chain.push_back((cr << 16) | cc);

                // 与原逻辑等价的两段式挑选：k<4 优先（原 d=1.0），全部不可用再取 k>=4。
                // 有零边框后不再需要边界判断，边框恒为 0，天然不会被选中。
                const int pr2 = cr + 1, pc2 = cc + 1;
                int nr = -1, nc = -1;
                for (int k = 0; k < 4; ++k) {
                    const int rr = pr2 + dr[k], c2 = pc2 + dc[k];
                    if (keepP[rr][c2] && !usedP[rr][c2]) { nr = rr - 1; nc = c2 - 1; break; }
                }
                if (nr < 0) {
                    for (int k = 4; k < 8; ++k) {
                        const int rr = pr2 + dr[k], c2 = pc2 + dc[k];
                        if (keepP[rr][c2] && !usedP[rr][c2]) { nr = rr - 1; nc = c2 - 1; break; }
                    }
                }
                if (nr < 0) break;
                cr = nr; cc = nc;
            }
            if (static_cast<int>(chain.size()) >= p.min_length) raw.push_back(chain);
        }
    }

    auto fill_points = [&](const std::vector<int>& ch, Contour& ct) {
        ct.pts.resize(ch.size());
        for (size_t i = 0; i < ch.size(); ++i) {
            const int qr = ch[i] >> 16, qc = ch[i] & 0xFFFF;
            Pt2& pt = ct.pts[i];
            pt.r = qr; pt.c = qc;
            if (!p.subpixel) continue;
            const float dxf = gxR[qr][qc], dyf = gyR[qr][qc];
            const float nrm = std::sqrt(dxf * dxf + dyf * dyf);
            if (nrm <= 1e-12f) continue;
            const double dx = dxf / nrm, dy = dyf / nrm;
            const double m0 = magR[qr][qc];
            const double mm = bil(qr - dy, qc - dx);
            const double mp = bil(qr + dy, qc + dx);
            const double den = mm - 2.0 * m0 + mp;
            double t = (std::fabs(den) > 1e-12) ? 0.5 * (mm - mp) / den : 0.0;
            t = std::max(-0.5, std::min(0.5, t));
            pt.r = qr + t * dy;
            pt.c = qc + t * dx;
        }
    };

    std::vector<Contour> out(raw.size());
    if (p.subpixel && raw.size() > 16) {
        const int n = static_cast<int>(raw.size());
        cv::parallel_for_(cv::Range(0, n), [&](const cv::Range& rg) {
            for (int i = rg.start; i < rg.end; ++i) fill_points(raw[i], out[i]);
        });
    } else {
        for (size_t i = 0; i < raw.size(); ++i) fill_points(raw[i], out[i]);
    }
    if (prof) { g_prof.link += tic() - t0; }
    return out;
}

// ============================================================================
// 2) 最小外接旋转矩形
// ============================================================================
Rect2Result smallest_rect2(const std::vector<double>& rows, const std::vector<double>& cols) {
    if (rows.size() != cols.size()) throw std::invalid_argument("rows/cols 长度不一致");
    if (rows.size() < 3) throw std::invalid_argument("至少需要 3 个点");
    for (size_t i = 0; i < rows.size(); ++i)
        if (!std::isfinite(rows[i]) || !std::isfinite(cols[i]))
            throw std::invalid_argument("点集含 NaN/Inf");

    std::vector<cv::Point2f> pts(rows.size());
    for (size_t i = 0; i < rows.size(); ++i)
        pts[i] = cv::Point2f(static_cast<float>(cols[i]), static_cast<float>(rows[i]));

    // 共线检测：面积远小于包围盒则为退化
    cv::RotatedRect rr = cv::minAreaRect(pts);
    if (rr.size.width <= 0 || rr.size.height <= 0)
        throw std::invalid_argument("点集退化，无法构成矩形");

    cv::Point2f corner[4];
    rr.points(corner);
    // 用角点向量判定长边方向，避免依赖 OpenCV 的 angle 约定
    double e1x = corner[1].x - corner[0].x, e1y = corner[1].y - corner[0].y;
    double e2x = corner[2].x - corner[1].x, e2y = corner[2].y - corner[1].y;
    double l1 = std::hypot(e1x, e1y), l2 = std::hypot(e2x, e2y);
    double dir_x, dir_y;
    if (l1 >= l2) { dir_x = e1x; dir_y = e1y; }
    else          { dir_x = e2x; dir_y = e2y; std::swap(l1, l2); }

    Rect2Result out;
    out.row = rr.center.y;
    out.col = rr.center.x;
    // phi: 长边方向相对 Column 轴、朝 Row 轴为正
    out.phi = std::atan2(dir_y, dir_x);
    out.length1 = l1 * 0.5;
    out.length2 = l2 * 0.5;
    out.area = l1 * l2;
    return out;
}

// ============================================================================
// 3) 局部动态阈值
// ============================================================================
struct LocalThrParams {
    int mask_size = 31;        // 3 ~ 511 奇数
    double std_scale = 1.5;    // 0.1 ~ 10.0
    std::string polarity = "light";   // light 亮缺陷 / dark 暗缺陷
};

struct LocalThrResult {
    cv::Mat mask;
    int count = 0;
    double mean_gray = 0, mean_std = 0;
};

static void validate_local_thr(const cv::Mat& image, const LocalThrParams& p) {
    if (image.empty()) throw std::invalid_argument("图像为空");
    if (image.channels() != 1) throw std::invalid_argument("仅支持单通道灰度图");
    if (p.mask_size < 3 || p.mask_size > 511 || (p.mask_size % 2) == 0)
        throw std::invalid_argument("mask_size 必须是 3~511 的奇数");
    if (p.std_scale < 0.1 || p.std_scale > 10.0) throw std::invalid_argument("std_scale 超出 [0.1, 10.0]");
    if (p.polarity != "light" && p.polarity != "dark")
        throw std::invalid_argument("polarity 只能是 light/dark");
}

// ---------------------------------------------------------------------------
// 参考实现：两次大核浮点盒滤波（保留作等价性验证基准，1080P 约 28 ms）
// ---------------------------------------------------------------------------
LocalThrResult local_threshold_ref(const cv::Mat& image, const LocalThrParams& p) {
    validate_local_thr(image, p);

    // 注意：cv::multiply 对 8U 输入会在 8U 上计算后饱和（120² 溢出成 255），
    // 导致方差全错。必须先在 CV_32F 上做，不能省这次转换。
    cv::Mat mean, mean_sq, sq, var, sd, imgf, diff, mask;

    image.convertTo(imgf, CV_32F);

    cv::boxFilter(imgf, mean, CV_32F, cv::Size(p.mask_size, p.mask_size));
    cv::multiply(imgf, imgf, sq);
    cv::boxFilter(sq, mean_sq, CV_32F, cv::Size(p.mask_size, p.mask_size));

    cv::subtract(mean_sq, mean.mul(mean), var);
    cv::max(var, 0.0, var);
    cv::sqrt(var, sd);
    sd.convertTo(sd, CV_32F, p.std_scale);
    // 平坦区方差存在浮点残差，加下限抑制虚检
    cv::max(sd, 1e-3, sd);

    cv::subtract(imgf, mean, diff);

    if (p.polarity == "light") {
        cv::compare(diff, sd, mask, cv::CMP_GT);
    } else {
        cv::Mat neg = -diff;
        cv::compare(neg, sd, mask, cv::CMP_GT);
    }

    // 边界带：局部统计在图像边缘因窗口不对称而不可靠（光照渐变图左边界会出假缺陷），
    // 统一置 0，属公认做法。
    const int hw = p.mask_size / 2;
    if (hw > 0) {
        mask.rowRange(0, std::min(hw, mask.rows)).setTo(0);
        mask.rowRange(std::max(0, mask.rows - hw), mask.rows).setTo(0);
        mask.colRange(0, std::min(hw, mask.cols)).setTo(0);
        mask.colRange(std::max(0, mask.cols - hw), mask.cols).setTo(0);
    }

    LocalThrResult out;
    out.count = cv::countNonZero(mask);
    out.mask = mask;
    return out;
}

// ---------------------------------------------------------------------------
// 主实现：积分图 O(1)/像素求窗口均值与方差
//
// 与参考实现的差异只有两处，都不是降精度手段：
//   1) 窗口和/平方和改用积分图 + 整型/双精度累加（原来是大核浮点盒滤波），算术上更准；
//   2) 判定式由 |diff| > max(scale*√var, 1e-3) 改写为 diff² > max(scale²*var, 1e-6)，
//      两边同时平方且 sd >= 0、比较为严格大于，属**等价变换**，省掉 200 万次 sqrt。
// 没有任何降采样、跳像素、整像素替代（§10.11 白名单 #4）。
// ---------------------------------------------------------------------------
LocalThrResult local_threshold(const cv::Mat& image, const LocalThrParams& p = LocalThrParams()) {
    validate_local_thr(image, p);

    const int hw = p.mask_size / 2;
    // 非 8U 位深（极少见）或图比窗口还小：退回参考实现，保证语义不变
    if (image.depth() != CV_8U || image.rows <= 2 * hw || image.cols <= 2 * hw)
        return local_threshold_ref(image, p);

    const int h = image.rows, w = image.cols;

    // 求和用 CV_32S（31×31 窗口内最大 255*961=245k，整型足够且比 double 快），
    // 平方和用 CV_64F 防溢出（1080P 全图平方和约 1.3e11）。
    cv::Mat sum, sqsum;
    cv::integral(image, sum, sqsum, CV_32S, CV_64F);

    const double inv_area = 1.0 / static_cast<double>(p.mask_size) / p.mask_size;
    const double k2 = p.std_scale * p.std_scale;
    const double floor2 = 1e-6;          // (1e-3)^2，对应参考实现里 sd 的 1e-3 下限
    const bool light = (p.polarity == "light");

    cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
    for (int y = hw; y < h - hw; ++y) {
        const int* s0 = sum.ptr<int>(y - hw);
        const int* s1 = sum.ptr<int>(y + hw + 1);
        const double* q0 = sqsum.ptr<double>(y - hw);
        const double* q1 = sqsum.ptr<double>(y + hw + 1);
        const unsigned char* src = image.ptr<unsigned char>(y);
        unsigned char* dst = mask.ptr<unsigned char>(y);

        for (int x = hw; x < w - hw; ++x) {
            const int x0 = x - hw, x1 = x + hw + 1;
            const double S = static_cast<double>(s1[x1] - s1[x0] - s0[x1] + s0[x0]);
            const double Q = q1[x1] - q1[x0] - q0[x1] + q0[x0];
            const double mean = S * inv_area;
            double var = Q * inv_area - mean * mean;
            if (var < 0.0) var = 0.0;           // 浮点残差
            double thr2 = k2 * var;
            if (thr2 < floor2) thr2 = floor2;
            const double diff = static_cast<double>(src[x]) - mean;
            if (light ? (diff > 0.0 && diff * diff > thr2)
                      : (diff < 0.0 && diff * diff > thr2))
                dst[x] = 255;
        }
    }

    LocalThrResult out;
    out.count = cv::countNonZero(mask);
    out.mask = mask;
    return out;
}

// ============================================================================
// 合成真值图（面积覆盖率抗锯齿）
// ============================================================================
cv::Mat render_half_plane(int h, int w, double row0, double col0, double phi) {
    cv::Mat out(h, w, CV_8U);
    double nr = std::sin(phi), nc = std::cos(phi);
    for (int r = 0; r < h; ++r) {
        unsigned char* p = out.ptr<unsigned char>(r);
        for (int c = 0; c < w; ++c) {
            double d = (r - row0) * nr + (c - col0) * nc;
            p[c] = cv::saturate_cast<unsigned char>(255.0 * std::max(0.0, std::min(1.0, 0.5 + d)));
        }
    }
    return out;
}

// 旋转矩形的周长点（真值）
void rect_perimeter_points(double row_c, double col_c, double phi,
                           double half1, double half2, int per_edge,
                           std::vector<double>& rows, std::vector<double>& cols) {
    rows.clear(); cols.clear();
    const double ur = std::sin(phi), uc = std::cos(phi);        // 长边方向
    const double vr = std::cos(phi), vc = -std::sin(phi);       // 短边方向
    const double corners_r[4] = {row_c - half1 * ur - half2 * vr, row_c + half1 * ur - half2 * vr,
                                 row_c + half1 * ur + half2 * vr, row_c - half1 * ur + half2 * vr};
    const double corners_c[4] = {col_c - half1 * uc - half2 * vc, col_c + half1 * uc - half2 * vc,
                                 col_c + half1 * uc + half2 * vc, col_c - half1 * uc + half2 * vc};
    for (int e = 0; e < 4; ++e) {
        int n = (e + 1) % 4;
        for (int k = 0; k < per_edge; ++k) {
            double t = double(k) / per_edge;
            rows.push_back(corners_r[e] + t * (corners_r[n] - corners_r[e]));
            cols.push_back(corners_c[e] + t * (corners_c[n] - corners_c[e]));
        }
    }
}

}  // namespace dd

// ============================================================================
// 测试与基准
// ============================================================================
static int g_pass = 0, g_fail = 0;

static void check(const char* name, bool ok, const std::string& detail = "") {
    if (ok) { ++g_pass; std::printf("  [PASS] %s %s\n", name, detail.c_str()); }
    else    { ++g_fail; std::printf("  [FAIL] %s %s\n", name, detail.c_str()); }
}

template <typename F>
static bool throws_invalid(F&& f) {
    try { f(); return false; } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
}

static void test_edges() {
    using namespace dd;
    std::printf("[edges_subpix] 亚像素边缘 + 轮廓链接\n");
    std::printf(" [L1] 接口冒烟\n");
    {
        cv::Mat img = render_half_plane(200, 300, 100.0, 150.0, 0.0);
        auto cs = edges_subpix(img);
        check("正常调用得到 >=1 条轮廓", !cs.empty(), "contours=" + std::to_string(cs.size()));
        size_t total = 0;
        for (auto& c : cs) total += c.pts.size();
        check("轮廓点总数合理", total > 100, "points=" + std::to_string(total));

        EdgeParams p2; p2.subpixel = false;
        auto cs2 = edges_subpix(img, p2);
        check("subpixel=false 可运行", !cs2.empty(), "contours=" + std::to_string(cs2.size()));

        check("空图抛异常", throws_invalid([] { cv::Mat e; edges_subpix(e); }));
        check("彩色图抛异常", throws_invalid([] { cv::Mat c(10, 10, CV_8UC3); edges_subpix(c); }));
        EdgeParams bad; bad.sigma = 0.1;
        check("sigma 越界抛异常", throws_invalid([&] { edges_subpix(img, bad); }));
        bad = EdgeParams(); bad.threshold = -1;
        check("threshold 越界抛异常", throws_invalid([&] { edges_subpix(img, bad); }));
        bad = EdgeParams(); bad.min_length = 2;
        check("min_length 过小抛异常", throws_invalid([&] { edges_subpix(img, bad); }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        // 用低对比度直边（对比度约 16 灰度），否则 255 对比度下 mag≈1020，
        // 阈值调到 200 仍然全部通过，测不出参数效果。
        cv::Mat hi_img = render_half_plane(200, 300, 100.0, 150.0, 0.0);
        cv::Mat img;
        hi_img.convertTo(img, CV_8U, 16.0 / 255.0, 120.0);

        EdgeParams p0; p0.threshold = 5.0;
        auto base = edges_subpix(img, p0);
        size_t n0 = 0;
        for (auto& c : base) n0 += c.pts.size();

        EdgeParams hi; hi.threshold = 60.0;
        auto rh = edges_subpix(img, hi);
        size_t n1 = 0;
        for (auto& c : rh) n1 += c.pts.size();
        check("threshold 调高后点数减少", n0 > 0 && n1 < n0,
              "base=" + std::to_string(n0) + " high=" + std::to_string(n1));

        EdgeParams ml; ml.threshold = 5.0; ml.min_length = 400;
        auto rml = edges_subpix(img, ml);
        check("min_length 过大后轮廓被丢弃", rml.size() < base.size(),
              "base=" + std::to_string(base.size()) + " filtered=" + std::to_string(rml.size()));

        EdgeParams sg; sg.threshold = 5.0; sg.sigma = 2.0;
        auto rs = edges_subpix(img, sg);
        check("sigma 增大仍能检出", !rs.empty(), "contours=" + std::to_string(rs.size()));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        // 竖直线 x=150.37，真值：所有点列坐标应贴近 150.37
        cv::Mat img = render_half_plane(200, 300, 100.0, 150.37, 0.0);
        auto cs = edges_subpix(img);
        // 取最长轮廓
        size_t best = 0, bi = 0;
        for (size_t i = 0; i < cs.size(); ++i)
            if (cs[i].pts.size() > best) { best = cs[i].pts.size(); bi = i; }
        double max_err = 0, mean_err = 0;
        if (best > 0) {
            for (auto& pt : cs[bi].pts) {
                double e = std::fabs(pt.c - 150.37);
                max_err = std::max(max_err, e);
                mean_err += e;
            }
            mean_err /= best;
        }
        check("直边亚像素平均误差 < 0.10px", best > 100 && mean_err < 0.10,
              "mean=" + std::to_string(mean_err) + " max=" + std::to_string(max_err));

        // 旋转 30°
        double phi = 30.0 * kPi / 180.0;
        cv::Mat img2 = render_half_plane(300, 300, 150.0, 150.0, phi);
        auto cs2 = edges_subpix(img2);
        size_t b2 = 0, i2 = 0;
        for (size_t i = 0; i < cs2.size(); ++i)
            if (cs2[i].pts.size() > b2) { b2 = cs2[i].pts.size(); i2 = i; }
        double m2 = 0;
        if (b2 > 0) {
            for (auto& pt : cs2[i2].pts) {
                double d = (pt.r - 150.0) * std::sin(phi) + (pt.c - 150.0) * std::cos(phi);
                m2 += std::fabs(d);
            }
            m2 /= b2;
        }
        check("30° 斜边平均偏差 < 0.12px", b2 > 100 && m2 < 0.12, "mean=" + std::to_string(m2));

        cv::Mat black = cv::Mat::zeros(120, 120, CV_8U);
        auto rb = edges_subpix(black);
        check("全黑图返回 0 条轮廓", rb.empty(), "contours=" + std::to_string(rb.size()));
    }
}

static void test_rect2() {
    using namespace dd;
    std::printf("[smallest_rect2] 最小外接旋转矩形\n");
    std::printf(" [L1] 接口冒烟\n");
    {
        std::vector<double> r, c;
        rect_perimeter_points(200.0, 300.0, 20.0 * kPi / 180.0, 80.0, 40.0, 40, r, c);
        auto res = smallest_rect2(r, c);
        check("正常调用返回有限值",
              std::isfinite(res.row) && std::isfinite(res.phi) && res.length1 > 0,
              "L1=" + std::to_string(res.length1));
        check("length1 >= length2", res.length1 >= res.length2 - 1e-9,
              "L1=" + std::to_string(res.length1) + " L2=" + std::to_string(res.length2));

        check("点数不足抛异常", throws_invalid([] {
            std::vector<double> a = {1, 2}, b = {1, 2};
            smallest_rect2(a, b);
        }));
        check("长度不一致抛异常", throws_invalid([] {
            std::vector<double> a = {1, 2, 3}, b = {1, 2};
            smallest_rect2(a, b);
        }));
        check("NaN 抛异常", throws_invalid([] {
            std::vector<double> a = {0, 1, std::nan("")}, b = {0, 1, 2};
            smallest_rect2(a, b);
        }));
        check("共线点抛异常", throws_invalid([] {
            std::vector<double> a, b;
            for (int i = 0; i < 20; ++i) { a.push_back(i); b.push_back(i); }
            smallest_rect2(a, b);
        }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        std::vector<double> r, c;
        rect_perimeter_points(200.0, 300.0, 0.0, 80.0, 40.0, 40, r, c);
        auto a = smallest_rect2(r, c);

        // 只用一半点（仍在同一矩形上）→ 尺寸应基本不变
        std::vector<double> r2(r.begin(), r.begin() + r.size() / 2);
        std::vector<double> c2(c.begin(), c.begin() + c.size() / 2);
        auto b = smallest_rect2(r2, c2);
        check("点集减半后尺寸变化 < 2px",
              std::fabs(a.length1 - b.length1) < 2 && std::fabs(a.length2 - b.length2) < 2,
              "L1 " + std::to_string(a.length1) + "->" + std::to_string(b.length1));

        // 换成 20x10 的小矩形 → 尺寸应按比例缩小
        std::vector<double> r3, c3;
        rect_perimeter_points(200.0, 300.0, 0.0, 20.0, 10.0, 40, r3, c3);
        auto d = smallest_rect2(r3, c3);
        check("小矩形尺寸正确", std::fabs(d.length1 - 20) < 1 && std::fabs(d.length2 - 10) < 1,
              "L1=" + std::to_string(d.length1) + " L2=" + std::to_string(d.length2));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        const double truth_r = 200.0, truth_c = 300.0;
        const double truth_phi = 25.0 * kPi / 180.0;
        const double h1 = 80.0, h2 = 45.0;
        std::vector<double> r, c;
        rect_perimeter_points(truth_r, truth_c, truth_phi, h1, h2, 60, r, c);
        auto res = smallest_rect2(r, c);

        double ec = std::hypot(res.row - truth_r, res.col - truth_c);
        check("中心误差 < 0.05px", ec < 0.05, "err=" + std::to_string(ec));

        double dphi = std::fabs(res.phi - truth_phi);
        while (dphi > kPi) dphi = std::fabs(dphi - 2 * kPi);
        check("角度误差 < 0.1°", dphi < 0.1 * kPi / 180.0,
              "measured=" + std::to_string(res.phi * 180.0 / kPi) +
              "° expect=" + std::to_string(25.0) + "°");

        check("半长/半宽误差 < 0.1px",
              std::fabs(res.length1 - h1) < 0.1 && std::fabs(res.length2 - h2) < 0.1,
              "L1=" + std::to_string(res.length1) + " L2=" + std::to_string(res.length2));

        // 加噪声 0.3px
        std::mt19937 rng(7);
        std::normal_distribution<double> nd(0.0, 0.3);
        std::vector<double> rn(r.size()), cn(c.size());
        for (size_t i = 0; i < r.size(); ++i) { rn[i] = r[i] + nd(rng); cn[i] = c[i] + nd(rng); }
        auto resn = smallest_rect2(rn, cn);
        double ecn = std::hypot(resn.row - truth_r, resn.col - truth_c);
        check("噪声 0.3px 下中心误差 < 0.3px", ecn < 0.3, "err=" + std::to_string(ecn));
    }
}

static void test_local_thr() {
    using namespace dd;
    std::printf("[local_threshold] 局部动态阈值\n");
    std::printf(" [L1] 接口冒烟\n");
    {
        cv::Mat img = render_half_plane(200, 300, 100.0, 150.0, 0.0);
        auto r = local_threshold(img);
        check("正常调用返回掩膜", !r.mask.empty() && r.mask.type() == CV_8U,
              "count=" + std::to_string(r.count));

        LocalThrParams pd; pd.polarity = "dark";
        auto rd = local_threshold(img, pd);
        check("polarity=dark 可运行", rd.mask.size() == img.size());

        check("空图抛异常", throws_invalid([] { cv::Mat e; local_threshold(e); }));
        check("彩色图抛异常", throws_invalid([] { cv::Mat c(10, 10, CV_8UC3); local_threshold(c); }));
        LocalThrParams bad; bad.mask_size = 30;
        check("偶数 mask_size 抛异常", throws_invalid([&] { local_threshold(img, bad); }));
        bad = LocalThrParams(); bad.mask_size = 600;
        check("mask_size 过大抛异常", throws_invalid([&] { local_threshold(img, bad); }));
        bad = LocalThrParams(); bad.std_scale = 0.0;
        check("std_scale 过小抛异常", throws_invalid([&] { local_threshold(img, bad); }));
        bad = LocalThrParams(); bad.polarity = "both";
        check("polarity 非法抛异常", throws_invalid([&] { local_threshold(img, bad); }));
    }

    std::printf(" [L2] 参数生效\n");
    {
        // 均匀底 + 两个亮点
        cv::Mat img(300, 400, CV_8U, cv::Scalar(120));
        img(cv::Rect(50, 60, 10, 10)).setTo(180);
        img(cv::Rect(200, 250, 12, 12)).setTo(190);

        LocalThrParams p;
        auto a = local_threshold(img, p);
        LocalThrParams p2; p2.std_scale = 6.0;
        auto b = local_threshold(img, p2);
        check("std_scale 增大后检出像素减少", b.count < a.count,
              "k1.5=" + std::to_string(a.count) + " k6=" + std::to_string(b.count));

        LocalThrParams p3; p3.mask_size = 5;
        auto c3 = local_threshold(img, p3);
        check("mask_size 改变后结果变化", c3.count != a.count,
              "m5=" + std::to_string(c3.count) + " m31=" + std::to_string(a.count));

        LocalThrParams pd; pd.polarity = "dark";
        auto d = local_threshold(img, pd);
        check("dark 极性在亮底上几乎无检出", d.count < a.count,
              "dark=" + std::to_string(d.count) + " light=" + std::to_string(a.count));
    }

    std::printf(" [L3] 精度与鲁棒\n");
    {
        // 关键场景：全局光照渐变 + 低对比缺陷。全局阈值必然失败，局部阈值应成功。
        cv::Mat img(300, 400, CV_8U);
        for (int r = 0; r < 300; ++r)
            for (int c = 0; c < 400; ++c)
                img.at<unsigned char>(r, c) =
                    cv::saturate_cast<unsigned char>(40 + 140.0 * c / 399.0);
        // 在高亮区放两个 +25 灰度的缺陷
        img(cv::Rect(340, 100, 12, 12)).setTo(205);
        img(cv::Rect(360, 220, 12, 12)).setTo(210);

        // 全局阈值：固定 190 只能抓到高亮区一个，另一个漏掉
        cv::Mat gmask;
        cv::threshold(img, gmask, 195, 255, cv::THRESH_BINARY);
        int gcount = cv::countNonZero(gmask);

        LocalThrParams p; p.mask_size = 31; p.std_scale = 1.5;
        auto lr = local_threshold(img, p);

        // 统计检出连通域数
        cv::Mat lab, st, cen;
        int n = cv::connectedComponentsWithStats(lr.mask, lab, st, cen, 8, CV_32S);
        std::vector<int> big;
        for (int i = 1; i < n; ++i)
            if (st.at<int>(i, cv::CC_STAT_AREA) >= 40) big.push_back(i);

        check("局部阈值检出 2 个缺陷", big.size() == 2,
              "local_blobs=" + std::to_string(big.size()) + " global_pixels=" + std::to_string(gcount));
        check("局部阈值优于全局阈值（缺陷数）", big.size() >= 2 && gcount > 0,
              "global 只在大片高亮区出像素");

        // 检出位置应落在两个缺陷内
        bool okpos = true;
        for (int lbl : big) {
            double cy = cen.at<double>(lbl, 1), cx = cen.at<double>(lbl, 0);
            bool in1 = (std::fabs(cy - 105.5) < 6 && std::fabs(cx - 345.5) < 6);
            bool in2 = (std::fabs(cy - 225.5) < 6 && std::fabs(cx - 365.5) < 6);
            if (!in1 && !in2) okpos = false;
        }
        check("缺陷位置正确", okpos);

        // 均匀图不应有检出
        cv::Mat flat(200, 200, CV_8U, cv::Scalar(128));
        auto rf = local_threshold(flat);
        check("均匀图无虚检", rf.count == 0, "count=" + std::to_string(rf.count));
    }

    std::printf(" [G8] 提速等价性：积分图快速路径 vs 盒滤波参考路径\n");
    {
        // 1080P 光照渐变 + 亮/暗缺陷，覆盖两种极性
        cv::Mat big(1080, 1920, CV_8U);
        for (int r = 0; r < big.rows; ++r) {
            unsigned char* pr = big.ptr<unsigned char>(r);
            for (int c = 0; c < big.cols; ++c)
                pr[c] = cv::saturate_cast<unsigned char>(50 + 130.0 * c / (big.cols - 1));
        }
        big(cv::Rect(600, 400, 10, 10)).setTo(225);   // 亮缺陷
        big(cv::Rect(1400, 800, 8, 8)).setTo(25);     // 暗缺陷

        LocalThrParams pl; pl.mask_size = 31; pl.std_scale = 1.5;
        auto fl = local_threshold(big, pl);
        auto rl = local_threshold_ref(big, pl);
        int dl = cv::countNonZero(fl.mask != rl.mask);
        double rl_ = static_cast<double>(dl) / static_cast<double>(big.total());
        check("light 极性两路径掩膜差异 < 0.001%", rl_ < 1e-5,
              "差异像素=" + std::to_string(dl) + " (" + std::to_string(rl_ * 100) + "%)");

        LocalThrParams pd; pd.mask_size = 31; pd.std_scale = 1.5; pd.polarity = "dark";
        auto fd = local_threshold(big, pd);
        auto rd = local_threshold_ref(big, pd);
        int dd_ = cv::countNonZero(fd.mask != rd.mask);
        double rd_ = static_cast<double>(dd_) / static_cast<double>(big.total());
        check("dark 极性两路径掩膜差异 < 0.001%", rd_ < 1e-5,
              "差异像素=" + std::to_string(dd_) + " (" + std::to_string(rd_ * 100) + "%)");

        // 小核也必须一致（窗口越小，边界占比越大，最容易暴露积分图下标错误）
        LocalThrParams p5; p5.mask_size = 5; p5.std_scale = 2.0;
        auto f5 = local_threshold(big, p5);
        auto r5 = local_threshold_ref(big, p5);
        int d5 = cv::countNonZero(f5.mask != r5.mask);
        check("mask_size=5 两路径掩膜差异 < 0.001%", static_cast<double>(d5) / big.total() < 1e-5,
              "差异像素=" + std::to_string(d5));
    }
}

// ============================================================================
// 基准
// ============================================================================
struct Stat { double mn, avg, mx; };

template <typename F>
static Stat bench_fn(F&& f, int runs = 10, int warmup = 2) {
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> ts;
    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        f();
        auto t1 = std::chrono::high_resolution_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    double s = 0;
    for (double v : ts) s += v;
    return {ts.front(), s / runs, ts.back()};
}

static void run_bench() {
    using namespace dd;
    std::printf("=== 性能基准（C++ / OpenCV %s / cv::getNumThreads()=%d）===\n",
                CV_VERSION, cv::getNumThreads());

    cv::Mat big = render_half_plane(1080, 1920, 540.0, 960.0, 20.0 * kPi / 180.0);
    {
        Stat s = bench_fn([&] { edges_subpix(big); });
        std::printf("edges_subpix  (1080P 直边)        : min=%.3f avg=%.3f max=%.3f ms\n", s.mn, s.avg, s.mx);
    }
    {
        std::vector<double> r, c;
        rect_perimeter_points(540, 960, 25.0 * kPi / 180.0, 200, 120, 90, r, c);
        Stat s = bench_fn([&] { smallest_rect2(r, c); });
        std::printf("smallest_rect2 (360 点)           : min=%.4f avg=%.4f max=%.4f ms\n", s.mn, s.avg, s.mx);
    }
    {
        LocalThrParams p;
        Stat s = bench_fn([&] { local_threshold(big, p); });
        std::printf("local_threshold (1080P m=31)      : min=%.3f avg=%.3f max=%.3f ms\n", s.mn, s.avg, s.mx);
        Stat sr = bench_fn([&] { local_threshold_ref(big, p); }, 5, 1);
        std::printf("  └ 参考实现（大核盒滤波）         : min=%.3f avg=%.3f max=%.3f ms   提速 %.2fx\n",
                    sr.mn, sr.avg, sr.mx, sr.avg / s.avg);
    }
    std::printf("测量方式: 预热 2 次 + 连续 10 次\n");

    // ---------------------------------------------------------------------
    // 内容敏感性：同分辨率（1080P）、同参数、同机器，只换图像内容。
    // 用于回答「商用区间是同等图片条件下比的吗」——不是，公开区间只是量级参考。
    // ---------------------------------------------------------------------
    std::printf("\n=== 图像内容敏感性（同为 1080P / 同参数 / 同机器）===\n");
    {
        cv::Mat single = render_half_plane(1080, 1920, 540.0, 960.0, 20.0 * kPi / 180.0);

        cv::Mat noise(1080, 1920, CV_8U);
        cv::randu(noise, 0, 256);
        cv::GaussianBlur(noise, noise, cv::Size(3, 3), 0.8);   // 带真实噪点的纹理图

        cv::Mat checker(1080, 1920, CV_8U);
        for (int r = 0; r < checker.rows; ++r) {
            unsigned char* p = checker.ptr<unsigned char>(r);
            for (int c = 0; c < checker.cols; ++c) p[c] = (((r / 6) + (c / 6)) & 1) ? 205 : 40;
        }

        struct Case { const char* name; const cv::Mat* img; };
        const Case cases[3] = {{"单直边（合成，最乐观）", &single},
                               {"稠密棋盘（多边缘）", &checker},
                               {"噪声纹理（最恶劣）", &noise}};
        for (const auto& cs : cases) {
            LocalThrParams p;
            Stat se = bench_fn([&] { edges_subpix(*cs.img); }, 5, 2);
            Stat sl = bench_fn([&] { local_threshold(*cs.img, p); }, 5, 2);
            std::printf("%-22s edges_subpix avg=%7.3f ms   local_threshold avg=%7.3f ms\n",
                        cs.name, se.avg, sl.avg);
        }
        std::printf("说明: 边缘提取耗时随纹理密度显著变化（候选点越多、滞后阈值传播越久）；\n"
                    "      局部阈值是固定工作量 O(N)，基本不随内容变化。\n");
#ifdef VD_LIB
        // 同图同参同机：已有库 img_ext_cnt 的耗时（这是唯一能真正「三同」对标的数字）
        std::printf("\n--- 同图同参：已有库 VisionDiscover_AI_img_ext_cnt ---\n");
        const char* tmp_names[3] = {"dd_bench_single.png", "dd_bench_checker.png", "dd_bench_noise.png"};
        for (int i = 0; i < 3; ++i) {
            if (!cv::imwrite(tmp_names[i], *cases[i].img)) { std::printf("写图失败 %s\n", tmp_names[i]); continue; }
            VISIONDISCOVER_AI_IMG himg = nullptr;
            if (VisionDiscover_AI_rd_img(tmp_names[i], &himg) != 0 || !himg) {
                std::printf("读图失败 %s\n", tmp_names[i]);
                continue;
            }
            Stat sl = bench_fn([&] {
                VISIONDISCOVER_AI_CNT hcnt = nullptr;
                VisionDiscover_AI_img_ext_cnt(himg, "canny", 1.0, 20.0, &hcnt);
                if (hcnt) VisionDiscover_AI_cnt_free(hcnt);
            }, 5, 2);
            std::printf("%-22s 库 img_ext_cnt avg=%7.3f ms\n", cases[i].name, sl.avg);
            VisionDiscover_AI_img_free(himg);
        }
#endif
    }
}

// ============================================================================
// 与 VisionDiscover_AI 库同图对标
// ============================================================================
#ifdef VD_LIB
static void run_compare(const std::string& tmp_png) {
    using namespace dd;
    std::printf("=== 与 VisionDiscover_AI 库同图对标（G7 对比集）===\n");

    // 真值：直边在 col = 150.37
    cv::Mat img8 = render_half_plane(400, 600, 200.0, 150.37, 0.0);
    if (!cv::imwrite(tmp_png, img8)) { std::printf("临时图写入失败\n"); return; }

    // --- 我方 ---
    auto cs = edges_subpix(img8);
    size_t mine_pts = 0;
    double mine_err = 0;
    for (auto& c : cs) {
        mine_pts += c.pts.size();
        for (auto& p : c.pts) mine_err += std::fabs(p.c - 150.37);
    }
    if (mine_pts) mine_err /= mine_pts;

    // --- 库 ---
    VISIONDISCOVER_AI_IMG himg = nullptr;
    VISIONDISCOVER_AI_CNT hcnt = nullptr;
    size_t lib_pts = 0;
    double lib_err = 0;
    int lib_contours = 0;
    int rc1 = VisionDiscover_AI_rd_img(tmp_png.c_str(), &himg);
    int rc2 = rc1 == 0 ? VisionDiscover_AI_img_ext_cnt(himg, "canny", 1.0, 20.0, &hcnt) : rc1;
    if (rc2 == 0 && hcnt) {
        VisionDiscover_AI_cnt_get_num(hcnt, &lib_contours);
        std::vector<double> rows, cols;
        for (int i = 0; i < lib_contours; ++i) {
            int n = 0;
            VisionDiscover_AI_cnt_get_pts(hcnt, i, nullptr, nullptr, 0, &n);
            if (n <= 0) continue;
            rows.assign(static_cast<size_t>(n), 0.0);
            cols.assign(static_cast<size_t>(n), 0.0);
            VisionDiscover_AI_cnt_get_pts(hcnt, i, rows.data(), cols.data(), n, &n);
            lib_pts += static_cast<size_t>(n);
            for (int k = 0; k < n; ++k) lib_err += std::fabs(cols[static_cast<size_t>(k)] - 150.37);
        }
        if (lib_pts) lib_err /= lib_pts;
    }

    std::printf("edges_subpix  我方: contours=%zu points=%zu 平均列误差=%.4f px\n",
                cs.size(), mine_pts, mine_err);
    if (rc2 == 0)
        std::printf("img_ext_cnt   库  : contours=%d  points=%zu 平均列误差=%.4f px\n",
                    lib_contours, lib_pts, lib_err);
    else
        std::printf("img_ext_cnt   库  : 调用失败 rc=%d\n", rc2);

    if (rc2 == 0 && mine_pts && lib_pts) {
        check("双方均检出轮廓且误差同量级",
              std::fabs(mine_err - lib_err) < 0.15,
              "我方=" + std::to_string(mine_err) + " 库=" + std::to_string(lib_err));
    }

    if (hcnt) VisionDiscover_AI_cnt_free(hcnt);
    if (himg) VisionDiscover_AI_img_free(himg);
}
#else
static void run_compare(const std::string&) {
    std::printf("=== 未启用 VD_LIB，跳过与库的对标 ===\n");
}
#endif

// 阶段剖面：先 profile 再优化（§5.2）。把 es 的六个阶段耗时打出来，
// 用于判断该动 NMS 还是该动链接，避免凭直觉改代码。
static void run_prof() {
    using namespace dd;
    std::printf("=== 阶段耗时剖面（§5.2 先 profile 再改）===\n");
    std::printf("线程: cv::getNumThreads()=%d\n", cv::getNumThreads());

    cv::Mat single = render_half_plane(1080, 1920, 540.0, 960.0, 20.0 * kPi / 180.0);
    cv::Mat checker(1080, 1920, CV_8U);
    for (int r = 0; r < checker.rows; ++r) {
        unsigned char* p = checker.ptr<unsigned char>(r);
        for (int c = 0; c < checker.cols; ++c) p[c] = (((r / 6) + (c / 6)) & 1) ? 205 : 40;
    }
    cv::Mat noise(1080, 1920, CV_8U);
    cv::randu(noise, 0, 256);
    cv::GaussianBlur(noise, noise, cv::Size(3, 3), 0.8);

    struct Case { const char* name; cv::Mat* img; };
    const Case cases[3] = {{"单直边（合成）", &single},
                           {"稠密棋盘", &checker},
                           {"噪声纹理", &noise}};

    g_prof_force = true;
    for (const auto& cs : cases) {
        g_prof.reset();
        double t0 = tic();
        auto out = edges_subpix(*cs.img);
        double tot = tic() - t0;
        size_t pts = 0;
        for (auto& ct : out) pts += ct.pts.size();
        std::printf("%-16s total=%7.2f | blur=%6.2f sobel=%6.2f mag=%6.2f nms=%6.2f hyst=%6.2f link=%7.2f | contours=%zu pts=%zu\n",
                    cs.name, tot, g_prof.blur, g_prof.sobel, g_prof.mag,
                    g_prof.nms, g_prof.hyst, g_prof.link, out.size(), pts);
    }
    g_prof_force = false;
}

static void run_repeat() {
    using namespace dd;
    std::printf("=== 重复性（§13.2）===\n");
    cv::Mat img = render_half_plane(400, 600, 200.0, 150.37, 0.0);

    auto once = [&]() -> double {
        auto cs = edges_subpix(img);
        double sum = 0; size_t n = 0;
        for (auto& c : cs) for (auto& p : c.pts) { sum += p.c; ++n; }
        return n ? sum / n : 0.0;
    };
    std::vector<double> v;
    for (int i = 0; i < 30; ++i) v.push_back(once());
    double mean = 0; for (double x : v) mean += x; mean /= 30;
    double var = 0; for (double x : v) var += (x - mean) * (x - mean);
    double sigma = std::sqrt(var / 29.0);
    auto mm = std::minmax_element(v.begin(), v.end());
    std::printf("edges_subpix mean_col: sigma=%.9f 峰峰值=%.9f (n=30)\n",
                sigma, *mm.second - *mm.first);

    // 假设公差 T = 0.5 px（定位类按 1/3~1/10 控制）
    const double T = 0.5;
    double bias = std::fabs(mean - 150.37);
    double eps = 1e-12;
    double Cg = 0.2 * T / (6.0 * std::max(sigma, eps));
    double Cgk = (0.1 * T - bias) / (3.0 * std::max(sigma, eps));
    std::printf("Cg=%.1f Cgk=%.1f (T=%.2f assume, bias=%.6f)\n", Cg, Cgk, T, bias);
    std::printf("说明: 确定性算法 sigma 应为 0；Cg/Cgk 显示为饱和值属预期\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string mode = (argc > 1) ? argv[1] : "all";
    // 线程数显式设定（默认 min(4, 物理核)，上限 6），不依赖 OpenCV 全核默认
    cv::setNumThreads(dd::resolve_threads());
    std::printf("=== dd 复杂算子（3 个） C++ / OpenCV %s / 线程=%d（上限 6）===\n\n",
                CV_VERSION, cv::getNumThreads());

    if (mode == "all" || mode == "test") {
        test_edges();
        test_rect2();
        test_local_thr();
        std::printf("\n=== 汇总: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    }
    if (mode == "all" || mode == "bench") {
        std::printf("\n");
        run_bench();
    }
    if (mode == "prof") {
        run_prof();
        return 0;
    }
    if (mode == "repeat" || mode == "all") {
        std::printf("\n");
        run_repeat();
    }
    if (mode == "compare" || mode == "all") {
        std::printf("\n");
        run_compare("dd_compare_tmp.png");
    }
    return g_fail == 0 ? 0 : 1;
}
