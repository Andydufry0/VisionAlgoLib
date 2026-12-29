/*
 * VisionDiscover_AI_crt_cal_rrect.cpp — 卡尺测量
 * (对齐 Halcon gen_measure_rectangle2 / measure_pos / measure_pairs)
 *
 * 实现要点 (参考 Halcon 公开文档描述的测量流程):
 *   1. profile: 沿测量矩形主轴方向 (单位向量 (sin φ, cos φ)) 以 1 像素步长采样,
 *      每个采样位置取垂直方向 (单位向量 (cos φ, -sin φ)) 上 -floor(L2)..floor(L2)
 *      的灰度平均值, 得到一维灰度轮廓;
 *   2. 轮廓先做高斯平滑 (sigma), 再求一阶中心差分;
 *   3. 边缘 = 一阶导数的局部极值 (|d| > threshold), 亚像素位置由抛物线插值求得;
 *      amplitude = 带符号导数极值 (正 = 沿扫描方向灰度上升);
 *   4. measure_pairs 将相邻正负边缘配对输出。
 * 距离/坐标单位: 像素; 角度: 弧度。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <algorithm>

namespace {

int interp_flag(int interp) { return interp; } /* 0=nn 1=bilinear 2=bicubic */

/* bicubic 轮廓采样: 用 OpenCV remap 对采样网格做三次插值, 再按列求平均 */
void extract_profile_bicubic(const cv::Mat& img, const VISIONDISCOVER_AI_Caliper_& m,
                             std::vector<double>& profile) {
    const int L1 = static_cast<int>(std::floor(m.length1));
    const int L2 = static_cast<int>(std::floor(m.length2));
    const int n1 = 2 * L1 + 1, n2 = 2 * L2 + 1;
    profile.assign(n1, 0.0);
    const double ur = std::sin(m.phi), uc = std::cos(m.phi);
    const double vr = std::cos(m.phi), vc = -std::sin(m.phi);
    const int w = img.cols, h = img.rows;
    cv::Mat mapx(n2, n1, CV_32F), mapy(n2, n1, CV_32F), valid(n2, n1, CV_8U, cv::Scalar(0));
    for (int k = 0; k < n1; ++k) {
        const int s = k - L1;
        const double base_r = m.row + s * ur;
        const double base_c = m.col + s * uc;
        for (int j = 0; j < n2; ++j) {
            const int t = j - L2;
            const double pr = base_r + t * vr;
            const double pc = base_c + t * vc;
            if (pr < -0.5 || pr > h - 0.5 || pc < -0.5 || pc > w - 0.5) continue;
            mapx.at<float>(j, k) = static_cast<float>(pc);
            mapy.at<float>(j, k) = static_cast<float>(pr);
            valid.at<uchar>(j, k) = 1;
        }
    }
    cv::Mat samp;
    cv::remap(img, samp, mapx, mapy, cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    cv::Mat sampf;
    samp.convertTo(sampf, CV_32F);
    for (int k = 0; k < n1; ++k) {
        double sum = 0;
        int cnt = 0;
        for (int j = 0; j < n2; ++j) {
            if (valid.at<uchar>(j, k)) {
                sum += static_cast<double>(sampf.at<float>(j, k));
                ++cnt;
            }
        }
        profile[k] = (cnt > 0) ? sum / cnt : 0.0;
    }
}

/* 提取测量轮廓 profile (长度 n1), n1 = 2*floor(L1)+1
 * 性能: 深度分发提到循环外 (模板特化), 行指针直接寻址, 省掉每采样点 4 次 switch 与
 * Mat::at 调度; 采样坐标与双线性加权次序保持原表达式 (逐位一致)。 */
template <typename T>
void extract_profile_typed(const cv::Mat& img, const VISIONDISCOVER_AI_Caliper_& m,
                           std::vector<double>& profile) {
    const int L1 = static_cast<int>(std::floor(m.length1));
    const int L2 = static_cast<int>(std::floor(m.length2));
    const int n1 = 2 * L1 + 1;
    const int n2 = 2 * L2 + 1;
    profile.assign(n1, 0.0);
    const double ur = std::sin(m.phi), uc = std::cos(m.phi);
    const double vr = std::cos(m.phi), vc = -std::sin(m.phi);
    const int w = img.cols, h = img.rows;
    if (m.interp == 0) {
        /* 最近邻 */
        for (int k = 0; k < n1; ++k) {
            const int s = k - L1;
            const double base_r = m.row + s * ur;
            const double base_c = m.col + s * uc;
            double sum = 0;
            int cnt = 0;
            for (int j = 0; j < n2; ++j) {
                const int t = j - L2;
                const double pr = base_r + t * vr;
                const double pc = base_c + t * vc;
                const int ir = dd::iround(pr), ic = dd::iround(pc);
                if (ir < 0 || ir >= h || ic < 0 || ic >= w) continue;
                sum += static_cast<double>(img.ptr<T>(ir)[ic]);
                ++cnt;
            }
            profile[k] = (cnt > 0) ? sum / cnt : 0.0;
        }
    } else {
        /* 双线性 */
        for (int k = 0; k < n1; ++k) {
            const int s = k - L1;
            const double base_r = m.row + s * ur;
            const double base_c = m.col + s * uc;
            double sum = 0;
            int cnt = 0;
            for (int j = 0; j < n2; ++j) {
                const int t = j - L2;
                const double pr = base_r + t * vr;
                const double pc = base_c + t * vc;
                if (pr < -0.5 || pr > h - 0.5 || pc < -0.5 || pc > w - 0.5) continue;
                const int r0 = static_cast<int>(std::floor(pr));
                const int c0 = static_cast<int>(std::floor(pc));
                const int r1 = std::min(r0 + 1, h - 1), c1 = std::min(c0 + 1, w - 1);
                const int rr = std::max(r0, 0), cc = std::max(c0, 0);
                const double fr = pr - r0, fc = pc - c0;
                const T* row0 = img.ptr<T>(rr);
                const T* row1 = img.ptr<T>(r1);
                const double p00 = static_cast<double>(row0[cc]);
                const double p01 = static_cast<double>(row0[c1]);
                const double p10 = static_cast<double>(row1[cc]);
                const double p11 = static_cast<double>(row1[c1]);
                const double v = p00 * (1 - fr) * (1 - fc) + p01 * (1 - fr) * fc +
                                 p10 * fr * (1 - fc) + p11 * fr * fc;
                sum += v;
                ++cnt;
            }
            profile[k] = (cnt > 0) ? sum / cnt : 0.0;
        }
    }
}

void extract_profile(const cv::Mat& img, const VISIONDISCOVER_AI_Caliper_& m,
                     std::vector<double>& profile) {
    if (m.interp == 2) { extract_profile_bicubic(img, m, profile); return; }
    switch (img.depth()) {
    case CV_8U:  extract_profile_typed<uchar>(img, m, profile); break;
    case CV_16U: extract_profile_typed<ushort>(img, m, profile); break;
    case CV_16S: extract_profile_typed<short>(img, m, profile); break;
    default:     extract_profile_typed<float>(img, m, profile); break;
    }
}

/* 高斯平滑 (边界反射) */
void smooth_profile(const std::vector<double>& in, double sigma, std::vector<double>& out) {
    const int n = static_cast<int>(in.size());
    out.resize(n);
    const int rad = std::max(0, static_cast<int>(std::ceil(3.0 * sigma)));
    if (rad == 0) { out = in; return; }
    std::vector<double> kernel(2 * rad + 1);
    double sum = 0;
    for (int i = -rad; i <= rad; ++i) {
        const double v = std::exp(-(i * i) / (2.0 * sigma * sigma));
        kernel[i + rad] = v;
        sum += v;
    }
    for (double& k : kernel) k /= sum;
    auto ref = [n](int i) { int p = 2 * n - 2; i = ((i % p) + p) % p; return i < n ? i : p - i; };
    /* 性能: 内部点直接索引 (省去每抽头取模), 累加次序不变 (逐位一致) */
    for (int i = 0; i < n; ++i) {
        double acc = 0;
        if (i - rad >= 0 && i + rad < n) {
            for (int k = -rad; k <= rad; ++k)
                acc += in[i + k] * kernel[k + rad];
        } else {
            for (int k = -rad; k <= rad; ++k)
                acc += in[ref(i + k)] * kernel[k + rad];
        }
        out[i] = acc;
    }
}

struct EdgeHit {
    double pos;      /* profile 坐标 (0 基, 亚像素) */
    double amp;      /* 带符号幅值 */
};

/* 检测一阶导数极值边缘 */
void detect_edges(const std::vector<double>& prof, double threshold,
                  std::vector<EdgeHit>& hits) {
    const int n = static_cast<int>(prof.size());
    if (n < 3) return;
    std::vector<double> d(n, 0.0);
    for (int i = 1; i < n - 1; ++i)
        d[i] = (prof[i + 1] - prof[i - 1]) / 2.0;
    hits.clear();
    for (int i = 1; i < n - 2; ++i) {
        const double a = d[i], b = d[i + 1];
        /* 用带符号导数判定极值: 正峰=极大, 负峰=极小。
           用中心差分符号判定极大/极小, 避免导数平台在同一位置输出两条边。 */
        const bool isMax = (a > d[i - 1] && a >= b && std::fabs(a) > threshold);
        const bool isMin = (a < d[i - 1] && a <= b && std::fabs(a) > threshold);
        if (!isMax && !isMin) continue;
        /* 抛物线插值 */
        const double dl = d[i - 1], dm = d[i], dr2 = d[i + 1];
        const double denom = dl - 2.0 * dm + dr2;
        double delta = 0.0, amp = dm;
        if (std::fabs(denom) > 1e-12) {
            delta = 0.5 * (dl - dr2) / denom;
            delta = std::max(-1.0, std::min(1.0, delta));
            amp = dm - 0.25 * (dl - dr2) * delta;
        }
        hits.push_back({ static_cast<double>(i) + delta, amp });
    }
}

int transition_sign(const char* transition, bool& ok) {
    ok = true;
    if (dd::str_eq(transition, "all")) return 0;
    if (dd::str_eq(transition, "positive")) return 1;
    if (dd::str_eq(transition, "negative")) return -1;
    ok = false;
    return 0;
}

void filter_and_select(std::vector<EdgeHit>& hits, int sign, const char* select) {
    if (sign != 0) {
        std::vector<EdgeHit> f;
        for (const EdgeHit& h : hits)
            if ((sign > 0 && h.amp > 0) || (sign < 0 && h.amp < 0)) f.push_back(h);
        hits.swap(f);
    }
    if (dd::str_eq(select, "first") && !hits.empty()) {
        EdgeHit h = hits.front();
        hits.assign(1, h);
    } else if (dd::str_eq(select, "last") && !hits.empty()) {
        EdgeHit h = hits.back();
        hits.assign(1, h);
    }
}

} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_cal_rrect(double row, double col, double phi, double length1, double length2,
                                     int width, int height, const char* interpolation, VISIONDISCOVER_AI_CAL* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(length1 >= 0 && length2 >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "测量矩形半长/半宽必须 >= 0");
    VISIONDISCOVER_AI_REQUIRE(width > 0 && height > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸必须 > 0");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(interpolation);
    int interp = -1;
    if (dd::str_eq(interpolation, "nearest_neighbor")) interp = 0;
    else if (dd::str_eq(interpolation, "bilinear")) interp = 1;
    else if (dd::str_eq(interpolation, "bicubic")) interp = 2;
    else return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
        "interpolation 仅支持 'nearest_neighbor'/'bilinear'/'bicubic'");
    try {
        /* 校验测量矩形完全位于图像内 (采样范围检查, 对齐 Halcon 约束) */
        const int L1 = static_cast<int>(std::floor(length1));
        const int L2 = static_cast<int>(std::floor(length2));
        const double ur = std::sin(phi), uc = std::cos(phi);
        const double vr = std::cos(phi), vc = -std::sin(phi);
        for (int pass = 0; pass < 2; ++pass) {
            const int s = pass ? L1 : -L1;
            for (int j = 0; j < 2; ++j) {
                const int t = j ? L2 : -L2;
                const double pr = row + s * ur + t * vr;
                const double pc = col + s * uc + t * vc;
                VISIONDISCOVER_AI_REQUIRE(pr >= -0.5 && pr <= height - 0.5 && pc >= -0.5 && pc <= width - 0.5,
                           VISIONDISCOVER_AI_ERR_ROI_OUT_OF_BOUNDS, "测量矩形超出图像范围");
            }
        }
        VISIONDISCOVER_AI_CAL mh = new VISIONDISCOVER_AI_Caliper_{ row, col, phi, length1, length2, width, height, interp };
        *out = mh;
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cal_ext_edge(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_CAL measure, double sigma, double threshold,
                          const char* transition, const char* select,
                          double* row_edges, double* col_edges, double* amplitude, double* distance,
                          int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(measure);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(transition);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(select);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(img->mat.cols == measure->width && img->mat.rows == measure->height,
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸与测量句柄定义不一致");
    bool tok = false;
    const int sign = transition_sign(transition, tok);
    VISIONDISCOVER_AI_REQUIRE(tok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "transition 仅支持 'all'/'positive'/'negative'");
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(select, "all") || dd::str_eq(select, "first") || dd::str_eq(select, "last"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "select 仅支持 'all'/'first'/'last'");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        std::vector<double> prof;
        extract_profile(img->mat, *measure, prof);
        std::vector<double> sm;
        smooth_profile(prof, sigma, sm);
        std::vector<EdgeHit> hits;
        detect_edges(sm, threshold, hits);
        filter_and_select(hits, sign, select);
        const int n = static_cast<int>(hits.size());
        *out_count = n;
        if (capacity == 0 && row_edges == nullptr) return VISIONDISCOVER_AI_OK;
        VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足, 建议先以 capacity=0 查询数量");
        if (n > 0) {
            VISIONDISCOVER_AI_REQUIRE(row_edges != nullptr && col_edges != nullptr && amplitude != nullptr && distance != nullptr,
                       VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 row_edges/col_edges/amplitude/distance 存在 NULL");
        }
        const double ur = std::sin(measure->phi), uc = std::cos(measure->phi);
        const int L1 = static_cast<int>(std::floor(measure->length1));
        for (int i = 0; i < n; ++i) {
            const double s = hits[i].pos - L1;
            row_edges[i] = measure->row + s * ur;
            col_edges[i] = measure->col + s * uc;
            amplitude[i] = hits[i].amp;
            distance[i] = (i > 0) ? (hits[i].pos - hits[i - 1].pos) : 0.0;
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cal_ext_edge_pair(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_CAL measure, double sigma, double threshold,
                            const char* transition, const char* select,
                            double* row_begin, double* col_begin, double* amp_first,
                            double* row_end, double* col_end, double* amp_second,
                            double* pair_width, double* pair_size,
                            int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(measure);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(transition);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(select);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(img->mat.cols == measure->width && img->mat.rows == measure->height,
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸与测量句柄定义不一致");
    bool tok = false;
    const int sign = transition_sign(transition, tok);
    VISIONDISCOVER_AI_REQUIRE(tok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "transition 仅支持 'all'/'positive'/'negative'");
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(select, "all") || dd::str_eq(select, "first") || dd::str_eq(select, "last"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "select 仅支持 'all'/'first'/'last'");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        std::vector<double> prof;
        extract_profile(img->mat, *measure, prof);
        std::vector<double> sm;
        smooth_profile(prof, sigma, sm);
        std::vector<EdgeHit> hits;
        detect_edges(sm, threshold, hits);
        /* 正负边缘交替配对 */
        struct Pair { const EdgeHit* b; const EdgeHit* e; };
        std::vector<Pair> pairs;
        {
            const EdgeHit* prev = nullptr;
            for (const EdgeHit& h : hits) {
                if (prev == nullptr) { prev = &h; continue; }
                if ((prev->amp > 0) != (h.amp > 0)) {
                    pairs.push_back({ prev, &h });
                    prev = nullptr;
                } else {
                    prev = &h;
                }
            }
        }
        /* transition 过滤: 'positive' 保留首边缘上升的对, 'negative' 保留下降 */
        if (sign != 0) {
            std::vector<Pair> f;
            for (const Pair& p : pairs)
                if ((sign > 0 && p.b->amp > 0) || (sign < 0 && p.b->amp < 0)) f.push_back(p);
            pairs.swap(f);
        }
        if (dd::str_eq(select, "first") && !pairs.empty()) {
            Pair p = pairs.front();
            pairs.assign(1, p);
        } else if (dd::str_eq(select, "last") && !pairs.empty()) {
            Pair p = pairs.back();
            pairs.assign(1, p);
        }
        const int n = static_cast<int>(pairs.size());
        *out_count = n;
        if (capacity == 0 && row_begin == nullptr) return VISIONDISCOVER_AI_OK;
        VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足, 建议先以 capacity=0 查询数量");
        if (n > 0) {
            VISIONDISCOVER_AI_REQUIRE(row_begin != nullptr && col_begin != nullptr && amp_first != nullptr &&
                       row_end != nullptr && col_end != nullptr && amp_second != nullptr &&
                       pair_width != nullptr && pair_size != nullptr,
                       VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针存在 NULL");
        }
        const double ur = std::sin(measure->phi), uc = std::cos(measure->phi);
        const int L1 = static_cast<int>(std::floor(measure->length1));
        auto to_point = [&](double pos, double& r, double& c) {
            const double s = pos - L1;
            r = measure->row + s * ur;
            c = measure->col + s * uc;
        };
        for (int i = 0; i < n; ++i) {
            to_point(pairs[i].b->pos, row_begin[i], col_begin[i]);
            to_point(pairs[i].e->pos, row_end[i], col_end[i]);
            amp_first[i] = pairs[i].b->amp;
            amp_second[i] = pairs[i].e->amp;
            pair_width[i] = pairs[i].e->pos - pairs[i].b->pos;
            pair_size[i] = (i + 1 < n) ? (pairs[i + 1].b->pos - pairs[i].e->pos) : 0.0;
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
