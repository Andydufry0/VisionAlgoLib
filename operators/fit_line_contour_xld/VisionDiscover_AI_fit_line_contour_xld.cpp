/*
 * VisionDiscover_AI_cnt_ft_line.cpp — 轮廓拟合: 直线 / 圆
 * (对齐 Halcon fit_line_contour_xld / fit_circle_contour_xld)
 * 直线: 'regression' 最小二乘 (PCA); 'tukey' M 估计 (Tukey 双权, 固定 10 次迭代)。
 * 输出: 线段端点 (首末点在拟合直线上的投影) + 法线式 nx*row + ny*column = dist (nx²+ny²=1, dist>=0)。
 * 圆: 'algebraic' Kasa 代数拟合; 'geometric' Kasa 初值 + Gauss-Newton 几何距离迭代。
 * 极角约定: 相对 Column 轴, u=(sin φ, cos φ), [0, 2π); point_order: 0=positive 1=negative。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <algorithm>

namespace {

/* 直线拟合核心: 输入点集, 输出单位法向量 (nRow, nCol) 与 dist (n·p = dist) */
bool fit_line_lsq(const std::vector<double>& rs, const std::vector<double>& cs,
                  double& nRow, double& nCol, double& dist) {
    const int n = static_cast<int>(rs.size());
    if (n < 2) return false;
    double sr = 0, sc = 0, srr = 0, scc = 0, src = 0;
    for (int i = 0; i < n; ++i) {
        sr += rs[i]; sc += cs[i];
        srr += rs[i] * rs[i]; scc += cs[i] * cs[i]; src += rs[i] * cs[i];
    }
    const double mr = sr / n, mc = sc / n;
    const double mu11 = srr / n - mr * mr;
    const double mu22 = scc / n - mc * mc;
    const double mu12 = src / n - mr * mc;
    /* 主方向 = 最大特征值对应特征向量; 法向量为其正交方向 */
    const double theta = 0.5 * std::atan2(2.0 * mu12, mu11 - mu22);
    /* theta: 主方向角 (相对 row 轴的协方差对角化) */
    const double dr = std::cos(theta), dc = std::sin(theta); /* 主方向 */
    nRow = -dc; nCol = dr; /* 法向量 */
    const double nl = std::hypot(nRow, nCol);
    nRow /= nl; nCol /= nl;
    dist = nRow * mr + nCol * mc;
    if (dist < 0) { nRow = -nRow; nCol = -nCol; dist = -dist; }
    return true;
}

/* 最小二乘直线: 直接调用 OpenCV cv::fitLine (DIST_L2); 输入 (col,row) 映射为 (x,y) */
bool fit_line_lsq_cv(const std::vector<double>& rs, const std::vector<double>& cs,
                     std::vector<cv::Point2d>& pts,
                     double& nRow, double& nCol, double& dist) {
    const int n = static_cast<int>(rs.size());
    if (n < 2) return false;
    pts.resize(n);
    for (int i = 0; i < n; ++i) pts[i] = cv::Point2d(cs[i], rs[i]);
    cv::Vec4d line;
    cv::fitLine(pts, line, cv::DIST_L2, 0, 0.01, 0.01);
    const double vx = line[0], vy = line[1];
    const double len = std::hypot(vx, vy);
    if (len < 1e-12) return false;
    /* 方向 (dRow,dCol)=(vy,vx); 法线 (-dCol,dRow)=(-vx,vy) */
    nRow = -vx / len;
    nCol = vy / len;
    double d = nRow * line[3] + nCol * line[2];
    if (d < 0) { nRow = -nRow; nCol = -nCol; d = -d; }
    dist = d;
    return true;
}

/* Tukey M 估计迭代 */
void fit_line_tukey(const std::vector<double>& rs, const std::vector<double>& cs,
                    double clipping_factor, double& nRow, double& nCol, double& dist) {
    fit_line_lsq(rs, cs, nRow, nCol, dist);
    const int n = static_cast<int>(rs.size());
    /* 性能: 迭代缓冲复用, 避免每轮 3 次 vector 分配/释放 */
    std::vector<double> w(n, 1.0), r(n), ar(n);
    for (int iter = 0; iter < 10; ++iter) {
        /* 残差 */
        for (int i = 0; i < n; ++i) r[i] = nRow * rs[i] + nCol * cs[i] - dist;
        for (int i = 0; i < n; ++i) ar[i] = std::fabs(r[i]);
        std::nth_element(ar.begin(), ar.begin() + n / 2, ar.end());
        const double sigma = std::max(1.4826 * ar[n / 2], 1e-9);
        const double c = clipping_factor * sigma;
        /* 加权 PCA */
        double sw = 0, sr = 0, sc = 0, srr = 0, scc = 0, src = 0;
        for (int i = 0; i < n; ++i) {
            const double z = std::fabs(r[i]) / c;
            double wi = 0;
            if (z < 1) { const double t = 1 - z * z; wi = t * t; }
            w[i] = wi;
            sw += wi;
            sr += wi * rs[i]; sc += wi * cs[i];
            srr += wi * rs[i] * rs[i]; scc += wi * cs[i] * cs[i]; src += wi * rs[i] * cs[i];
        }
        if (sw < 1e-12) break;
        const double mr = sr / sw, mc = sc / sw;
        const double mu11 = srr / sw - mr * mr;
        const double mu22 = scc / sw - mc * mc;
        const double mu12 = src / sw - mr * mc;
        const double theta = 0.5 * std::atan2(2.0 * mu12, mu11 - mu22);
        double dr = std::cos(theta), dc = std::sin(theta);
        double nr2 = -dc, nc2 = dr;
        const double nl = std::hypot(nr2, nc2);
        nr2 /= nl; nc2 /= nl;
        double d2 = nr2 * mr + nc2 * mc;
        if (d2 < 0) { nr2 = -nr2; nc2 = -nc2; d2 = -d2; }
        const double diff = std::fabs(nr2 - nRow) + std::fabs(nc2 - nCol);
        nRow = nr2; nCol = nc2; dist = d2;
        if (diff < 1e-9) break;
    }
}

bool fit_circle_kasa(const std::vector<double>& rs, const std::vector<double>& cs,
                     double& crow, double& ccol, double& radius) {
    const int n = static_cast<int>(rs.size());
    if (n < 3) return false;
    /* Kasa: (x-a)² + (y-b)² = R²  →  2a·x + 2b·y + (R²-a²-b²) = x²+y²
     * 未知量 s = (a, b, C), C = R²-a²-b², 设计列 = (2x, 2y, 1) */
    cv::Mat A(n, 3, CV_64F), b(n, 1, CV_64F);
    for (int i = 0; i < n; ++i) {
        A.at<double>(i, 0) = 2.0 * rs[i];
        A.at<double>(i, 1) = 2.0 * cs[i];
        A.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = rs[i] * rs[i] + cs[i] * cs[i];
    }
    cv::Mat sol;
    if (!cv::solve(A, b, sol, cv::DECOMP_SVD)) return false;
    const double a = sol.at<double>(0, 0);
    const double b2 = sol.at<double>(1, 0);
    const double c = sol.at<double>(2, 0);
    const double rad2 = a * a + b2 * b2 + c; /* R² = C + a² + b² */
    if (rad2 <= 0) return false;
    crow = a; ccol = b2;
    radius = std::sqrt(rad2);
    return true;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_ft_line(VISIONDISCOVER_AI_CNT xld, const char* algorithm, double clipping_factor,
                                   double* row_begin, double* col_begin, double* row_end, double* col_end,
                                   double* nx, double* ny, double* dist, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(algorithm);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(algorithm, "tukey") || dd::str_eq(algorithm, "regression"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_cnt_ft_line algorithm 仅支持 'tukey'/'regression'");
    VISIONDISCOVER_AI_REQUIRE(clipping_factor > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "clipping_factor 必须 > 0");
    const bool tukey = dd::str_eq(algorithm, "tukey");
    const int n = static_cast<int>(xld->contours.size());
    *out_count = n;
    if (capacity == 0 && row_begin == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(row_begin != nullptr && col_begin != nullptr && row_end != nullptr && col_end != nullptr &&
                   nx != nullptr && ny != nullptr && dist != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针存在 NULL");
    }
    try {
        std::vector<cv::Point2d> pts;
        for (int i = 0; i < n; ++i) {
            const auto& c = xld->contours[i];
            VISIONDISCOVER_AI_REQUIRE(c.rows.size() >= 2, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "轮廓点数必须 >= 2");
            double nR = 0, nC = 0, d = 0;
            if (tukey) fit_line_tukey(c.rows, c.cols, clipping_factor, nR, nC, d);
            else {
                const bool ok = fit_line_lsq_cv(c.rows, c.cols, pts, nR, nC, d);
                VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "轮廓退化, 无法拟合直线");
            }
            /* 首末点投影到直线 */
            const double r0 = c.rows.front(), c0 = c.cols.front();
            const double r1 = c.rows.back(), c1 = c.cols.back();
            const double e0 = nR * r0 + nC * c0 - d;
            const double e1 = nR * r1 + nC * c1 - d;
            row_begin[i] = r0 - e0 * nR;
            col_begin[i] = c0 - e0 * nC;
            row_end[i] = r1 - e1 * nR;
            col_end[i] = c1 - e1 * nC;
            nx[i] = nR;
            ny[i] = nC;
            dist[i] = d;
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_ft_cir(VISIONDISCOVER_AI_CNT xld, const char* algorithm, int max_num_iterations,
                                     double* rows, double* cols, double* radius,
                                     double* start_phi, double* end_phi, int* point_order,
                                     int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(algorithm);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(algorithm, "algebraic") || dd::str_eq(algorithm, "geometric"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_cnt_ft_cir algorithm 仅支持 'algebraic'/'geometric'");
    const bool geometric = dd::str_eq(algorithm, "geometric");
    const int iters = std::max(1, std::min(100, max_num_iterations));
    const int n = static_cast<int>(xld->contours.size());
    *out_count = n;
    if (capacity == 0 && rows == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(rows != nullptr && cols != nullptr && radius != nullptr &&
                   start_phi != nullptr && end_phi != nullptr && point_order != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针存在 NULL");
    }
    try {
        for (int i = 0; i < n; ++i) {
            const auto& c = xld->contours[i];
            VISIONDISCOVER_AI_REQUIRE(c.rows.size() >= 3, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "圆拟合轮廓点数必须 >= 3");
            /* 性能: 引用点坐标 (省去整条轮廓拷贝); Gauss-Newton 雅可比/残差矩阵循环外预分配,
             * 行指针直接填充 (省去 at<double> 逐元素寻址), 迭代数值逐位一致。 */
            const std::vector<double>& rs = c.rows;
            const std::vector<double>& cs = c.cols;
            if (geometric) {
                /* Gauss-Newton: 残差 = sqrt((r-cr)²+(c-cc)²) - R */
                double cr = 0, cc = 0, rad = 0;
                const bool ok = fit_circle_kasa(rs, cs, cr, cc, rad);
                VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "圆拟合退化 (点共线或半径非法)");
                const size_t np = rs.size();
                cv::Mat J(np, 3, CV_64F), res(np, 1, CV_64F);
                double* jp = J.ptr<double>();
                double* rp = res.ptr<double>();
                for (int it = 0; it < iters; ++it) {
                    for (size_t k = 0; k < np; ++k) {
                        const double dr = rs[k] - cr, dc = cs[k] - cc;
                        const double dist = std::sqrt(dr * dr + dc * dc);
                        jp[3 * k + 0] = -dr / dist;
                        jp[3 * k + 1] = -dc / dist;
                        jp[3 * k + 2] = -1.0;
                        rp[k] = rad - dist; /* 使 dist + Δ = rad */
                    }
                    cv::Mat delta;
                    if (!cv::solve(J, res, delta, cv::DECOMP_SVD)) break;
                    cr += delta.at<double>(0, 0);
                    cc += delta.at<double>(1, 0);
                    rad += delta.at<double>(2, 0);
                    if (std::fabs(delta.at<double>(0, 0)) + std::fabs(delta.at<double>(1, 0)) +
                        std::fabs(delta.at<double>(2, 0)) < 1e-10) break;
                }
                rows[i] = cr; cols[i] = cc; radius[i] = rad;
            } else {
                double cr = 0, cc = 0, rad = 0;
                const bool ok = fit_circle_kasa(rs, cs, cr, cc, rad);
                VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "圆拟合退化 (点共线或半径非法)");
                rows[i] = cr; cols[i] = cc; radius[i] = rad;
            }
            /* 首末点极角与方向 */
            start_phi[i] = dd::normalize_phi_2pi(std::atan2(c.rows.front() - rows[i],
                                                            c.cols.front() - cols[i]));
            end_phi[i] = dd::normalize_phi_2pi(std::atan2(c.rows.back() - rows[i],
                                                          c.cols.back() - cols[i]));
            /* 方向: 逐点角增量累计 */
            double dsum = 0, prevPhi = start_phi[i];
            for (size_t k = 1; k < rs.size(); ++k) {
                const double p = dd::normalize_phi_2pi(std::atan2(rs[k] - rows[i], cs[k] - cols[i]));
                double dphi = p - prevPhi;
                if (dphi > 3.14159265358979323846) dphi -= 2 * 3.14159265358979323846;
                if (dphi < -3.14159265358979323846) dphi += 2 * 3.14159265358979323846;
                dsum += dphi;
                prevPhi = p;
            }
            point_order[i] = (dsum >= 0) ? 0 : 1; /* 0=positive */
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
