/*
 * VisionDiscover_AI_vec_angle2rig.cpp — 由点/位姿对应关系求变换矩阵
 * (对齐 Halcon vector_angle_to_rigid / vector_to_rigid / vector_to_similarity /
 *  hom_vector_to_proj_hom_mat2d)
 * 注意: px/qx 为 Column 坐标, py/qy 为 Row 坐标 (对齐 Halcon 参数语义)。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <algorithm>

VISIONDISCOVER_AI_API int VisionDiscover_AI_vec_angle2rig(double row1, double col1, double angle1,
                                    double row2, double col2, double angle2, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    /* H = T(Row2, Col2) · Rot(angle2-angle1) · T(-Row1, -Col1) */
    const double phi = angle2 - angle1;
    const double c = std::cos(phi), s = std::sin(phi);
    VISIONDISCOVER_AI_HomMat2D_ h;
    h.m[0] = c;  h.m[1] = s;  h.m[2] = row2 - (c * row1 + s * col1);
    h.m[3] = -s; h.m[4] = c;  h.m[5] = col2 - (-s * row1 + c * col1);
    h.m[6] = 0;  h.m[7] = 0;  h.m[8] = 1;
    *out = new VISIONDISCOVER_AI_HomMat2D_(h);
    return VISIONDISCOVER_AI_OK;
}

namespace {
/* 刚体/相似变换 Kabsch (在 (Row, Col) 坐标下, 旋转矩阵形式 [[c, s], [-s, c]]) */
bool kabsch(const double* px, const double* py, const double* qx, const double* qy,
            int n, bool allow_scale, VISIONDISCOVER_AI_HomMat2D_* out) {
    /* px = Column(P), py = Row(P); qx/qy 同理 */
    double mpC = 0, mpR = 0, mqC = 0, mqR = 0;
    for (int i = 0; i < n; ++i) {
        mpC += px[i]; mpR += py[i];
        mqC += qx[i]; mqR += qy[i];
    }
    mpC /= n; mpR /= n; mqC /= n; mqR /= n;
    /* 协方差: 以 (Row, Col) 分量计算
     * S = Σ q_c 矩阵: Srr = Σ (qr-mqR)(pr-mpR), Src = Σ (qr-mqR)(pc-mpC),
     *     Scr = Σ (qc-mqC)(pr-mpR), Scc = Σ (qc-mqC)(pc-mpC) */
    double Srr = 0, Src = 0, Scr = 0, Scc = 0;
    for (int i = 0; i < n; ++i) {
        const double qr = qy[i] - mqR, qc = qx[i] - mqC;
        const double pr = py[i] - mpR, pc = px[i] - mpC;
        Srr += qr * pr; Src += qr * pc;
        Scr += qc * pr; Scc += qc * pc;
    }
    /* 旋转矩阵 [[c, s], [-s, c]] 最大化 Σ q·R·p:
     * R·p: Row' = c·Row + s·Col; Col' = -s·Row + c·Col
     * 目标 Σ (Row'_q·Row_p + Col'_q·Col_p) = c(Srr + Scc) + s(Src - Scr) */
    const double denom = std::sqrt((Srr + Scc) * (Srr + Scc) + (Src - Scr) * (Src - Scr));
    if (denom < 1e-15) return false;
    const double c = (Srr + Scc) / denom;
    const double s = (Src - Scr) / denom;
    double scale = 1.0;
    if (allow_scale) {
        double num = 0, den = 0;
        for (int i = 0; i < n; ++i) {
            const double qr = qy[i] - mqR, qc = qx[i] - mqC;
            const double pr = py[i] - mpR, pc = px[i] - mpC;
            num += qr * (c * pr + s * pc) + qc * (-s * pr + c * pc);
            den += pr * pr + pc * pc;
        }
        if (den < 1e-15 || num < 0) return false;
        scale = num / den;
        if (scale < 1e-15) return false;
    }
    out->m[0] = scale * c; out->m[1] = scale * s;
    out->m[2] = mqR - scale * (c * mpR + s * mpC);
    out->m[3] = -scale * s; out->m[4] = scale * c;
    out->m[5] = mqC - scale * (-s * mpR + c * mpC);
    out->m[6] = 0; out->m[7] = 0; out->m[8] = 1;
    return true;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2rig(const double* px, const double* py, const double* qx, const double* qy,
                              int count, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(px); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(py);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qx); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qy);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(count >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "point 数量必须 >= 1");
    try {
        VISIONDISCOVER_AI_HomMat2D_ h;
        const bool ok = kabsch(px, py, qx, qy, count, false, &h);
        VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "点对退化, 无法求解刚体变换");
        *out = new VISIONDISCOVER_AI_HomMat2D_(h);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2sim(const double* px, const double* py, const double* qx, const double* qy,
                                   int count, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(px); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(py);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qx); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qy);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(count >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "point 数量必须 >= 1");
    try {
        VISIONDISCOVER_AI_HomMat2D_ h;
        const bool ok = kabsch(px, py, qx, qy, count, true, &h);
        VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "点对退化, 无法求解相似变换");
        *out = new VISIONDISCOVER_AI_HomMat2D_(h);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2proj(const double* px, const double* py, const double* pw,
                                           const double* qx, const double* qy, const double* qw,
                                           int count, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(px); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(py); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(pw);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qx); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qy); VISIONDISCOVER_AI_REQUIRE_NOT_NULL(qw);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(count >= 4, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "求单应矩阵至少需要 4 个点对");
    bool all_unit = true;
    for (int i = 0; i < count; ++i) {
        if (std::fabs(pw[i] - 1.0) >= 1e-12 || std::fabs(qw[i] - 1.0) >= 1e-12) { all_unit = false; break; }
    }
    try {
        cv::Mat H;
        if (all_unit) {
            /* 齐次权重全为 1: 直接使用 OpenCV findHomography (x=Column, y=Row) */
            std::vector<cv::Point2f> srcPts(count), dstPts(count);
            for (int i = 0; i < count; ++i) {
                srcPts[i] = cv::Point2f(static_cast<float>(px[i]), static_cast<float>(py[i]));
                dstPts[i] = cv::Point2f(static_cast<float>(qx[i]), static_cast<float>(qy[i]));
            }
            H = cv::findHomography(srcPts, dstPts);
        } else {
            /* 一般齐次权重: 基于 OpenCV SVD 求解 DLT 方程组 A·h=0 */
            cv::Mat A(2 * count, 9, CV_64F);
            for (int i = 0; i < count; ++i) {
                const double x = px[i], y = py[i], w = pw[i];
                const double u = qx[i], v = qy[i], q = qw[i];
                double* r0 = A.ptr<double>(2 * i);
                double* r1 = A.ptr<double>(2 * i + 1);
                r0[0] = 0; r0[1] = 0; r0[2] = 0;
                r0[3] = -q * x; r0[4] = -q * y; r0[5] = -q * w;
                r0[6] = v * x; r0[7] = v * y; r0[8] = v * w;
                r1[0] = q * x; r1[1] = q * y; r1[2] = q * w;
                r1[3] = 0; r1[4] = 0; r1[5] = 0;
                r1[6] = -u * x; r1[7] = -u * y; r1[8] = -u * w;
            }
            cv::Mat hv;
            cv::SVD::solveZ(A, hv);
            H = cv::Mat(3, 3, CV_64F);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    H.at<double>(r, c) = hv.at<double>(3 * r + c);
        }
        VISIONDISCOVER_AI_REQUIRE(!H.empty(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "单应矩阵求解失败 (点对退化)");
        /* 转换为 (Row, Col) 矩阵: H_rc = P·H_xy·P, P 交换前两行/列 */
        VISIONDISCOVER_AI_HomMat2D_ h;
        h.at(0, 0) = H.at<double>(1, 1); h.at(0, 1) = H.at<double>(1, 0); h.at(0, 2) = H.at<double>(1, 2);
        h.at(1, 0) = H.at<double>(0, 1); h.at(1, 1) = H.at<double>(0, 0); h.at(1, 2) = H.at<double>(0, 2);
        h.at(2, 0) = H.at<double>(2, 1); h.at(2, 1) = H.at<double>(2, 0); h.at(2, 2) = H.at<double>(2, 2);
        /* 归一化 h22 = 1 */
        if (std::fabs(h.at(2, 2)) > 1e-15) {
            for (int i = 0; i < 9; ++i) h.m[i] /= h.at(2, 2);
        }
        *out = new VISIONDISCOVER_AI_HomMat2D_(h);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
