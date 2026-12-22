/*
 * dd_hom_mat2d.cpp — 2D 齐次变换矩阵构造
 * (对齐 Halcon hom_mat2d_identity/translate/rotate/scale/compose)
 * 复合语义对齐 Halcon: 输出 = 新变换 ∘ 输入, 即点先经 h 再经新变换。
 * 矩阵作用于列向量 (Row, Column, 1)。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

namespace {
void compose_new(const VISIONDISCOVER_AI_HomMat2D_& newOp, const VISIONDISCOVER_AI_HomMat2D_& h, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_HomMat2D_ r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double acc = 0;
            for (int k = 0; k < 3; ++k) acc += newOp.at(i, k) * h.at(k, j);
            r.at(i, j) = acc;
        }
    *out = new VISIONDISCOVER_AI_HomMat2D_(r);
}
int check_handle(VISIONDISCOVER_AI_HMAT2D h) {
    if (h == nullptr) return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_HANDLE, "矩阵句柄无效");
    return VISIONDISCOVER_AI_OK;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_id(VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_HomMat2D_ h;
    h.m[0] = 1; h.m[1] = 0; h.m[2] = 0;
    h.m[3] = 0; h.m[4] = 1; h.m[5] = 0;
    h.m[6] = 0; h.m[7] = 0; h.m[8] = 1;
    *out = new VISIONDISCOVER_AI_HomMat2D_(h);
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_trans(VISIONDISCOVER_AI_HMAT2D h, double tx, double ty, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    /* T 作用于 (Row, Col): Row += ty, Col += tx */
    VISIONDISCOVER_AI_HomMat2D_ t;
    t.m[0] = 1; t.m[1] = 0; t.m[2] = ty;
    t.m[3] = 0; t.m[4] = 1; t.m[5] = tx;
    t.m[6] = 0; t.m[7] = 0; t.m[8] = 1;
    try { compose_new(t, *h, out); return VISIONDISCOVER_AI_OK; } VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_rot(VISIONDISCOVER_AI_HMAT2D h, double phi, double row_point, double col_point, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    /* R(φ) 作用于 (Row, Col): Row' = cosφ·Row + sinφ·Col; Col' = -sinφ·Row + cosφ·Col */
    const double c = std::cos(phi), s = std::sin(phi);
    VISIONDISCOVER_AI_HomMat2D_ rot;
    rot.m[0] = c; rot.m[1] = s; rot.m[2] = 0;
    rot.m[3] = -s; rot.m[4] = c; rot.m[5] = 0;
    rot.m[6] = 0; rot.m[7] = 0; rot.m[8] = 1;
    /* 绕点 P: T(P)·R·T(-P) */
    VISIONDISCOVER_AI_HomMat2D_ t1, t2;
    t1.m[0] = 1; t1.m[1] = 0; t1.m[2] = row_point;
    t1.m[3] = 0; t1.m[4] = 1; t1.m[5] = col_point;
    t1.m[6] = 0; t1.m[7] = 0; t1.m[8] = 1;
    t2.m[0] = 1; t2.m[1] = 0; t2.m[2] = -row_point;
    t2.m[3] = 0; t2.m[4] = 1; t2.m[5] = -col_point;
    t2.m[6] = 0; t2.m[7] = 0; t2.m[8] = 1;
    try {
        VISIONDISCOVER_AI_HomMat2D_ a, b;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double acc = 0;
                for (int k = 0; k < 3; ++k) acc += t1.at(i, k) * rot.at(k, j);
                a.at(i, j) = acc;
            }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double acc = 0;
                for (int k = 0; k < 3; ++k) acc += a.at(i, k) * t2.at(k, j);
                b.at(i, j) = acc;
            }
        compose_new(b, *h, out);
        return VISIONDISCOVER_AI_OK;
    } VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_scale(VISIONDISCOVER_AI_HMAT2D h, double sx, double sy, double row_point, double col_point, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    VISIONDISCOVER_AI_REQUIRE(sx != 0 && sy != 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "缩放系数不能为 0");
    /* S: Row *= sy, Col *= sx (sx 沿 Column, sy 沿 Row) */
    VISIONDISCOVER_AI_HomMat2D_ s;
    s.m[0] = sy; s.m[1] = 0; s.m[2] = 0;
    s.m[3] = 0; s.m[4] = sx; s.m[5] = 0;
    s.m[6] = 0; s.m[7] = 0; s.m[8] = 1;
    VISIONDISCOVER_AI_HomMat2D_ t1, t2;
    t1.m[0] = 1; t1.m[1] = 0; t1.m[2] = row_point;
    t1.m[3] = 0; t1.m[4] = 1; t1.m[5] = col_point;
    t1.m[6] = 0; t1.m[7] = 0; t1.m[8] = 1;
    t2.m[0] = 1; t2.m[1] = 0; t2.m[2] = -row_point;
    t2.m[3] = 0; t2.m[4] = 1; t2.m[5] = -col_point;
    t2.m[6] = 0; t2.m[7] = 0; t2.m[8] = 1;
    try {
        VISIONDISCOVER_AI_HomMat2D_ a, b;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double acc = 0;
                for (int k = 0; k < 3; ++k) acc += t1.at(i, k) * s.at(k, j);
                a.at(i, j) = acc;
            }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double acc = 0;
                for (int k = 0; k < 3; ++k) acc += a.at(i, k) * t2.at(k, j);
                b.at(i, j) = acc;
            }
        compose_new(b, *h, out);
        return VISIONDISCOVER_AI_OK;
    } VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_comp(VISIONDISCOVER_AI_HMAT2D left, VISIONDISCOVER_AI_HMAT2D right, VISIONDISCOVER_AI_HMAT2D* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(left);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    rc = check_handle(right);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try { compose_new(*left, *right, out); return VISIONDISCOVER_AI_OK; } VISIONDISCOVER_AI_CATCH_ALL()
}
