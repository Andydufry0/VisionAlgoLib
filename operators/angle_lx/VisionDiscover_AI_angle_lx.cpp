/*
 * VisionDiscover_AI_geo_angle_lx.cpp — 几何计算 (对齐 Halcon angle_lx / angle_ll / distance_pp / distance_pl)
 * 角度约定对齐 Halcon: 相对 Column 轴, 正方向为 (Row, Column) 平面数学正方向, 范围 (-π, π]。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_angle_lx(double row1, double col1, double row2, double col2, double* angle) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(angle);
    *angle = dd::angle_from_dir(row2 - row1, col2 - col1);
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_angle_ll(double row_a, double col_a, double row_b, double col_b,
                       double row_c, double col_c, double row_d, double col_d, double* angle) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(angle);
    const double a1 = dd::angle_from_dir(row_b - row_a, col_b - col_a);
    const double a2 = dd::angle_from_dir(row_d - row_c, col_d - col_c);
    double ang = a2 - a1;
    /* 归一化到 (-π, π] */
    const double PI = 3.14159265358979323846;
    const double TWO_PI = 2 * PI;
    ang = std::fmod(ang, TWO_PI);
    if (ang <= -PI) ang += TWO_PI;
    if (ang > PI) ang -= TWO_PI;
    *angle = ang;
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_dist_pp(double row1, double col1, double row2, double col2, double* distance) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(distance);
    const double dr = row2 - row1, dc = col2 - col1;
    *distance = std::sqrt(dr * dr + dc * dc);
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_dist_pl(double row, double col, double row1, double col1, double row2, double col2, double* distance) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(distance);
    const double dr = row2 - row1, dc = col2 - col1;
    const double len2 = dr * dr + dc * dc;
    VISIONDISCOVER_AI_REQUIRE(len2 > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "直线两端点重合");
    /* |cross((B-A), (P-A))| / |B-A| */
    const double cr = dr * (col - col1) - dc * (row - row1);
    *distance = std::fabs(cr) / std::sqrt(len2);
    return VISIONDISCOVER_AI_OK;
}
