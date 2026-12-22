/*
 * VisionDiscover_AI_img_crop_rect.cpp — ROI 裁剪 + 镜像 + 旋转 + 缩放
 * (对齐 Halcon crop_rectangle1 / mirror_image / rotate_image / zoom_image_size / zoom_image_factor)
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_crop_rect(VISIONDISCOVER_AI_IMG img, int row1, int col1, int row2, int col2, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(row1 >= 0 && col1 >= 0 && row2 >= row1 && col2 >= col1 &&
               row2 < img->mat.rows && col2 < img->mat.cols,
               VISIONDISCOVER_AI_ERR_ROI_OUT_OF_BOUNDS, "裁剪矩形越界或非法");
    try {
        *out = new VISIONDISCOVER_AI_Image_{ img->mat(cv::Range(row1, row2 + 1), cv::Range(col1, col2 + 1)).clone() };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mirror(VISIONDISCOVER_AI_IMG img, const char* direction, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(direction);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        cv::Mat dst;
        if (dd::str_eq(direction, "row")) {
            cv::flip(img->mat, dst, 0);           /* 上下翻转 */
        } else if (dd::str_eq(direction, "column")) {
            cv::flip(img->mat, dst, 1);           /* 左右翻转 */
        } else if (dd::str_eq(direction, "both")) {
            cv::flip(img->mat, dst, -1);
        } else if (dd::str_eq(direction, "diagonal")) {
            cv::transpose(img->mat, dst);
        } else {
            return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                "VisionDiscover_AI_img_mirror direction 仅支持 'row'/'column'/'both'/'diagonal'");
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_rot(VISIONDISCOVER_AI_IMG img, double phi, double row_origin, double col_origin, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        /* H = T(P) · Rot(phi) · T(-P), 作用于 (Row, Col) */
        const double c = std::cos(phi), s = std::sin(phi);
        VISIONDISCOVER_AI_HomMat2D_ h;
        h.m[0] = c;                h.m[1] = s;                 h.m[2] = row_origin - (c * row_origin + s * col_origin);
        h.m[3] = -s;               h.m[4] = c;                 h.m[5] = col_origin - (-s * row_origin + c * col_origin);
        h.m[6] = 0;                h.m[7] = 0;                 h.m[8] = 1;
        const cv::Matx23d m = dd::to_cv_affine(h);
        cv::Mat dst;
        cv::warpAffine(img->mat, dst, m, img->mat.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

namespace {
int interp_from_str(const char* s, int& flag) {
    if (dd::str_eq(s, "nearest_neighbor")) flag = cv::INTER_NEAREST;
    else if (dd::str_eq(s, "bilinear"))    flag = cv::INTER_LINEAR;
    else if (dd::str_eq(s, "bicubic"))     flag = cv::INTER_CUBIC;
    else return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
        "interpolation 仅支持 'nearest_neighbor'/'bilinear'/'bicubic'");
    return VISIONDISCOVER_AI_OK;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_zoom_sz(VISIONDISCOVER_AI_IMG img, int width, int height, const char* interpolation, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(width > 0 && height > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "目标尺寸必须 > 0");
    int flag = 0;
    int rc = interp_from_str(interpolation, flag);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        cv::Mat dst;
        cv::resize(img->mat, dst, cv::Size(width, height), 0, 0, flag);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_zoom_fac(VISIONDISCOVER_AI_IMG img, double scale_row, double scale_col, const char* interpolation, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(scale_row > 0 && scale_col > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "缩放系数必须 > 0");
    int flag = 0;
    int rc = interp_from_str(interpolation, flag);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        const int nw = dd::iround(img->mat.cols * scale_col);
        const int nh = dd::iround(img->mat.rows * scale_row);
        VISIONDISCOVER_AI_REQUIRE(nw > 0 && nh > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "缩放后尺寸必须 > 0");
        cv::Mat dst;
        cv::resize(img->mat, dst, cv::Size(nw, nh), 0, 0, flag);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
