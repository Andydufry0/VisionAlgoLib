/*
 * VisionDiscover_AI_get_img_size.cpp — 图像尺寸/类型查询 (对齐 Halcon get_image_size / get_image_type)
 */
#include "VisionDiscover_AI_core.h"
#include <cstdio>

VISIONDISCOVER_AI_API int VisionDiscover_AI_get_img_size(VISIONDISCOVER_AI_IMG img, int* width, int* height) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(width);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(height);
    *width = img->mat.cols;
    *height = img->mat.rows;
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_get_img_type(VISIONDISCOVER_AI_IMG img, char* type_buf, int buf_len) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type_buf);
    const char* t = (img->mat.type() == CV_8UC3) ? "byte" : dd::depth_to_type(img->mat.depth());
    VISIONDISCOVER_AI_REQUIRE(t != nullptr, VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "图像类型不支持");
    VISIONDISCOVER_AI_REQUIRE(buf_len >= static_cast<int>(std::strlen(t)) + 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               "type_buf 容量不足");
    std::snprintf(type_buf, buf_len, "%s", t);
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_get_gray(VISIONDISCOVER_AI_IMG img, int row, int col, double* value) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(value);
    VISIONDISCOVER_AI_REQUIRE(row >= 0 && row < img->mat.rows && col >= 0 && col < img->mat.cols,
               VISIONDISCOVER_AI_ERR_ROI_OUT_OF_BOUNDS, "像素坐标越界");
    const cv::Mat& m = img->mat;
    switch (m.depth()) {
    case CV_8U:  *value = m.at<uchar>(row, col); break;
    case CV_16U: *value = m.at<ushort>(row, col); break;
    case CV_16S: *value = m.at<short>(row, col); break;
    case CV_32F: *value = m.at<float>(row, col); break;
    default: return dd::set_error(VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "图像类型不支持");
    }
    return VISIONDISCOVER_AI_OK;
}
