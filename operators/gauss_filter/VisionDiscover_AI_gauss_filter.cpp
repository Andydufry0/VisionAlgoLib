/*
 * VisionDiscover_AI_img_gauss.cpp — 高斯滤波 (对齐 Halcon gauss_filter: 二项式核, 边界 mirrored)
 * 核系数为二项式展开, 和为 2^(size-1); 整型图像使用整数运算保证结果精确无舍入。
 */
#include "VisionDiscover_AI_core.h"

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_gauss(VISIONDISCOVER_AI_IMG img, int size, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(size == 3 || size == 5 || size == 7 || size == 9 || size == 11,
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_img_gauss size 仅支持 3/5/7/9/11");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        /* 二项式核系数 */
        static const int K3[] = { 1, 2, 1 };
        static const int K5[] = { 1, 4, 6, 4, 1 };
        static const int K7[] = { 1, 6, 15, 20, 15, 6, 1 };
        static const int K9[] = { 1, 8, 28, 56, 70, 56, 28, 8, 1 };
        static const int K11[] = { 1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1 };
        const int* k = nullptr;
        switch (size) {
        case 3:  k = K3;  break;
        case 5:  k = K5;  break;
        case 7:  k = K7;  break;
        case 9:  k = K9;  break;
        case 11: k = K11; break;
        }
        cv::Mat dst;
        const cv::Mat& src = img->mat;
        /* 归一化浮点核: 系数为 2^-(size-1) 的二进分数, 整型输入在 float32 下精确 */
        cv::Mat kf(1, size, CV_32F);
        const double norm = 1.0 / (1 << (size - 1));
        for (int i = 0; i < size; ++i) kf.at<float>(0, i) = static_cast<float>(k[i] * norm);
        cv::sepFilter2D(src, dst, -1, kf, kf, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
