/*
 * VisionDiscover_AI_rd_img.cpp — 图像读取/写入/复制 + 彩色转灰度 (对齐 Halcon read_image/write_image/copy_image/rgb1_to_gray)
 */
#include "VisionDiscover_AI_core.h"

VISIONDISCOVER_AI_API int VisionDiscover_AI_rd_img(const char* path, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(path);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        cv::Mat m = cv::imread(path, cv::IMREAD_UNCHANGED);
        if (m.empty())
            return dd::set_error(VISIONDISCOVER_AI_ERR_IO, std::string("读取图像失败: ") + path);
        /* 4 通道 (含 alpha) 统一转 3 通道 BGR */
        if (m.type() == CV_8UC4 || m.type() == CV_16UC4) {
            cv::cvtColor(m, m, cv::COLOR_BGRA2BGR);
        }
        const int d = m.depth();
        const bool ok = (m.channels() == 1 && (d == CV_8U || d == CV_16U || d == CV_16S || d == CV_32F)) ||
                        (m.type() == CV_8UC3);
        VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED,
                   "读取图像类型不支持: 仅支持灰度 byte/uint2/int2/real 或 3 通道 byte");
        VISIONDISCOVER_AI_IMG h = new VISIONDISCOVER_AI_Image_{ m };
        *out = h;
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_wr_img(VISIONDISCOVER_AI_IMG img, const char* path) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(path);
    try {
        std::vector<int> params;
        /* 16bit 灰度仅 png/tiff 支持, 其余按 png 写避免报错 */
        if (img->mat.depth() == CV_16U)
            params = { cv::IMWRITE_PNG_COMPRESSION, 3 };
        bool ok = cv::imwrite(path, img->mat, params);
        VISIONDISCOVER_AI_REQUIRE(ok, VISIONDISCOVER_AI_ERR_IO, std::string("写图像失败: ") + path);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_copy_img(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        *out = new VISIONDISCOVER_AI_Image_{ img->mat.clone() };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_rgb2gray(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        VISIONDISCOVER_AI_REQUIRE(img->mat.type() == CV_8UC3, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED,
                   "VisionDiscover_AI_img_rgb2gray 仅支持 3 通道 byte 彩色图像");
        /* OpenCV 存储顺序为 BGR: ch0=B, ch1=G, ch2=R */
        cv::Mat gray;
        cv::transform(img->mat, gray,
                      cv::Matx13f(0.114f, 0.587f, 0.299f)); /* B*0.114 + G*0.587 + R*0.299 */
        *out = new VISIONDISCOVER_AI_Image_{ gray };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
