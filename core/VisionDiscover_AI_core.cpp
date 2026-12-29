/*
 * dd_core.cpp — 库内部公共基础设施实现
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <cstring>
#include <mutex>

namespace {
/* 现场目标机通常 4~8 线程: 库加载时将 OpenCV 默认线程池上限压到 8 (调用方仍可显式调小);
 * OCR/EdgeMatch 各自也有 <=8 的环境/参数钳制。 */
struct OpenCVThreadCap {
    OpenCVThreadCap() {
        if (cv::getNumThreads() > 8) cv::setNumThreads(8);
    }
};
const OpenCVThreadCap g_open_cv_thread_cap;
}

namespace dd {

/* ---------- 错误机制: 线程局部最近错误 ---------- */
static thread_local std::string t_last_error;

int set_error(int code, const std::string& msg) {
    t_last_error = msg;
    return code;
}

const std::string& last_error() {
    return t_last_error;
}

/* ---------- 图像类型映射 ---------- */
const char* depth_to_type(int cv_depth) {
    switch (cv_depth) {
    case CV_8U:  return "byte";
    case CV_16U: return "uint2";
    case CV_16S: return "int2";
    case CV_32F: return "real";
    default:     return nullptr;
    }
}

int type_to_depth(const char* type) {
    if (type == nullptr) return -1;
    if (std::strcmp(type, "byte")  == 0) return CV_8U;
    if (std::strcmp(type, "uint2") == 0) return CV_16U;
    if (std::strcmp(type, "int2")  == 0) return CV_16S;
    if (std::strcmp(type, "real")  == 0) return CV_32F;
    return -1;
}

double type_max_gray(const char* type) {
    if (type != nullptr) {
        if (std::strcmp(type, "byte")  == 0) return 255.0;
        if (std::strcmp(type, "uint2") == 0) return 65535.0;
        if (std::strcmp(type, "int2")  == 0) return 32767.0;
        if (std::strcmp(type, "real")  == 0) return 1.0;
    }
    return 255.0;
}

const char* check_gray(const cv::Mat& m) {
    if (m.channels() != 1)
        return "算子仅支持单通道灰度图像";
    if (depth_to_type(m.depth()) == nullptr)
        return "算子仅支持 byte/uint2/int2/real 灰度类型";
    return nullptr;
}

/* ---------- 角度归一化 ---------- */
double normalize_phi_half(double phi) {
    /* 归一化到 (-PI/2, PI/2] */
    const double PI = 3.14159265358979323846;
    while (phi <= -PI / 2.0) phi += PI;
    while (phi >  PI / 2.0)  phi -= PI;
    return phi;
}

double normalize_phi_2pi(double phi) {
    const double TWO_PI = 6.28318530717958647692;
    phi = std::fmod(phi, TWO_PI);
    if (phi < 0) phi += TWO_PI;
    return phi;
}

/* ---------- 区域掩码工具 ---------- */
bool region_item_bbox(const VISIONDISCOVER_AI_RegionItem& it, int& row1, int& col1, int& row2, int& col2) {
    if (it.mask.empty()) return false;
    /* 性能: cv::boundingRect SIMD 直算非零包围盒 (与逐像素扫描结果一致) */
    const cv::Rect bbox = cv::boundingRect(it.mask);
    if (bbox.width == 0) return false;
    row1 = it.r0 + bbox.y;
    col1 = it.c0 + bbox.x;
    row2 = it.r0 + bbox.y + bbox.height - 1;
    col2 = it.c0 + bbox.x + bbox.width - 1;
    return true;
}

void points_to_item(const std::vector<cv::Point>& pts, VISIONDISCOVER_AI_RegionItem& out) {
    out.mask.release();
    out.r0 = out.c0 = 0;
    if (pts.empty()) return;
    int minR = pts[0].y, minC = pts[0].x, maxR = pts[0].y, maxC = pts[0].x;
    for (const auto& p : pts) {
        if (p.y < minR) minR = p.y;
        if (p.y > maxR) maxR = p.y;
        if (p.x < minC) minC = p.x;
        if (p.x > maxC) maxC = p.x;
    }
    out.r0 = minR;
    out.c0 = minC;
    out.mask.create(maxR - minR + 1, maxC - minC + 1, CV_8UC1);
    out.mask.setTo(0);
    for (const auto& p : pts)
        out.mask.at<uchar>(p.y - minR, p.x - minC) = 255;
}

} /* namespace dd */

/* ============================ 公共导出函数 ============================ */
#define DD_VERSION "1.0.0"

VISIONDISCOVER_AI_API const char* VisionDiscover_AI_get_ver(void) {
    return DD_VERSION;
}

VISIONDISCOVER_AI_API const char* VisionDiscover_AI_get_err(void) {
    return dd::last_error().c_str();
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_clr_err(void) {
    dd::set_error(VISIONDISCOVER_AI_OK, "");
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_img_free(VISIONDISCOVER_AI_IMG h) {
    delete h;
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_reg_free(VISIONDISCOVER_AI_REG h) {
    delete h;
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_cnt_free(VISIONDISCOVER_AI_CNT h) {
    delete h;
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_hmat2d_free(VISIONDISCOVER_AI_HMAT2D h) {
    delete h;
}

VISIONDISCOVER_AI_API void VisionDiscover_AI_cal_free(VISIONDISCOVER_AI_CAL h) {
    delete h;
}
