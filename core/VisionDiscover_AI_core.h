/*
 * VisionDiscover_AI_core.h — 库内部公共基础设施 (不导出)
 * 包含: 内部句柄结构 / 错误机制 / 图像类型映射 / 坐标角度约定 / 区域掩码工具
 *
 * 坐标与角度约定 (对齐 Halcon):
 *   - Row 向下为正, Column 向右为正, 原点左上;
 *   - 正角度 phi 旋转 (作用于 (Row, Column) 向量):
 *       Row' =  cos(phi)*Row + sin(phi)*Column
 *       Col' = -sin(phi)*Row + cos(phi)*Column
 *     即矩形/测量主轴单位向量 u = (sin(phi), cos(phi)), 垂直向量 v = (cos(phi), -sin(phi));
 *     标准显示 (Row 向下) 中正角度呈屏幕顺时针。
 */
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <string>
#include <vector>
#include "VisionDiscover_AI.h"

/* ---------- 内部句柄结构 ---------- */
struct VISIONDISCOVER_AI_Image_ {
    cv::Mat mat;   /* CV_8UC1/CV_16UC1/CV_16SC1/CV_32FC1 灰度, 或 CV_8UC3 彩色(仅读写/rgb1_to_gray) */
};

/* 区域: 对象元组, 每个元素 = 0/255 掩码 + 掩码左上角的全局 (Row, Col) 偏移 */
struct VISIONDISCOVER_AI_RegionItem {
    cv::Mat mask;  /* CV_8UC1, 0 或 255 */
    int r0 = 0;
    int c0 = 0;
};
struct VISIONDISCOVER_AI_Region_ {
    std::vector<VISIONDISCOVER_AI_RegionItem> items;
};

/* XLD 亚像素轮廓元组 */
struct VISIONDISCOVER_AI_Contour_ {
    std::vector<double> rows;
    std::vector<double> cols;
};
struct VISIONDISCOVER_AI_Cnt_ {
    std::vector<VISIONDISCOVER_AI_Contour_> contours;
};

/* 2D 齐次变换矩阵: 行主序 3x3, 作用于列向量 (Row, Column, 1)^T */
struct VISIONDISCOVER_AI_HomMat2D_ {
    double m[9];
    double& at(int r, int c) { return m[r * 3 + c]; }
    double at(int r, int c) const { return m[r * 3 + c]; }
};

/* 测量句柄 */
struct VISIONDISCOVER_AI_Caliper_ {
    double row, col, phi, length1, length2;
    int width, height;   /* 目标图像尺寸 */
    int interp;          /* 0=nearest_neighbor, 1=bilinear */
};

namespace dd {

/* ---------- 错误机制 (线程局部) ---------- */
int set_error(int code, const std::string& msg);
const std::string& last_error();

/* 便捷校验宏: 失败时设置错误并 return code */
#define VISIONDISCOVER_AI_REQUIRE(cond, code, msg) \
    do { if (!(cond)) return dd::set_error((code), (msg)); } while (0)
#define VISIONDISCOVER_AI_REQUIRE_NOT_NULL(p) \
    do { if ((p) == nullptr) return dd::set_error(VISIONDISCOVER_AI_ERR_NULL_POINTER, #p " 为 NULL"); } while (0)
#define VISIONDISCOVER_AI_CATCH_ALL() \
    catch (const cv::Exception& e) { return dd::set_error(VISIONDISCOVER_AI_ERR_INTERNAL, std::string("OpenCV: ") + e.what()); } \
    catch (const std::exception& e) { return dd::set_error(VISIONDISCOVER_AI_ERR_INTERNAL, std::string("std: ") + e.what()); } \
    catch (...) { return dd::set_error(VISIONDISCOVER_AI_ERR_INTERNAL, "未知内部异常"); }

/* ---------- 图像类型映射 ---------- */
/* cv 深度 -> Halcon 类型名; 未知返回 nullptr */
const char* depth_to_type(int cv_depth);
/* Halcon 类型名 -> cv 深度; 非法返回 -1 */
int type_to_depth(const char* type);
/* 类型名 -> 类型满量程 (byte=255, uint2=65535, int2=32767, real=1.0) */
double type_max_gray(const char* type);

/* 句柄校验 */
inline bool valid_image(VISIONDISCOVER_AI_IMG h)   { return h != nullptr && !h->mat.empty(); }
inline bool valid_region(VISIONDISCOVER_AI_REG h) { return h != nullptr; }

/* 单通道灰度校验: 通过返回 "" 否则返回错误描述 */
const char* check_gray(const cv::Mat& m);

/* ---------- 类型饱和 ---------- */
inline double clamp_gray(double v, int depth) {
    switch (depth) {
    case CV_8U:  return v < 0 ? 0 : (v > 255 ? 255 : v);
    case CV_16U: return v < 0 ? 0 : (v > 65535 ? 65535 : v);
    case CV_16S: return v < -32768 ? -32768 : (v > 32767 ? 32767 : v);
    default:     return v; /* CV_32F 不饱和 */
    }
}

/* ---------- 角度/坐标 ---------- */
inline void dir_from_angle(double phi, double& drow, double& dcol) {
    drow = std::sin(phi);
    dcol = std::cos(phi);
}
inline double angle_from_dir(double drow, double dcol) {
    return std::atan2(drow, dcol);
}
/* 归一化到 (-PI/2, PI/2] (smallest_rectangle2 输出约定) */
double normalize_phi_half(double phi);
/* 归一化到 [0, 2PI) */
double normalize_phi_2pi(double phi);

/* (Row,Col) 3x3 齐次矩阵 -> OpenCV 正向映射矩阵 (xy 序)。
 * 注意: OpenCV warpAffine/warpPerspective 默认将传入矩阵先求逆再采样,
 * 因此必须传入 正向映射 (src→dst) 矩阵: M_cv = P · H · P (P 为交换 (Row,Col) 的置换阵) */
inline cv::Matx23d to_cv_affine(const VISIONDISCOVER_AI_HomMat2D_& h) {
    return cv::Matx23d(h.at(1, 1), h.at(1, 0), h.at(1, 2),
                       h.at(0, 1), h.at(0, 0), h.at(0, 2));
}
/* (Row,Col) 3x3 齐次矩阵 -> OpenCV 3x3 warpPerspective 正向映射矩阵 */
inline cv::Matx33d to_cv_projective(const VISIONDISCOVER_AI_HomMat2D_& h) {
    return cv::Matx33d(h.at(1, 1), h.at(1, 0), h.at(1, 2),
                       h.at(0, 1), h.at(0, 0), h.at(0, 2),
                       h.at(2, 1), h.at(2, 0), h.at(2, 2));
}

/* ---------- 区域掩码工具 ---------- */
/* 区域元素包围盒 (全局坐标); 空掩码返回 false */
bool region_item_bbox(const VISIONDISCOVER_AI_RegionItem& it, int& row1, int& col1, int& row2, int& col2);
/* 像素点集 -> 区域元素 (自动求包围盒偏移) */
void points_to_item(const std::vector<cv::Point>& pts, VISIONDISCOVER_AI_RegionItem& out);
/* 整数四舍五入到最近偶数? 否: 四舍五入到最近整数 */
inline int iround(double v) { return static_cast<int>(std::floor(v + 0.5)); }

/* 字符串枚举比较 */
inline bool str_eq(const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; }

} /* namespace dd */
