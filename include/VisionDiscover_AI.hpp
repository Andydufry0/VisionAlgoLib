/*
 * ============================================================================
 *  VisionDiscover_AI.hpp — VisionDiscover_AI C++ 封装库 (header-only)
 * ============================================================================
 *  用途:
 *    把 VisionDiscover_AI.h 的 C 接口封装为 RAII + 异常风格的 C++ API, 调用方无需手工
 *    配对 free、无需手写 capacity 两段式查询。
 *
 *  使用方式:
 *    #include "VisionDiscover_AI.hpp"
 *    #pragma comment(lib, "VisionDiscover_AI.lib")   // MSVC; 其他编译器用 -l
 *
 *    VisionDiscover_AI::Image img = VisionDiscover_AI::Image::read("part.png");
 *    VisionDiscover_AI::Region reg = img.threshold(80, 255).connected();
 *    for (const auto& c : reg.areaCenter()) { ... }
 *
 *  设计约定:
 *    1. 句柄全部 RAII: 析构自动调用 VisionDiscover_AI_*_free, 移动语义转移所有权, 禁止拷贝;
 *       拷贝请显式调用 clone() / copy()。
 *    2. 失败抛 VisionDiscover_AI::Error (std::runtime_error 子类, code() 返回 VISIONDISCOVER_AIStatus)。
 *       不抛到 C 层, 因为本头文件只被 C++ 调用方包含。
 *    3. 元组类输出统一返回 std::vector<T>, 内部完成 capacity=0 查询 + 分配 + 回填。
 *    4. 坐标系/角度/类型字符串语义与 VisionDiscover_AI.h 完全一致:
 *       Row 向下、Column 向右、角度弧度、type ∈ {byte,uint2,int2,real}。
 *    5. 本头文件只依赖 VisionDiscover_AI.h 与 C++17 标准库, 不依赖 OpenCV。
 * ============================================================================
 */
#ifndef VISIONDISCOVER_AI_HPP
#define VISIONDISCOVER_AI_HPP

#include "VisionDiscover_AI.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace VisionDiscover_AI {

/* ============================ 错误与内部工具 ============================ */

/** 算子调用失败时抛出的异常。code() 为 VISIONDISCOVER_AIStatus 或 AI 扩展负值错误码。 */
class Error : public std::runtime_error {
public:
    Error(int code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    /** 对应 VisionDiscover_AI.h 的状态码 (VISIONDISCOVER_AIStatus 或 OCR/QR/模板匹配扩展码)。 */
    int code() const noexcept { return code_; }

private:
    int code_;
};

namespace detail {

/** 状态码非 VISIONDISCOVER_AI_OK 时抛出 Error, 错误文本取自线程局部的 VisionDiscover_AI_get_err()。 */
inline void check(int rc) {
    if (rc == VISIONDISCOVER_AI_OK) return;
    const char* msg = VisionDiscover_AI_get_err();
    if (msg != nullptr && msg[0] != '\0') {
        throw Error(rc, std::string(msg));
    }
    throw Error(rc, "VisionDiscover_AI 调用失败, 状态码 " + std::to_string(rc));
}

/** 长度不一致的参数错误 (仅用于封装层参数适配)。 */
inline void require_same_size(std::size_t a, std::size_t b, const char* what) {
    if (a != b) throw Error(VISIONDISCOVER_AI_ERR_INVALID_PARAM, std::string(what) + " 长度不一致");
}

} /* namespace detail */

/* 前向声明: 类之间互有返回值/参数引用 */
class Image;
class Region;
class Contour;
class HomMat2D;
class Caliper;
class ShapeModel;

/* ============================ 结果结构体 ============================ */

/** 二维点 (Row 行坐标向下, Column 列坐标向右)。 */
struct Point {
    double row = 0.0;
    double col = 0.0;
};

/** 区域特征: 面积 + 亚像素质心。 */
struct AreaCenter {
    double area = 0.0;
    double row = 0.0;
    double col = 0.0;
};

/** 最小外接正矩形 (平行坐标轴, 闭区间)。 */
struct Rect1 {
    double row1 = 0.0, col1 = 0.0, row2 = 0.0, col2 = 0.0;
};

/** 最小外接旋转矩形: 中心 (row,col), 主轴角 phi, 主轴半长 length1, 垂直半宽 length2。 */
struct Rect2 {
    double row = 0.0, col = 0.0, phi = 0.0, length1 = 0.0, length2 = 0.0;
};

/** 轮廓直线拟合结果: 线段端点 + 法线式 nx*row + ny*col = dist。 */
struct LineFit {
    double rowBegin = 0.0, colBegin = 0.0;
    double rowEnd = 0.0, colEnd = 0.0;
    double nx = 0.0, ny = 0.0, dist = 0.0;
};

/** 轮廓圆拟合结果; point_order: 0=positive, 1=negative。 */
struct CircleFit {
    double row = 0.0, col = 0.0, radius = 0.0;
    double startPhi = 0.0, endPhi = 0.0;
    int pointOrder = 0;
};

/** 卡尺单边缘: 亚像素坐标、带符号梯度幅值、到上一边缘的距离 (首个边缘为 0)。 */
struct EdgePoint {
    double row = 0.0, col = 0.0, amplitude = 0.0, distance = 0.0;
};

/** 卡尺边缘对: 起止边缘坐标/幅值、内宽 pairWidth、外宽 pairSize。 */
struct EdgePair {
    double rowBegin = 0.0, colBegin = 0.0, ampFirst = 0.0;
    double rowEnd = 0.0, colEnd = 0.0, ampSecond = 0.0;
    double pairWidth = 0.0, pairSize = 0.0;
};

/** OCR 识别结果: 4 角点 [col0,row0,...,col3,row3] (左上→右上→右下→左下) + 置信度 + UTF-8 文本。 */
struct OcrResult {
    std::array<double, 8> box{};
    double confidence = 0.0;
    std::string text;
};

/** 二维码识别结果: 4 角点 [col0,row0,...,col3,row3] + UTF-8 内容。 */
struct QrResult {
    std::array<double, 8> box{};
    std::string text;
};

/** 形状模板匹配结果: 模板中心绝对坐标 + 角度(弧度) + 分数。 */
struct ShapeMatch {
    double row = 0.0, col = 0.0, angle = 0.0, score = 0.0;
};

/* ============================ 区域 Region ============================ */

/**
 * 区域对象元组 (对标 Halcon HRegion)。
 * 每个元素是带全局偏移的 0/255 掩码; 元组可含多个对象。
 */
class Region {
public:
    Region() = default;
    /** 接管一个裸句柄 (所有权转移给本对象)。 */
    explicit Region(VISIONDISCOVER_AI_REG handle) : h_(handle) {}

    ~Region() { reset(); }
    Region(Region&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    Region& operator=(Region&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;

    /** 底层 C 句柄 (可为 nullptr)。 */
    VISIONDISCOVER_AI_REG get() const { return h_; }
    /** 放弃所有权并返回裸句柄, 调用方负责 VisionDiscover_AI_reg_free。 */
    VISIONDISCOVER_AI_REG release() { VISIONDISCOVER_AI_REG h = h_; h_ = nullptr; return h; }
    /** 释放当前句柄 (可重复调用)。 */
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_reg_free(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /**
     * 生成平行坐标轴矩形 (闭区间)。
     * @param row1,col1 左上角坐标; @param row2,col2 右下角坐标。
     */
    static Region rect(int row1, int col1, int row2, int col2) {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_crt_reg_rect(row1, col1, row2, col2, &r));
        return Region(r);
    }

    /**
     * 生成任意方向矩形。
     * @param row,col 中心; @param phi 主轴角(弧度); @param length1 主轴半长; @param length2 垂直半宽。
     */
    static Region rotatedRect(double row, double col, double phi, double length1, double length2) {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_crt_reg_rrect(row, col, phi, length1, length2, &r));
        return Region(r);
    }

    /** 生成圆区域。@param row,col 圆心; @param radius 半径。 */
    static Region circle(double row, double col, double radius) {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_crt_reg_cir(row, col, radius, &r));
        return Region(r);
    }

    /**
     * 由离散像素点集生成区域。
     * @param rows 行坐标数组; @param cols 列坐标数组 (两者长度必须一致)。
     */
    static Region points(const std::vector<int>& rows, const std::vector<int>& cols) {
        detail::require_same_size(rows.size(), cols.size(), "rows/cols");
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_crt_reg_pts(rows.data(), cols.data(), static_cast<int>(rows.size()), &r));
        return Region(r);
    }

    /** 元组内对象个数 (对标 Halcon count_obj)。 */
    int count() const {
        int n = 0;
        detail::check(VisionDiscover_AI_reg_obj_cnt(h_, &n));
        return n;
    }

    /** 提取第 index 个对象 (0 基), 对标 Halcon select_obj。 */
    Region select(int index) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_obj_sel(h_, index, &r));
        return Region(r);
    }

    /** 8 邻域连通域拆分, 每个连通域成为元组中一个对象 (对标 connection)。 */
    Region connected() const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_ext_conn(h_, &r));
        return Region(r);
    }

    /** 元组全部对象合并为单对象 (对标 union1)。 */
    Region unionAll() const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_union1(h_, &r));
        return Region(r);
    }

    /** 逐对象并集 (对标 union2; 长度不等时以各自末对象补齐)。 */
    Region unite(const Region& other) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_union2(h_, other.h_, &r));
        return Region(r);
    }

    /** 逐对象交集 (对标 intersection)。 */
    Region intersect(const Region& other) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_inter(h_, other.h_, &r));
        return Region(r);
    }

    /** 逐对象差集 this \ other (对标 difference)。 */
    Region subtract(const Region& other) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_diff(h_, other.h_, &r));
        return Region(r);
    }

    /**
     * 形状变换 (对标 shape_trans)。
     * @param shape ∈ {rectangle1, rectangle2, convex, inner_circle, outer_circle}。
     */
    Region shapeTransform(const std::string& shape) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_shape_trans(h_, shape.c_str(), &r));
        return Region(r);
    }

    /** 孔洞填充 (对标 fill_up)。 */
    Region fillUp() const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_fill_up(h_, &r));
        return Region(r);
    }

    /** 矩形结构元腐蚀; @param width,height 结构元尺寸。 */
    Region erodeRect(int width, int height) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_erode_rect(h_, width, height, &r));
        return Region(r);
    }
    /** 矩形结构元膨胀; @param width,height 结构元尺寸。 */
    Region dilateRect(int width, int height) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_dilate_rect(h_, width, height, &r));
        return Region(r);
    }
    /** 圆盘结构元腐蚀; @param radius 圆盘半径。 */
    Region erodeCircle(double radius) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_erode_cir(h_, radius, &r));
        return Region(r);
    }
    /** 圆盘结构元膨胀; @param radius 圆盘半径。 */
    Region dilateCircle(double radius) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_dilate_cir(h_, radius, &r));
        return Region(r);
    }
    /** 矩形开运算 (先腐蚀后膨胀)。 */
    Region openRect(int width, int height) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_open_rect(h_, width, height, &r));
        return Region(r);
    }
    /** 矩形闭运算 (先膨胀后腐蚀)。 */
    Region closeRect(int width, int height) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_close_rect(h_, width, height, &r));
        return Region(r);
    }
    /** 圆盘开运算。 */
    Region openCircle(double radius) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_open_cir(h_, radius, &r));
        return Region(r);
    }
    /** 圆盘闭运算。 */
    Region closeCircle(double radius) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_morph_close_cir(h_, radius, &r));
        return Region(r);
    }

    /**
     * 单特征筛选 (and 语义: minValue <= feature <= maxValue), 对标 select_shape。
     * @param feature ∈ {area,width,height,row,column,row1,column1,row2,column2,ra,rb,circularity}。
     */
    Region filter(const std::string& feature, double minValue, double maxValue) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_reg_shape_filter(h_, feature.c_str(), minValue, maxValue, &r));
        return Region(r);
    }

    /** 逐对象面积与亚像素质心 (对标 area_center)。 */
    std::vector<AreaCenter> areaCenter() const {
        int n = 0;
        detail::check(VisionDiscover_AI_reg_cal_ac(h_, nullptr, nullptr, nullptr, 0, &n));
        std::vector<AreaCenter> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> areas(n), rows(n), cols(n);
            detail::check(VisionDiscover_AI_reg_cal_ac(h_, areas.data(), rows.data(), cols.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] = AreaCenter{areas[i], rows[i], cols[i]};
            }
        }
        return out;
    }

    /** 逐对象最小外接正矩形 (对标 smallest_rectangle1)。 */
    std::vector<Rect1> boundingRects() const {
        int n = 0;
        detail::check(VisionDiscover_AI_reg_rect1(h_, nullptr, nullptr, nullptr, nullptr, 0, &n));
        std::vector<Rect1> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> r1(n), c1(n), r2(n), c2(n);
            detail::check(VisionDiscover_AI_reg_rect1(h_, r1.data(), c1.data(), r2.data(), c2.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] = Rect1{r1[i], c1[i], r2[i], c2[i]};
            }
        }
        return out;
    }

    /** 逐对象最小外接旋转矩形 (对标 smallest_rectangle2)。 */
    std::vector<Rect2> orientedRects() const {
        int n = 0;
        detail::check(VisionDiscover_AI_reg_rect2(h_, nullptr, nullptr, nullptr, nullptr, nullptr, 0, &n));
        std::vector<Rect2> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rows(n), cols(n), phis(n), l1(n), l2(n);
            detail::check(VisionDiscover_AI_reg_rect2(h_, rows.data(), cols.data(), phis.data(),
                                         l1.data(), l2.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] = Rect2{rows[i], cols[i], phis[i], l1[i], l2[i]};
            }
        }
        return out;
    }

    Region warpAffine(const HomMat2D& matrix) const;
    Region warpProjective(const HomMat2D& matrix) const;

private:
    VISIONDISCOVER_AI_REG h_ = nullptr;
};

/* ============================ 2D 变换 HomMat2D ============================ */

/**
 * 2D 齐次变换矩阵, 作用 (Row, Column, 1)^T (对标 Halcon hom_mat2d_*)。
 * 复合语义: 成员方法 translated/rotated/scaled 均为 "新变换 ∘ 当前", 即点先经当前矩阵。
 */
class HomMat2D {
public:
    HomMat2D() = default;
    explicit HomMat2D(VISIONDISCOVER_AI_HMAT2D handle) : h_(handle) {}

    ~HomMat2D() { reset(); }
    HomMat2D(HomMat2D&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    HomMat2D& operator=(HomMat2D&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    HomMat2D(const HomMat2D&) = delete;
    HomMat2D& operator=(const HomMat2D&) = delete;

    VISIONDISCOVER_AI_HMAT2D get() const { return h_; }
    VISIONDISCOVER_AI_HMAT2D release() { VISIONDISCOVER_AI_HMAT2D h = h_; h_ = nullptr; return h; }
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_hmat2d_free(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /** 单位矩阵。 */
    static HomMat2D identity() {
        VISIONDISCOVER_AI_HMAT2D h = nullptr;
        detail::check(VisionDiscover_AI_hmat2d_id(&h));
        return HomMat2D(h);
    }

    /** 纯平移: tx 沿 Column, ty 沿 Row。 */
    static HomMat2D translation(double tx, double ty) {
        HomMat2D h = identity();
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_trans(h.h_, tx, ty, &out.h_));
        return out;
    }

    /** 绕点 (rowPoint, colPoint) 旋转 phi 弧度。 */
    static HomMat2D rotation(double phi, double rowPoint, double colPoint) {
        HomMat2D h = identity();
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_rot(h.h_, phi, rowPoint, colPoint, &out.h_));
        return out;
    }

    /** 绕点缩放: sx 沿 Column, sy 沿 Row。 */
    static HomMat2D scaling(double sx, double sy, double rowPoint, double colPoint) {
        HomMat2D h = identity();
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_scale(h.h_, sx, sy, rowPoint, colPoint, &out.h_));
        return out;
    }

    /** out = left · right (点先经 right, 再经 left)。 */
    static HomMat2D compose(const HomMat2D& left, const HomMat2D& right) {
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_comp(left.h_, right.h_, &out.h_));
        return out;
    }

    /**
     * 由参考位姿与目标位姿构造刚体变换。
     * @param row1,col1,angle1 参考位姿; @param row2,col2,angle2 目标位姿; 角度为弧度。
     */
    static HomMat2D fromPose(double row1, double col1, double angle1,
                             double row2, double col2, double angle2) {
        HomMat2D out;
        detail::check(VisionDiscover_AI_vec_angle2rig(row1, col1, angle1, row2, col2, angle2, &out.h_));
        return out;
    }

    /** 点对最小二乘刚体变换 (Kabsch); src/dst 至少 2 点。 */
    static HomMat2D rigid(const std::vector<Point>& src, const std::vector<Point>& dst) {
        return fit_points(src, dst, 0);
    }

    /** 点对最小二乘相似变换 (含等比缩放); src/dst 至少 2 点。 */
    static HomMat2D similarity(const std::vector<Point>& src, const std::vector<Point>& dst) {
        return fit_points(src, dst, 1);
    }

    /** 点对单应变换 (>=4 点, 齐次权重固定为 1)。 */
    static HomMat2D projective(const std::vector<Point>& src, const std::vector<Point>& dst) {
        detail::require_same_size(src.size(), dst.size(), "src/dst");
        if (src.size() < 4) throw Error(VISIONDISCOVER_AI_ERR_INVALID_PARAM, "投影变换至少需要 4 对点");
        const int n = static_cast<int>(src.size());
        std::vector<double> px(n), py(n), pw(n, 1.0), qx(n), qy(n), qw(n, 1.0);
        for (int i = 0; i < n; ++i) {
            px[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)].col;
            py[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)].row;
            qx[static_cast<std::size_t>(i)] = dst[static_cast<std::size_t>(i)].col;
            qy[static_cast<std::size_t>(i)] = dst[static_cast<std::size_t>(i)].row;
        }
        HomMat2D out;
        detail::check(VisionDiscover_AI_vec2proj(px.data(), py.data(), pw.data(),
                                    qx.data(), qy.data(), qw.data(), n, &out.h_));
        return out;
    }

    /** 在当前变换之后追加平移 (tx 沿 Column, ty 沿 Row)。 */
    HomMat2D translated(double tx, double ty) const {
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_trans(h_, tx, ty, &out.h_));
        return out;
    }
    /** 在当前变换之后追加绕点旋转。 */
    HomMat2D rotated(double phi, double rowPoint, double colPoint) const {
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_rot(h_, phi, rowPoint, colPoint, &out.h_));
        return out;
    }
    /** 在当前变换之后追加绕点缩放。 */
    HomMat2D scaled(double sx, double sy, double rowPoint, double colPoint) const {
        HomMat2D out;
        detail::check(VisionDiscover_AI_hmat2d_scale(h_, sx, sy, rowPoint, colPoint, &out.h_));
        return out;
    }

    /** 仿射点变换 (不做齐次除)。@return (row', col')。 */
    std::pair<double, double> transformPoint(double row, double col) const {
        double rt = 0.0, ct = 0.0;
        detail::check(VisionDiscover_AI_pt_warp_aff(h_, row, col, &rt, &ct));
        return std::make_pair(rt, ct);
    }
    /** 投影点变换 (做齐次除)。@return (row', col')。 */
    std::pair<double, double> transformPointProjective(double row, double col) const {
        double rt = 0.0, ct = 0.0;
        detail::check(VisionDiscover_AI_pt_warp_proj(h_, row, col, &rt, &ct));
        return std::make_pair(rt, ct);
    }

private:
    static HomMat2D fit_points(const std::vector<Point>& src, const std::vector<Point>& dst, int mode) {
        detail::require_same_size(src.size(), dst.size(), "src/dst");
        if (src.size() < 2) throw Error(VISIONDISCOVER_AI_ERR_INVALID_PARAM, "点对数量必须 >= 2");
        const int n = static_cast<int>(src.size());
        std::vector<double> px(n), py(n), qx(n), qy(n);
        for (int i = 0; i < n; ++i) {
            px[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)].col;
            py[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)].row;
            qx[static_cast<std::size_t>(i)] = dst[static_cast<std::size_t>(i)].col;
            qy[static_cast<std::size_t>(i)] = dst[static_cast<std::size_t>(i)].row;
        }
        HomMat2D out;
        const int rc = (mode == 0)
            ? VisionDiscover_AI_vec2rig(px.data(), py.data(), qx.data(), qy.data(), n, &out.h_)
            : VisionDiscover_AI_vec2sim(px.data(), py.data(), qx.data(), qy.data(), n, &out.h_);
        detail::check(rc);
        return out;
    }

    VISIONDISCOVER_AI_HMAT2D h_ = nullptr;
};

inline Region Region::warpAffine(const HomMat2D& matrix) const {
    VISIONDISCOVER_AI_REG r = nullptr;
    detail::check(VisionDiscover_AI_reg_warp_aff(matrix.get(), h_, &r));
    return Region(r);
}

inline Region Region::warpProjective(const HomMat2D& matrix) const {
    VISIONDISCOVER_AI_REG r = nullptr;
    detail::check(VisionDiscover_AI_reg_warp_proj(matrix.get(), h_, &r));
    return Region(r);
}

/* ============================ 轮廓 Contour ============================ */

/** 轮廓元组 (对标 Halcon HXLDCont)。 */
class Contour {
public:
    Contour() = default;
    explicit Contour(VISIONDISCOVER_AI_CNT handle) : h_(handle) {}

    ~Contour() { reset(); }
    Contour(Contour&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    Contour& operator=(Contour&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    Contour(const Contour&) = delete;
    Contour& operator=(const Contour&) = delete;

    VISIONDISCOVER_AI_CNT get() const { return h_; }
    VISIONDISCOVER_AI_CNT release() { VISIONDISCOVER_AI_CNT h = h_; h_ = nullptr; return h; }
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_cnt_free(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /** 元组内轮廓条数 (对标 count_obj)。 */
    int count() const {
        int n = 0;
        detail::check(VisionDiscover_AI_cnt_get_num(h_, &n));
        return n;
    }

    /** 第 index 条轮廓的亚像素点序列 (Row/Column 成对返回)。 */
    std::vector<Point> points(int index) const {
        int n = 0;
        detail::check(VisionDiscover_AI_cnt_get_pts(h_, index, nullptr, nullptr, 0, &n));
        std::vector<Point> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rows(n), cols(n);
            detail::check(VisionDiscover_AI_cnt_get_pts(h_, index, rows.data(), cols.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] = Point{rows[i], cols[i]};
            }
        }
        return out;
    }

    /**
     * 逐轮廓直线拟合 (对标 fit_line_contour_xld)。
     * @param algorithm ∈ {tukey, regression}; @param clippingFactor Tukey 截断系数 (>0)。
     */
    std::vector<LineFit> fitLines(const std::string& algorithm, double clippingFactor) const {
        int n = 0;
        detail::check(VisionDiscover_AI_cnt_ft_line(h_, algorithm.c_str(), clippingFactor,
                                       nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, 0, &n));
        std::vector<LineFit> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rb(n), cb(n), re(n), ce(n), nx(n), ny(n), d(n);
            detail::check(VisionDiscover_AI_cnt_ft_line(h_, algorithm.c_str(), clippingFactor,
                                           rb.data(), cb.data(), re.data(), ce.data(),
                                           nx.data(), ny.data(), d.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] =
                    LineFit{rb[i], cb[i], re[i], ce[i], nx[i], ny[i], d[i]};
            }
        }
        return out;
    }

    /**
     * 逐轮廓圆拟合 (对标 fit_circle_contour_xld)。
     * @param algorithm ∈ {algebraic, geometric}; @param maxIterations geometric 最大迭代次数。
     */
    std::vector<CircleFit> fitCircles(const std::string& algorithm, int maxIterations = 0) const {
        int n = 0;
        detail::check(VisionDiscover_AI_cnt_ft_cir(h_, algorithm.c_str(), maxIterations,
                                      nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, 0, &n));
        std::vector<CircleFit> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rows(n), cols(n), rad(n), sp(n), ep(n);
            std::vector<int> order(n);
            detail::check(VisionDiscover_AI_cnt_ft_cir(h_, algorithm.c_str(), maxIterations,
                                          rows.data(), cols.data(), rad.data(),
                                          sp.data(), ep.data(), order.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] =
                    CircleFit{rows[i], cols[i], rad[i], sp[i], ep[i], order[i]};
            }
        }
        return out;
    }

    Contour warpAffine(const HomMat2D& matrix) const {
        VISIONDISCOVER_AI_CNT c = nullptr;
        detail::check(VisionDiscover_AI_cnt_warp_aff(matrix.get(), h_, &c));
        return Contour(c);
    }

    Contour warpProjective(const HomMat2D& matrix) const {
        VISIONDISCOVER_AI_CNT c = nullptr;
        detail::check(VisionDiscover_AI_cnt_warp_proj(matrix.get(), h_, &c));
        return Contour(c);
    }

private:
    VISIONDISCOVER_AI_CNT h_ = nullptr;
};

/* ============================ 图像 Image ============================ */

/**
 * 图像句柄 (对标 Halcon HObject 单幅图像)。
 * 灰度类型: byte/uint2/int2/real; 彩色仅 byte 3 通道 (读写/转灰度/OCR/二维码)。
 */
class Image {
public:
    Image() = default;
    explicit Image(VISIONDISCOVER_AI_IMG handle) : h_(handle) {}

    ~Image() { reset(); }
    Image(Image&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    Image& operator=(Image&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    VISIONDISCOVER_AI_IMG get() const { return h_; }
    VISIONDISCOVER_AI_IMG release() { VISIONDISCOVER_AI_IMG h = h_; h_ = nullptr; return h; }
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_img_free(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /** 读图像 (png/bmp/jpg/tiff 等); 彩色图保持 3 通道。 */
    static Image read(const std::string& path) {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_rd_img(path.c_str(), &h));
        return Image(h);
    }

    /**
     * 生成常灰度值图像 (对标 gen_image_const)。
     * @param type ∈ {byte,uint2,int2,real}; @param width,height 尺寸; @param gray 常量灰度 (超范围饱和)。
     */
    static Image create(const std::string& type, int width, int height, double gray = 0.0) {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_crt_img_like(type.c_str(), width, height, gray, &h));
        return Image(h);
    }

    /** 写图像 (按文件扩展名编码)。 */
    void write(const std::string& path) const {
        detail::check(VisionDiscover_AI_wr_img(h_, path.c_str()));
    }

    /** 深拷贝图像。 */
    Image clone() const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_copy_img(h_, &h));
        return Image(h);
    }

    /** 图像宽度 (Column 方向像素数)。 */
    int width() const {
        int w = 0, h = 0;
        detail::check(VisionDiscover_AI_get_img_size(h_, &w, &h));
        return w;
    }

    /** 图像高度 (Row 方向像素数)。 */
    int height() const {
        int w = 0, h = 0;
        detail::check(VisionDiscover_AI_get_img_size(h_, &w, &h));
        return h;
    }

    /** 像素类型字符串: 'byte' | 'uint2' | 'int2' | 'real' (彩色返回 'byte')。 */
    std::string type() const {
        char buf[32] = {0};
        detail::check(VisionDiscover_AI_get_img_type(h_, buf, static_cast<int>(sizeof(buf))));
        return std::string(buf);
    }

    /** 读取单点灰度值。@param row,col 像素坐标 (必须在图像内)。 */
    double gray(int row, int col) const {
        double v = 0.0;
        detail::check(VisionDiscover_AI_img_get_gray(h_, row, col, &v));
        return v;
    }

    /** 像素类型转换 (整型四舍五入并饱和; real 保留浮点)。 */
    Image convertType(const std::string& typeName) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_conv_type(h_, typeName.c_str(), &h));
        return Image(h);
    }

    /** 彩色转灰度: gray = 0.299R + 0.587G + 0.114B (仅 3 通道 byte)。 */
    Image toGray() const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_rgb2gray(h_, &h));
        return Image(h);
    }

    /** 逐像素加法: out = (this + other) * mult + add。 */
    Image add(const Image& other, double mult = 1.0, double addValue = 0.0) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_add(h_, other.h_, mult, addValue, &h));
        return Image(h);
    }
    /** 逐像素减法: out = (this - other) * mult + sub。 */
    Image sub(const Image& other, double mult = 1.0, double subValue = 0.0) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_sub(h_, other.h_, mult, subValue, &h));
        return Image(h);
    }
    /** 逐像素乘法: out = this * other * mult + add。 */
    Image mul(const Image& other, double mult = 1.0, double addValue = 0.0) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_mul(h_, other.h_, mult, addValue, &h));
        return Image(h);
    }
    /** 绝对差 |this - other|。 */
    Image absDiff(const Image& other) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_absdiff(h_, other.h_, &h));
        return Image(h);
    }
    /** 灰度取反: byte:255-g, uint2:65535-g, int2:32767-g, real:1.0-g。 */
    Image inverted() const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_inv(h_, &h));
        return Image(h);
    }
    /** 逐像素最小值。 */
    Image minPixel(const Image& other) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_min(h_, other.h_, &h));
        return Image(h);
    }
    /** 逐像素最大值。 */
    Image maxPixel(const Image& other) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_max(h_, other.h_, &h));
        return Image(h);
    }
    /** 灰度线性变换: out = this * mult + add。 */
    Image scale(double mult, double addValue = 0.0) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_scale(h_, mult, addValue, &h));
        return Image(h);
    }

    /** ROI 裁剪, 闭区间 [row1,col1]..[row2,col2]; 越界报错。 */
    Image crop(int row1, int col1, int row2, int col2) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_crop_rect(h_, row1, col1, row2, col2, &h));
        return Image(h);
    }
    /** 镜像: @param direction ∈ {row(上下), column(左右), both, diagonal(转置)}。 */
    Image mirror(const std::string& direction) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_mirror(h_, direction.c_str(), &h));
        return Image(h);
    }
    /** 绕点 (rowOrigin,colOrigin) 旋转 phi 弧度; 输出同尺寸, 边界填 0。 */
    Image rotate(double phi, double rowOrigin, double colOrigin) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_warp_rot(h_, phi, rowOrigin, colOrigin, &h));
        return Image(h);
    }
    /** 缩放到指定尺寸; @param interpolation ∈ {nearest_neighbor, bilinear, bicubic}。 */
    Image zoomTo(int width, int height, const std::string& interpolation = "bilinear") const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_zoom_sz(h_, width, height, interpolation.c_str(), &h));
        return Image(h);
    }
    /** 按比例缩放: scaleRow 乘行向尺寸, scaleCol 乘列向尺寸。 */
    Image zoomBy(double scaleRow, double scaleCol, const std::string& interpolation = "bilinear") const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_zoom_fac(h_, scaleRow, scaleCol, interpolation.c_str(), &h));
        return Image(h);
    }

    /** 高斯滤波; @param size ∈ {3,5,7,9,11}; 边界 mirrored。 */
    Image gauss(int size) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_gauss(h_, size, &h));
        return Image(h);
    }
    /** 均值滤波; @param maskWidth,maskHeight 奇数核尺寸; 边界 mirrored。 */
    Image mean(int maskWidth, int maskHeight) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_mean(h_, maskWidth, maskHeight, &h));
        return Image(h);
    }
    /** 中值滤波; @param maskType ∈ {square,circle}; @param height,width 奇数; 不支持 int2。 */
    Image median(const std::string& maskType, int height, int width) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_median(h_, maskType.c_str(), height, width, &h));
        return Image(h);
    }
    /** 图像增强: out = g + factor * (g - mean(mask))。 */
    Image emphasize(int maskWidth, int maskHeight, double factor) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_emphasize(h_, maskWidth, maskHeight, factor, &h));
        return Image(h);
    }
    /** 直方图均衡化 (仅 byte)。 */
    Image equalizeHist() const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_eqhist(h_, &h));
        return Image(h);
    }

    /** 阈值分割: 输出 { minGray <= g <= maxGray } 的区域 (对标 threshold)。 */
    Region threshold(double minGray, double maxGray) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_img_thr_range(h_, minGray, maxGray, &r));
        return Region(r);
    }
    /**
     * 动态阈值 (对标 dyn_threshold)。
     * @param threshImage 阈值参考图 (尺寸/类型需一致);
     * @param offset 偏移;
     * @param lightDark ∈ {light,dark,equal,not_equal}。
     */
    Region thresholdLocal(const Image& threshImage, double offset,
                          const std::string& lightDark) const {
        VISIONDISCOVER_AI_REG r = nullptr;
        detail::check(VisionDiscover_AI_img_thr_local(h_, threshImage.h_, offset, lightDark.c_str(), &r));
        return Region(r);
    }

    /** 把区域绘制到图像副本; @param grayValue 绘制灰度; @param type ∈ {fill,margin}。 */
    Image paint(const Region& region, double grayValue, const std::string& type = "fill") const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_reg_paint(region.get(), h_, grayValue, type.c_str(), &h));
        return Image(h);
    }

    Image warpAffine(const HomMat2D& matrix) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_warp_aff(matrix.get(), h_, &h));
        return Image(h);
    }
    Image warpProjective(const HomMat2D& matrix) const {
        VISIONDISCOVER_AI_IMG h = nullptr;
        detail::check(VisionDiscover_AI_img_warp_proj(matrix.get(), h_, &h));
        return Image(h);
    }

    /**
     * 像素级轮廓提取 (对标 edges_sub_pix，使用 OpenCV Canny + findContours)。
     * @param filter 目前仅 'canny'; @param sigma 高斯平滑; @param threshold 滞后低阈值 (高阈值=2.5*threshold)。
     */
    Contour extractContours(const std::string& filter = "canny",
                            double sigma = 1.0, double threshold = 20.0) const {
        VISIONDISCOVER_AI_CNT c = nullptr;
        detail::check(VisionDiscover_AI_img_ext_cnt(h_, filter.c_str(), sigma, threshold, &c));
        return Contour(c);
    }

    /**
     * OCR 文字识别 (对标 text_ocr)。
     * @param roi 搜索区域, nullptr=全图; 多连通域逐区域识别;
     * @param confThreshold 置信度下限 [0,1]。
     * @return 每条文本的 4 角点、置信度、UTF-8 文本。
     */
    std::vector<OcrResult> ocr(const Region* roi, double confThreshold) const {
        VISIONDISCOVER_AI_REG region = (roi != nullptr) ? roi->get() : nullptr;
        int n = 0;
        detail::check(VisionDiscover_AI_img_ocr(h_, region, confThreshold, 0, nullptr, nullptr, nullptr, &n));
        std::vector<OcrResult> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> boxes(static_cast<std::size_t>(n) * 8);
            std::vector<double> confs(static_cast<std::size_t>(n));
            std::vector<char> texts(static_cast<std::size_t>(n) * VISIONDISCOVER_AI_OCR_TEXT_MAX, 0);
            detail::check(VisionDiscover_AI_img_ocr(h_, region, confThreshold, n,
                                       boxes.data(), confs.data(), texts.data(), &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                OcrResult item;
                for (int k = 0; k < 8; ++k) {
                    item.box[static_cast<std::size_t>(k)] = boxes[static_cast<std::size_t>(i) * 8 + k];
                }
                item.confidence = confs[static_cast<std::size_t>(i)];
                item.text = std::string(texts.data() + static_cast<std::size_t>(i) * VISIONDISCOVER_AI_OCR_TEXT_MAX);
                out[static_cast<std::size_t>(i)] = std::move(item);
            }
        }
        return out;
    }

    /**
     * 二维码识别 (对标 find_data_code_2d)。
     * @param roi 搜索区域, nullptr=全图; 多连通域逐区域识别。
     * @return 每个二维码的 4 角点与 UTF-8 内容。
     */
    std::vector<QrResult> qr(const Region* roi = nullptr) const {
        VISIONDISCOVER_AI_REG region = (roi != nullptr) ? roi->get() : nullptr;
        int n = 0;
        detail::check(VisionDiscover_AI_img_qr(h_, region, 0, nullptr, nullptr, &n));
        std::vector<QrResult> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> boxes(static_cast<std::size_t>(n) * 8);
            std::vector<char> texts(static_cast<std::size_t>(n) * VISIONDISCOVER_AI_QR_TEXT_MAX, 0);
            detail::check(VisionDiscover_AI_img_qr(h_, region, n, boxes.data(), texts.data(), &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                QrResult item;
                for (int k = 0; k < 8; ++k) {
                    item.box[static_cast<std::size_t>(k)] = boxes[static_cast<std::size_t>(i) * 8 + k];
                }
                item.text = std::string(texts.data() + static_cast<std::size_t>(i) * VISIONDISCOVER_AI_QR_TEXT_MAX);
                out[static_cast<std::size_t>(i)] = std::move(item);
            }
        }
        return out;
    }

private:
    VISIONDISCOVER_AI_IMG h_ = nullptr;
};

/* ============================ 卡尺 Caliper ============================ */

/** 卡尺测量句柄 (对标 Halcon measure_rectangle2)。 */
class Caliper {
public:
    Caliper() = default;
    explicit Caliper(VISIONDISCOVER_AI_CAL handle) : h_(handle) {}

    ~Caliper() { reset(); }
    Caliper(Caliper&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    Caliper& operator=(Caliper&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    Caliper(const Caliper&) = delete;
    Caliper& operator=(const Caliper&) = delete;

    VISIONDISCOVER_AI_CAL get() const { return h_; }
    VISIONDISCOVER_AI_CAL release() { VISIONDISCOVER_AI_CAL h = h_; h_ = nullptr; return h; }
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_cal_free(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /**
     * 生成卡尺句柄 (对标 gen_measure_rectangle2)。
     * @param row,col 中心; @param phi 主轴角(弧度); @param length1 主轴半长; @param length2 垂直半宽;
     * @param width,height 目标图像尺寸 (执行时必须与输入图像一致);
     * @param interpolation ∈ {nearest_neighbor, bilinear}。
     */
    static Caliper rectangle(double row, double col, double phi,
                             double length1, double length2,
                             int width, int height,
                             const std::string& interpolation = "bilinear") {
        VISIONDISCOVER_AI_CAL c = nullptr;
        detail::check(VisionDiscover_AI_crt_cal_rrect(row, col, phi, length1, length2,
                                         width, height, interpolation.c_str(), &c));
        return Caliper(c);
    }

    /**
     * 单边缘检测 (对标 measure_pos)。
     * @param image 输入图像 (尺寸需与卡尺 width/height 一致);
     * @param sigma 高斯平滑;
     * @param threshold 梯度幅值门限;
     * @param transition ∈ {all,positive,negative} (positive=沿扫描方向灰度上升);
     * @param select ∈ {all,first,last}。
     */
    std::vector<EdgePoint> extractEdges(const Image& image, double sigma, double threshold,
                                        const std::string& transition = "all",
                                        const std::string& select = "all") const {
        int n = 0;
        detail::check(VisionDiscover_AI_cal_ext_edge(image.get(), h_, sigma, threshold,
                                        transition.c_str(), select.c_str(),
                                        nullptr, nullptr, nullptr, nullptr, 0, &n));
        std::vector<EdgePoint> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rows(n), cols(n), amps(n), dists(n);
            detail::check(VisionDiscover_AI_cal_ext_edge(image.get(), h_, sigma, threshold,
                                            transition.c_str(), select.c_str(),
                                            rows.data(), cols.data(), amps.data(), dists.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] =
                    EdgePoint{rows[i], cols[i], amps[i], dists[i]};
            }
        }
        return out;
    }

    /**
     * 成对边缘检测 (对标 measure_pairs)。
     * @param pairWidth 对内宽; @param pairSize 与下一对的外宽 (最后一对为 0)。
     */
    std::vector<EdgePair> extractEdgePairs(const Image& image, double sigma, double threshold,
                                           const std::string& transition = "all",
                                           const std::string& select = "all") const {
        int n = 0;
        detail::check(VisionDiscover_AI_cal_ext_edge_pair(image.get(), h_, sigma, threshold,
                                             transition.c_str(), select.c_str(),
                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, 0, &n));
        std::vector<EdgePair> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rb(n), cb(n), af(n), re(n), ce(n), as(n), pw(n), ps(n);
            detail::check(VisionDiscover_AI_cal_ext_edge_pair(image.get(), h_, sigma, threshold,
                                                 transition.c_str(), select.c_str(),
                                                 rb.data(), cb.data(), af.data(),
                                                 re.data(), ce.data(), as.data(),
                                                 pw.data(), ps.data(), n, &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] =
                    EdgePair{rb[i], cb[i], af[i], re[i], ce[i], as[i], pw[i], ps[i]};
            }
        }
        return out;
    }

private:
    VISIONDISCOVER_AI_CAL h_ = nullptr;
};

/* ============================ 形状模板 ShapeModel ============================ */

/** 形状模板句柄 (对标 Halcon create_shape_model / find_shape_model)。 */
class ShapeModel {
public:
    ShapeModel() = default;
    explicit ShapeModel(VISIONDISCOVER_AI_SHAPEMODEL handle) : h_(handle) {}

    ~ShapeModel() { reset(); }
    ShapeModel(ShapeModel&& other) noexcept : h_(other.h_) { other.h_ = nullptr; }
    ShapeModel& operator=(ShapeModel&& other) noexcept {
        if (this != &other) { reset(); h_ = other.h_; other.h_ = nullptr; }
        return *this;
    }
    ShapeModel(const ShapeModel&) = delete;
    ShapeModel& operator=(const ShapeModel&) = delete;

    VISIONDISCOVER_AI_SHAPEMODEL get() const { return h_; }
    VISIONDISCOVER_AI_SHAPEMODEL release() { VISIONDISCOVER_AI_SHAPEMODEL h = h_; h_ = nullptr; return h; }
    void reset() { if (h_ != nullptr) { VisionDiscover_AI_free_shape_model(h_); h_ = nullptr; } }
    bool empty() const { return h_ == nullptr; }
    explicit operator bool() const { return h_ != nullptr; }

    /**
     * 创建形状模板 (对标 create_shape_model)。
     * @param tmpl 模板图像 (byte 8UC1/8UC3);
     * @param roi 模板区域, nullptr=整图; 多连通域取包围盒并集;
     * @param numLevels 金字塔层数, 0=自动;
     * @param angleStart,angleExtent 建模角范围 (弧度);
     * @param angleStep 粗层角度步长 (弧度), 0=自动 (6°);
     * @param optimization ∈ {none, auto, point_reduction_low, point_reduction_medium, point_reduction_high};
     * @param metric 仅支持 use_polarity;
     * @param minContrast 边缘梯度门限, <=0 用默认 40。
     */
    static ShapeModel create(const Image& tmpl, const Region* roi,
                             int numLevels,
                             double angleStart, double angleExtent, double angleStep,
                             const std::string& optimization = "auto",
                             const std::string& metric = "use_polarity",
                             int minContrast = 40) {
        VISIONDISCOVER_AI_SHAPEMODEL m = nullptr;
        detail::check(VisionDiscover_AI_crt_shape_model(tmpl.get(),
                                           (roi != nullptr) ? roi->get() : nullptr,
                                           numLevels, angleStart, angleExtent, angleStep,
                                           optimization.c_str(), metric.c_str(), minContrast, &m));
        return ShapeModel(m);
    }

    /**
     * 模板匹配 (对标 find_shape_model)。
     * @param image 搜索图像;
     * @param roi 搜索区域, nullptr=全图;
     * @param angleStart,angleExtent 搜索角范围 (弧度), 传 NaN 使用建模参数;
     * @param minScore 最低分数 [0,1];
     * @param numMatches 最多返回个数 (>=1);
     * @param maxOverlap 允许重叠比例 [0,1);
     * @param subPixel ∈ {none, interpolation, least_squares};
     * @param numLevels 使用金字塔层数, 0=全部;
     * @param greediness 贪婪度 [0,1];
     * @return 按分数降序的匹配结果 (row,col 为模板中心绝对坐标, angle 为弧度)。
     */
    std::vector<ShapeMatch> find(const Image& image, const Region* roi,
                                 double angleStart, double angleExtent,
                                 double minScore = 0.5, int numMatches = 1,
                                 double maxOverlap = 0.3,
                                 const std::string& subPixel = "interpolation",
                                 int numLevels = 0, double greediness = 0.9) const {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double a0 = std::isnan(angleStart) ? nan : angleStart;
        const double ae = std::isnan(angleExtent) ? nan : angleExtent;
        VISIONDISCOVER_AI_REG region = (roi != nullptr) ? roi->get() : nullptr;

        int n = 0;
        detail::check(VisionDiscover_AI_find_shape_model(image.get(), region, h_, a0, ae,
                                            minScore, numMatches, maxOverlap,
                                            subPixel.c_str(), numLevels, greediness,
                                            0, nullptr, nullptr, nullptr, nullptr, &n));
        std::vector<ShapeMatch> out(static_cast<std::size_t>(n > 0 ? n : 0));
        if (n > 0) {
            std::vector<double> rows(n), cols(n), angles(n), scores(n);
            detail::check(VisionDiscover_AI_find_shape_model(image.get(), region, h_, a0, ae,
                                                minScore, numMatches, maxOverlap,
                                                subPixel.c_str(), numLevels, greediness,
                                                n, rows.data(), cols.data(), angles.data(),
                                                scores.data(), &n));
            out.resize(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                out[static_cast<std::size_t>(i)] =
                    ShapeMatch{rows[i], cols[i], angles[i], scores[i]};
            }
        }
        return out;
    }

private:
    VISIONDISCOVER_AI_SHAPEMODEL h_ = nullptr;
};

/* ============================ 全局服务 / OCR / 二维码 ============================ */

/** 库版本字符串, 如 "1.0.0"。 */
inline std::string version() {
    const char* v = VisionDiscover_AI_get_ver();
    return (v != nullptr) ? std::string(v) : std::string();
}

/** 当前线程最近一次错误描述 (UTF-8); 无错误返回空串。 */
inline std::string lastError() {
    const char* e = VisionDiscover_AI_get_err();
    return (e != nullptr) ? std::string(e) : std::string();
}

/** 清除当前线程错误状态。 */
inline void clearError() { VisionDiscover_AI_clr_err(); }

/**
 * 加载 Paddle-OCR 模型 (对标 read_ocr_classifier)。
 * @param detModelDir DBNet 检测模型目录;
 * @param recModelDir 识别模型目录 (含 dict.txt);
 * @param useGpu false=CPU; true=GPU (需 GPU 版 Paddle Inference)。
 */
inline void loadOcrModel(const std::string& detModelDir,
                         const std::string& recModelDir,
                         bool useGpu = false) {
    detail::check(VisionDiscover_AI_ocr_load_model(detModelDir.c_str(), recModelDir.c_str(),
                                      useGpu ? 1 : 0));
}

/** 释放全局 OCR 模型 (幂等)。 */
inline void releaseOcrModel() { detail::check(VisionDiscover_AI_ocr_release()); }

/** 释放二维码识别全局资源 (幂等)。 */
inline void releaseQr() { detail::check(VisionDiscover_AI_qr_release()); }

/* ============================ 几何计算 ============================ */

/** 直线 A→B 与 Column 轴夹角, 范围 (-π, π] (对标 angle_lx)。 */
inline double angleToColumnAxis(double row1, double col1, double row2, double col2) {
    double v = 0.0;
    detail::check(VisionDiscover_AI_geo_angle_lx(row1, col1, row2, col2, &v));
    return v;
}

/** 直线 AB 转向直线 CD 的夹角, 范围 (-π, π] (对标 angle_ll)。 */
inline double angleBetweenLines(double rowA, double colA, double rowB, double colB,
                                double rowC, double colC, double rowD, double colD) {
    double v = 0.0;
    detail::check(VisionDiscover_AI_geo_angle_ll(rowA, colA, rowB, colB,
                                    rowC, colC, rowD, colD, &v));
    return v;
}

/** 两点距离 (对标 distance_pp)。 */
inline double distancePointPoint(double row1, double col1, double row2, double col2) {
    double v = 0.0;
    detail::check(VisionDiscover_AI_geo_dist_pp(row1, col1, row2, col2, &v));
    return v;
}

/** 点 P 到直线 AB 的距离 (不带符号, 对标 distance_pl)。 */
inline double distancePointLine(double row, double col,
                                double row1, double col1, double row2, double col2) {
    double v = 0.0;
    detail::check(VisionDiscover_AI_geo_dist_pl(row, col, row1, col1, row2, col2, &v));
    return v;
}

} /* namespace VisionDiscover_AI */

#endif /* VISIONDISCOVER_AI_HPP */
