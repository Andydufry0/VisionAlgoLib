/*
 * ============================================================================
 *  VisionDiscover_AI 自研机器视觉 SDK — 对外稳定 C 接口 (VisionDiscover_AI.h)
 * ============================================================================
 *  版权所有 (c) 2026 VisionDiscover_AI。保留所有权利。
 *
 *  完全独立实现, 不包含任何第三方商业视觉库源码/二进制。
 *
 *  设计约定:
 *   1. 纯 C 风格导出, 无 C++ 名字修饰, 便于多模态大模型识别与自动调度。
 *   2. 图像/区域/轮廓/矩阵/卡尺等资源均为不透明指针, 只能在库内部分配与释放,
 *      调用方必须通过对应的 VisionDiscover_AI_*_free 释放。
 *   3. 所有算子返回 int 状态码 (VISIONDISCOVER_AIStatus), 异常不崩溃;
 *      错误详情用 VisionDiscover_AI_get_err 获取 (线程局部)。
 *   4. 坐标体系: Row 向下为正, Column 向右为正, 原点左上, 坐标点为像素中心。
 *   5. 角度: 弧度制, 相对 Column 轴; 正角度作用于 (Row, Column) 向量时
 *      Row' = cos(phi)*Row + sin(phi)*Column, Col' = -sin(phi)*Row + cos(phi)*Column,
 *      标准显示 (Row 向下) 中正角度呈顺时针;
 *      矩形/卡尺主轴单位向量 = (sin(phi), cos(phi)), 垂直向量 = (cos(phi), -sin(phi))。
 *   6. 多结果 (元组) 输出: 先以 capacity=0 且缓冲区为 NULL 查询数量 (out_count),
 *      再按数量分配缓冲区重新调用; capacity 不足返回 VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL。
 *
 *  【API 缩写说明 —— 全部为工业视觉行业通用缩写】
 *   crt     create      创建
 *   ext     extract     提取
 *   ft      fit         拟合
 *   thr     threshold   阈值分割
 *   img     image       图像
 *   reg     region      区域
 *   cnt     contour     像素级轮廓
 *   cal     caliper     卡尺测量
 *   aff     affine      仿射
 *   rect    rectangle   矩形
 *   cir     circle      圆形
 *   rrect   rotated-rect 旋转矩形
 */
#ifndef VISIONDISCOVER_AI_H
#define VISIONDISCOVER_AI_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(VISIONDISCOVER_AI_BUILD_DLL)
#    define VISIONDISCOVER_AI_API __declspec(dllexport)
#  elif defined(VISIONDISCOVER_AI_USE_DLL)
#    define VISIONDISCOVER_AI_API __declspec(dllimport)
#  else
#    define VISIONDISCOVER_AI_API
#  endif
#else
#  define VISIONDISCOVER_AI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================ 状态码 ============================ */
typedef enum VISIONDISCOVER_AIStatus {
    VISIONDISCOVER_AI_OK = 0,                     /* 成功 */
    VISIONDISCOVER_AI_ERR_NULL_POINTER = 1,       /* 必需指针参数为 NULL */
    VISIONDISCOVER_AI_ERR_INVALID_HANDLE = 2,     /* 句柄无效或已释放 */
    VISIONDISCOVER_AI_ERR_INVALID_PARAM = 3,      /* 参数取值非法 (含字符串枚举非法) */
    VISIONDISCOVER_AI_ERR_IMAGE_EMPTY = 4,        /* 空图像 */
    VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED = 5,   /* 图像像素类型不支持 */
    VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED = 6, /* 通道数不支持 (多数算子仅单通道) */
    VISIONDISCOVER_AI_ERR_ROI_OUT_OF_BOUNDS = 7,  /* ROI 越界 */
    VISIONDISCOVER_AI_ERR_ROI_EMPTY = 8,          /* ROI 为空 */
    VISIONDISCOVER_AI_ERR_NOT_IMPLEMENTED = 9,    /* 当前版本未实现 */
    VISIONDISCOVER_AI_ERR_IO = 10,                /* 文件读写失败 */
    VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL = 11, /* 输出缓冲区容量不足 */
    VISIONDISCOVER_AI_ERR_INTERNAL = 12           /* 内部错误 */
} VISIONDISCOVER_AIStatus;

/* ============================ 不透明句柄 ============================ */
typedef struct VISIONDISCOVER_AI_Image_*    VISIONDISCOVER_AI_IMG;     /* 图像 (灰度: byte/uint2/int2/real; 彩色 3 通道 byte 用于读写/rgb 转灰度/OCR 算子) */
typedef struct VISIONDISCOVER_AI_Region_*   VISIONDISCOVER_AI_REG;     /* 区域对象元组 (每个元素为带偏移的 0/255 像素掩码) */
typedef struct VISIONDISCOVER_AI_ShapeModel_* VISIONDISCOVER_AI_SHAPEMODEL; /* 形状模板句柄 (对标 Halcon shape model) */
typedef struct VISIONDISCOVER_AI_Cnt_*      VISIONDISCOVER_AI_CNT;     /* 轮廓元组 */
typedef struct VISIONDISCOVER_AI_HomMat2D_* VISIONDISCOVER_AI_HMAT2D;  /* 2D 齐次变换矩阵 (作用于 (Row, Column, 1)) */
typedef struct VISIONDISCOVER_AI_Caliper_*  VISIONDISCOVER_AI_CAL;     /* 卡尺句柄 */

/* ============================ 公共 ============================ */
/* 返回库版本号字符串 (如 "1.0.0") */
VISIONDISCOVER_AI_API const char* VisionDiscover_AI_get_ver(void);
/* 返回当前线程最近一次错误描述 (UTF-8); 无错误时返回 "" */
VISIONDISCOVER_AI_API const char* VisionDiscover_AI_get_err(void);
VISIONDISCOVER_AI_API void VisionDiscover_AI_clr_err(void);

/* 资源释放 (释放后指针置空由调用方负责) */
VISIONDISCOVER_AI_API void VisionDiscover_AI_img_free(VISIONDISCOVER_AI_IMG h);
VISIONDISCOVER_AI_API void VisionDiscover_AI_reg_free(VISIONDISCOVER_AI_REG h);
VISIONDISCOVER_AI_API void VisionDiscover_AI_cnt_free(VISIONDISCOVER_AI_CNT h);
VISIONDISCOVER_AI_API void VisionDiscover_AI_hmat2d_free(VISIONDISCOVER_AI_HMAT2D h);
VISIONDISCOVER_AI_API void VisionDiscover_AI_cal_free(VISIONDISCOVER_AI_CAL h);

/* ============================ 图像对象 ============================ */
/* 读图像 (png/bmp/jpg/tiff 等; 彩色图保持 3 通道) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_rd_img(const char* path, VISIONDISCOVER_AI_IMG* out);
/* 写图像 (按扩展名编码) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_wr_img(VISIONDISCOVER_AI_IMG img, const char* path);
VISIONDISCOVER_AI_API int VisionDiscover_AI_copy_img(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
/* 生成全 0 常量图像; type ∈ {'byte','uint2','int2','real'} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_img_const(const char* type, int width, int height, VISIONDISCOVER_AI_IMG* out);
/* 生成常灰度值图像 (同尺寸同类型的另一张图); gray_value 超出类型范围时饱和 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_img_like(const char* type, int width, int height, double gray_value, VISIONDISCOVER_AI_IMG* out);
/* 获取图像尺寸 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_get_img_size(VISIONDISCOVER_AI_IMG img, int* width, int* height);
/* 获取像素类型字符串 'byte'|'uint2'|'int2'|'real' (彩色图返回 'byte') */
VISIONDISCOVER_AI_API int VisionDiscover_AI_get_img_type(VISIONDISCOVER_AI_IMG img, char* type_buf, int buf_len);
/* 像素类型转换 (整型间及转整型: 四舍五入并饱和; real 保留浮点) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_conv_type(VISIONDISCOVER_AI_IMG img, const char* type, VISIONDISCOVER_AI_IMG* out);
/* 彩色转灰度: gray = 0.299*R + 0.587*G + 0.114*B (仅 3 通道 byte 输入) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_rgb2gray(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
/* 读取单点灰度值 (row/col 必须在图像内) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_get_gray(VISIONDISCOVER_AI_IMG img, int row, int col, double* value);

/* ============================ 基础图像运算 ============================ */
/* 公式 (结果饱和到类型范围, real 不饱和):
 *   VisionDiscover_AI_img_add : g' = (g1 + g2) * mult + add
 *   VisionDiscover_AI_img_sub : g' = (g1 - g2) * mult + sub
 *   VisionDiscover_AI_img_mul : g' = g1 * g2 * mult + add
 * 两图像尺寸/类型必须一致 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_add(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double add, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_sub(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double sub, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mul(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double add, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_absdiff(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out);
/* 灰度取反: byte: 255-g; uint2: 65535-g; int2: 32767-g; real: 1.0-g */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_inv(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_min(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_max(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out);
/* g' = g * mult + add */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_scale(VISIONDISCOVER_AI_IMG img, double mult, double add, VISIONDISCOVER_AI_IMG* out);

/* ============================ 几何变换 ============================ */
/* ROI 裁剪 [row1,col1]..[row2,col2] 闭区间; 越界报错 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_crop_rect(VISIONDISCOVER_AI_IMG img, int row1, int col1, int row2, int col2, VISIONDISCOVER_AI_IMG* out);
/* 镜像: direction ∈ {'row'(上下翻转),'column'(左右翻转),'both','diagonal'(转置)} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mirror(VISIONDISCOVER_AI_IMG img, const char* direction, VISIONDISCOVER_AI_IMG* out);
/* 绕点 (row,col) 旋转 phi 弧度 (正角度屏幕顺时针), 输出与输入同尺寸, 边界外填 0 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_rot(VISIONDISCOVER_AI_IMG img, double phi, double row_origin, double col_origin, VISIONDISCOVER_AI_IMG* out);
/* 缩放到指定尺寸; interpolation ∈ {'nearest_neighbor','bilinear','bicubic'} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_zoom_sz(VISIONDISCOVER_AI_IMG img, int width, int height, const char* interpolation, VISIONDISCOVER_AI_IMG* out);
/* 按比例缩放 (scale_row 乘行向尺寸, scale_col 乘列向尺寸) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_zoom_fac(VISIONDISCOVER_AI_IMG img, double scale_row, double scale_col, const char* interpolation, VISIONDISCOVER_AI_IMG* out);

/* ============================ 图像预处理 ============================ */
/* 高斯滤波 (二项式核); size ∈ {3,5,7,9,11}, 边界 mirrored */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_gauss(VISIONDISCOVER_AI_IMG img, int size, VISIONDISCOVER_AI_IMG* out);
/* 均值滤波 mask_width×mask_height (奇数), 边界 mirrored */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mean(VISIONDISCOVER_AI_IMG img, int mask_width, int mask_height, VISIONDISCOVER_AI_IMG* out);
/* 中值滤波; mask_type ∈ {'square','circle'}, height/width 为奇数; 仅 byte/uint2/real */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_median(VISIONDISCOVER_AI_IMG img, const char* mask_type, int height, int width, VISIONDISCOVER_AI_IMG* out);
/* 图像增强: g' = g + factor * (g - mean(mask_w×mask_h)), 饱和 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_emphasize(VISIONDISCOVER_AI_IMG img, int mask_width, int mask_height, double factor, VISIONDISCOVER_AI_IMG* out);
/* 直方图均衡化 (仅 byte) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_eqhist(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
/* 阈值分割: 输出区域 = { min_gray <= g <= max_gray } 全部像素 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_thr_range(VISIONDISCOVER_AI_IMG img, double min_gray, double max_gray, VISIONDISCOVER_AI_REG* out);
/* 动态阈值: light_dark ∈ {'light','dark','equal','not_equal'}
 *   light: orig > thresh + offset;  dark: orig < thresh - offset;
 *   equal: |orig-thresh| <= offset; not_equal: |orig-thresh| > offset */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_thr_local(VISIONDISCOVER_AI_IMG orig, VISIONDISCOVER_AI_IMG thresh_img, double offset, const char* light_dark, VISIONDISCOVER_AI_REG* out);

/* ============================ 区域生成 ============================ */
/* 平行于坐标轴矩形 [row1,col1]..[row2,col2] */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_rect(int row1, int col1, int row2, int col2, VISIONDISCOVER_AI_REG* out);
/* 任意方向矩形: 中心(row,col), 主轴角 phi, length1=主轴半长, length2=垂直半宽 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_rrect(double row, double col, double phi, double length1, double length2, VISIONDISCOVER_AI_REG* out);
/* 圆 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_cir(double row, double col, double radius, VISIONDISCOVER_AI_REG* out);
/* 离散点集合生成区域 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_pts(const int* rows, const int* cols, int count, VISIONDISCOVER_AI_REG* out);

/* ============================ 区域运算 ============================ */
/* 连通域拆分 (8 邻域), 输出区域元组每个元素为一个连通域 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_ext_conn(VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_REG* out);
/* 区域元组内对象个数 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_obj_cnt(VISIONDISCOVER_AI_REG reg, int* count);
/* 提取第 index 个对象 (0 基) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_obj_sel(VISIONDISCOVER_AI_REG reg, int index, VISIONDISCOVER_AI_REG* out);
/* 元组内全部对象合并为单对象 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_union1(VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_REG* out);
/* 逐对象并集 (两元组长度不等时以各自末对象补齐) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_union2(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out);
/* 逐对象交集 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_inter(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out);
/* 逐对象差集 r1 \ r2 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_diff(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out);
/* 形状变换: shape ∈ {'rectangle1','rectangle2','convex','inner_circle','outer_circle'} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_shape_trans(VISIONDISCOVER_AI_REG reg, const char* shape, VISIONDISCOVER_AI_REG* out);
/* 孔洞填充 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_fill_up(VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_REG* out);

/* ============================ 区域形态学 ============================ */
/* 矩形结构元腐蚀/膨胀 (mask_width×mask_height); 圆盘结构元腐蚀/膨胀 (radius 半径)。
 * 边界语义: 结构元覆盖范围外视为空集 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_erode_rect(VISIONDISCOVER_AI_REG reg, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_dilate_rect(VISIONDISCOVER_AI_REG reg, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_erode_cir(VISIONDISCOVER_AI_REG reg, double radius, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_dilate_cir(VISIONDISCOVER_AI_REG reg, double radius, VISIONDISCOVER_AI_REG* out);
/* 开运算 = 先腐蚀后膨胀 (去除小于结构元的突出); 闭运算 = 先膨胀后腐蚀 (填补细缝) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_open_rect(VISIONDISCOVER_AI_REG reg, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_close_rect(VISIONDISCOVER_AI_REG reg, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_open_cir(VISIONDISCOVER_AI_REG reg, double radius, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_close_cir(VISIONDISCOVER_AI_REG reg, double radius, VISIONDISCOVER_AI_REG* out);
/* 特征筛选 (单特征, 'and' 语义, min<=feature<=max)
 * feature ∈ {'area','width','height','row','column','row1','column1','row2','column2','ra','rb','circularity'} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_shape_filter(VISIONDISCOVER_AI_REG reg, const char* feature, double min_v, double max_v, VISIONDISCOVER_AI_REG* out);
/* 区域绘制到图像副本: gray_value 为绘制灰度, type ∈ {'fill','margin'} */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_paint(VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_IMG img, double gray_value, const char* type, VISIONDISCOVER_AI_IMG* out);

/* ============================ 区域特征 (逐对象输出) ============================ */
/* 面积与质心 (质心为像素坐标均值, 亚像素) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_cal_ac(VISIONDISCOVER_AI_REG reg, double* areas, double* rows, double* cols, int capacity, int* out_count);
/* 最小外接正矩形 (平行坐标轴) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_rect1(VISIONDISCOVER_AI_REG reg, double* row1, double* col1, double* row2, double* col2, int capacity, int* out_count);
/* 最小外接旋转矩形 (面积最小); length1 >= length2, phi 为主轴角 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_rect2(VISIONDISCOVER_AI_REG reg, double* row, double* col, double* phi, double* length1, double* length2, int capacity, int* out_count);

/* ============================ 卡尺测量 ============================ */
/* 生成卡尺句柄: 中心(row,col), 主轴角 phi, length1=主轴半长, length2=垂直半宽,
 * width/height 为目标图像尺寸 (执行卡尺时校验一致),
 * interpolation ∈ {'nearest_neighbor','bilinear'} ('bicubic' 暂未实现) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_cal_rrect(double row, double col, double phi, double length1, double length2,
                                int width, int height, const char* interpolation, VISIONDISCOVER_AI_CAL* out);
/* 边缘位置检测: 沿主轴方向取 profile (垂直主轴方向灰度平均), 高斯平滑 sigma 后
 * 检测一阶导数极值; transition ∈ {'all','positive','negative'} (positive=沿扫描方向灰度上升),
 * select ∈ {'all','first','last'}; 输出: 边缘亚像素坐标/幅值(带符号一阶导数)/相邻边缘距离
 * (distance 共 out_count-1 个) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cal_ext_edge(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_CAL cal, double sigma, double threshold,
                               const char* transition, const char* select,
                               double* row_edges, double* col_edges, double* amplitude, double* distance,
                               int capacity, int* out_count);
/* 成对边缘检测: 输出每组边缘对的起止坐标、幅值、内宽 pair_width、外宽 pair_size
 * (pair_size[i] = 第 i 对结束边缘到第 i+1 对起始边缘的间距, 最后一对填 0) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cal_ext_edge_pair(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_CAL cal, double sigma, double threshold,
                                    const char* transition, const char* select,
                                    double* row_begin, double* col_begin, double* amp_first,
                                    double* row_end, double* col_end, double* amp_second,
                                    double* pair_width, double* pair_size,
                                    int capacity, int* out_count);
/* 边缘轮廓提取: filter ∈ {'canny'}; sigma 高斯平滑, threshold 滞后低阈值 (高阈值=2.5*threshold)。
 * 全部深度统一使用 OpenCV GaussianBlur+Canny+findContours 输出像素级轮廓 (非 byte 先线性映射到 byte)。 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_ext_cnt(VISIONDISCOVER_AI_IMG img, const char* filter, double sigma, double threshold, VISIONDISCOVER_AI_CNT* out);

/* ============================ 轮廓拟合 ============================ */
/* 直线拟合: algorithm ∈ {'tukey','regression'}; 输出线段端点 (首末点在拟合直线上的投影)
 * 与直线法线式 nx*row + ny*column = dist (nx²+ny²=1, dist>=0) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_ft_line(VISIONDISCOVER_AI_CNT cnt, const char* algorithm, double clipping_factor,
                              double* row_begin, double* col_begin, double* row_end, double* col_end,
                              double* nx, double* ny, double* dist, int capacity, int* out_count);
/* 圆拟合: algorithm ∈ {'algebraic','geometric'}; start_phi/end_phi 为首末点极角
 * (相对 Column 轴, [0,2π)); point_order: 0='positive',1='negative' */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_ft_cir(VISIONDISCOVER_AI_CNT cnt, const char* algorithm, int max_num_iterations,
                             double* rows, double* cols, double* radius,
                             double* start_phi, double* end_phi, int* point_order,
                             int capacity, int* out_count);
/* 轮廓访问: 元组内轮廓条数 / 第 index 条轮廓的点序列 (亚像素 Row/Column) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_num(VISIONDISCOVER_AI_CNT cnt, int* count);
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_pts(VISIONDISCOVER_AI_CNT cnt, int index, double* rows, double* cols, int capacity, int* out_count);

/* ============================ 2D 变换 / 几何校正 ============================ */
/* 矩阵构造 (复合语义: 输出 = 新变换 ∘ 输入, 即点先经 h 再经新变换):
 *   tx 沿 Column 平移, ty 沿 Row 平移;
 *   rotate: 绕点 (row_point,col_point) 旋转 phi;
 *   scale: sx 沿 Column 缩放, sy 沿 Row 缩放, 绕给定点 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_id(VISIONDISCOVER_AI_HMAT2D* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_trans(VISIONDISCOVER_AI_HMAT2D h, double tx, double ty, VISIONDISCOVER_AI_HMAT2D* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_rot(VISIONDISCOVER_AI_HMAT2D h, double phi, double row_point, double col_point, VISIONDISCOVER_AI_HMAT2D* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_scale(VISIONDISCOVER_AI_HMAT2D h, double sx, double sy, double row_point, double col_point, VISIONDISCOVER_AI_HMAT2D* out);
/* out = left · right (点先经 right 变换, 再经 left) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_hmat2d_comp(VISIONDISCOVER_AI_HMAT2D left, VISIONDISCOVER_AI_HMAT2D right, VISIONDISCOVER_AI_HMAT2D* out);
/* 由参考位姿 (row1,col1,angle1) 与目标位姿 (row2,col2,angle2) 构造刚体变换 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_vec_angle2rig(double row1, double col1, double angle1,
                                double row2, double col2, double angle2, VISIONDISCOVER_AI_HMAT2D* out);
/* 点对最小二乘刚体变换 (Kabsch); 注意: px/qx 为 Column, py/qy 为 Row */
VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2rig(const double* px, const double* py, const double* qx, const double* qy,
                          int count, VISIONDISCOVER_AI_HMAT2D* out);
/* 点对最小二乘相似变换 (含等比缩放) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2sim(const double* px, const double* py, const double* qx, const double* qy,
                          int count, VISIONDISCOVER_AI_HMAT2D* out);
/* 点对求投影变换矩阵 (单应, >=4 点); 支持一般齐次权重 pw/qw (全为 1 时走 OpenCV findHomography, 否则 OpenCV SVD 求 DLT) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_vec2proj(const double* px, const double* py, const double* pw,
                           const double* qx, const double* qy, const double* qw,
                           int count, VISIONDISCOVER_AI_HMAT2D* out);
/* 点变换 (affine 不做齐次除; projective 做) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_pt_warp_aff(VISIONDISCOVER_AI_HMAT2D h, double row, double col, double* row_t, double* col_t);
VISIONDISCOVER_AI_API int VisionDiscover_AI_pt_warp_proj(VISIONDISCOVER_AI_HMAT2D h, double row, double col, double* row_t, double* col_t);
/* 图像仿射/投影变换 (输出与输入同尺寸, 边界填 0, 双线性插值) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out);
/* 区域仿射/投影变换 (最近邻, 输出掩码覆盖变换后包围盒) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_REG* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_REG reg, VISIONDISCOVER_AI_REG* out);
/* 轮廓仿射/投影变换 (逐点) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_CNT cnt, VISIONDISCOVER_AI_CNT* out);
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_CNT cnt, VISIONDISCOVER_AI_CNT* out);

/* ============================ 几何计算 (平面视觉引导) ============================ */
/* 直线 A(row1,col1)->B(row2,col2) 与 Column 轴夹角, 范围 (-π, π] */
VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_angle_lx(double row1, double col1, double row2, double col2, double* angle);
/* 直线 AB 到直线 CD 的夹角 (从 AB 转向 CD), 范围 (-π, π] */
VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_angle_ll(double row_a, double col_a, double row_b, double col_b,
                               double row_c, double col_c, double row_d, double col_d, double* angle);
/* 点到点距离 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_dist_pp(double row1, double col1, double row2, double col2, double* distance);
/* 点 P(row,col) 到直线 AB 的距离 (不带符号) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_geo_dist_pl(double row, double col, double row1, double col1, double row2, double col2, double* distance);

/* ============================ OCR 扩展 (对标 Halcon text_ocr) ============================ */
/* 对标关系 (语义对齐 Halcon 深度学习文本识别算子):
 *   VisionDiscover_AI_ocr_load_model ~ Halcon read_ocr_classifier  (加载 OCR 分类器/模型, CPU/GPU 可选)
 *   VisionDiscover_AI_img_ocr        ~ Halcon text_ocr             (区域约束下的文本识别, 输出文本框/置信度/文本)
 *   VisionDiscover_AI_ocr_release    ~ Halcon clear_ocr_classifier (释放模型资源, 幂等)
 *
 * OCR 属 AI 推理算子: 模型加载失败/推理失败使用独立负值错误码, 与基础错误码 (0..12) 互不冲突;
 * 不参与 check_compat_full golden 哈希校验, 仅由独立 test_ocr.cpp 验证。
 * 本节函数仅在库构建时链接了 Paddle Inference C++ 推理库 (CMake VISIONDISCOVER_AI_PADDLE_ROOT) 后可用;
 * 未链接时 VisionDiscover_AI_ocr_load_model 返回 VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD, VisionDiscover_AI_img_ocr 返回 VISIONDISCOVER_AI_ERR_OCR_NOT_LOADED。
 *
 * 参数类型/格式对齐 (HALCON C++/C 接口 -> 本库 C ABI):
 *   HObject Image          -> VISIONDISCOVER_AI_IMG: byte 8UC1 / 8UC3, 与 HALCON Deep OCR 一致 (byte, 1 或 3 通道)
 *   HObject Region(s)      -> VISIONDISCOVER_AI_REG: 多连通域; 每个连通域作为一条文本的搜索区域 (HALCON 经典 OCR
 *                             用 Character 区域逐字符, 本接口按文本行语义处理, 与 Deep OCR 的单词语义一致)
 *   HTuple Confidence      -> double[]: 0~1, 与 HALCON 一致 (模型原始置信度, 未做概率标定)
 *   HTuple Class/Word      -> char[]: 每条 VISIONDISCOVER_AI_OCR_TEXT_MAX 字节定长步长, UTF-8 且 NUL 结尾
 *   HTuple ResultRow/Col   -> 4 角点: 按调用方约定输出 (col,row) 顺时针;
 *                             转 HALCON gen_rectangle2(row,col,phi,len1,len2):
 *                             row=mean(row_i), col=mean(col_i),
 *                             phi=atan2(row1-row0, col1-col0),
 *                             length1=|P1-P0|/2, length2=|P2-P1|/2
 *   注: HALCON 通用几何坐标顺序为 (row, col); 本接口按需求约定为 (col, row), 使用时请注意换算。 */
#define VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD    (-120)  /* 模型目录不存在/模型文件缺失/配置非法 */
#define VISIONDISCOVER_AI_ERR_OCR_INFER         (-121)  /* 推理执行失败 (输入构造/Run/输出解析) */
#define VISIONDISCOVER_AI_ERR_OCR_NOT_LOADED    (-122)  /* 未调用 VisionDiscover_AI_ocr_load_model 或已释放 */

/* 单条识别文本缓冲步长 (字节): out_text 为 capacity * VISIONDISCOVER_AI_OCR_TEXT_MAX 的连续缓冲,
 * 第 i 条文本写入 out_text + i*VISIONDISCOVER_AI_OCR_TEXT_MAX, UTF-8 且 NUL 结尾, 超长截断 */
#define VISIONDISCOVER_AI_OCR_TEXT_MAX 256

#ifndef VISIONDISCOVER_AI_EXTERN_C
#define VISIONDISCOVER_AI_EXTERN_C VISIONDISCOVER_AI_API
#endif

/* 加载 OCR 推理模型 (对标 Halcon read_ocr_classifier):
 * 全局单例 predictor, 内部 std::mutex 互斥, 多线程安全。
 *   det_model_dir : DBNet 检测模型目录 (含 inference.pdmodel + inference.pdiparams)
 *   rec_model_dir : 识别模型目录 (含 inference.pdmodel + inference.pdiparams + dict.txt 字典)
 *   use_gpu       : 0=CPU, 非 0=GPU (默认卡 0, 显存 500MB)
 * 成功后全局生效; 重复调用将先释放旧模型再加载。
 * 返回: VISIONDISCOVER_AI_OK / VISIONDISCOVER_AI_ERR_NULL_POINTER / VISIONDISCOVER_AI_ERR_INVALID_PARAM / VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_ocr_load_model(const char* det_model_dir, const char* rec_model_dir, int use_gpu);

/* 释放全局 OCR 模型 (对标 Halcon clear_ocr_classifier; 幂等, 未加载时返回 VISIONDISCOVER_AI_OK) */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_ocr_release();

/* 图像文字识别 (对标 Halcon text_ocr):
 *   img           : 输入图像, 支持 byte 8UC1 灰度与 byte 8UC3 彩色 (BGR);
 *                   灰度输入内部扩展为 3 通道喂给模型
 *   roi           : 可为 NULL (全图识别); 非 NULL 时支持多连通域区域元组 ——
 *                   逐连通域包围盒分别识别, 输出文本框坐标已映射回原图绝对坐标系
 *   conf_thresh   : 置信度过滤阈值, 取值 [0,1], 等价 Halcon min_confidence
 *                   (识别置信度 >= 阈值的结果才输出)
 *   capacity      : 0=查询模式 (仅回填 out_count, 输出缓冲区传 NULL);
 *                   >0=输出模式 (输出指针全部非空校验, 容量不足返回 VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL)
 *   out_text_boxes : capacity*8 个 double, 每条文本 4 角点, 顺序
 *                    【col0,row0,col1,row1,col2,row2,col3,row3】 —— col=x 列在前, row=y 行在后,
 *                    严格对齐 Halcon text_box 输出: 顺时针四点 左上→右上→右下→左下 (亚像素原图坐标)
 *   out_confidence : capacity 个 double, 每条识别置信度 (0~1)
 *   out_text      : capacity * VISIONDISCOVER_AI_OCR_TEXT_MAX 字节, 每条 UTF-8 文本 NUL 结尾
 *   out_count     : 识别条目数 (查询/输出模式均回填)
 * 无识别结果时返回 VISIONDISCOVER_AI_OK 且 out_count=0 (不作为错误)。
 * 返回: VISIONDISCOVER_AI_OK / VISIONDISCOVER_AI_ERR_NULL_POINTER / VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL /
 *       VISIONDISCOVER_AI_ERR_INVALID_PARAM / VISIONDISCOVER_AI_ERR_IMAGE_EMPTY / VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED /
 *       VISIONDISCOVER_AI_ERR_OCR_NOT_LOADED / VISIONDISCOVER_AI_ERR_OCR_INFER */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_img_ocr(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, double conf_thresh, int capacity,
                               double* out_text_boxes, double* out_confidence, char* out_text, int* out_count);

/* ============================ 二维码识别扩展 (对标 Halcon find_data_code_2d) ============================
 * Halcon 对应调用链: create_data_code_2d_model('QR Code') -> find_data_code_2d(Image : SymbolXLDs :
 *   DataCodeHandle : ResultHandles, DecodedDataStrings) -> clear_data_code_2d_model。
 * 本库为 C ABI 精简为: VisionDiscover_AI_img_qr (识别) + VisionDiscover_AI_qr_release (释放全局配置, 幂等)。
 * 二维码为规则图形, 无 AI 模型权重, 不参与 check_compat_full golden 校验, 由独立 test_qr.cpp 验证;
 * 未编译 ZXing-C++ 时以桩实现编译, 返回 VISIONDISCOVER_AI_ERR_QR_NOT_AVAILABLE。 */
#define VISIONDISCOVER_AI_ERR_QR_INIT            (-130)  /* 解码器初始化失败 */
#define VISIONDISCOVER_AI_ERR_QR_DECODE          (-131)  /* 解码执行失败 */
#define VISIONDISCOVER_AI_ERR_QR_NOT_AVAILABLE   (-132)  /* 构建未启用 ZXing-C++ (桩实现) */

/* 单条二维码文本缓冲步长 (字节): out_text 为 capacity * VISIONDISCOVER_AI_QR_TEXT_MAX 的连续缓冲,
 * 第 i 条写入 out_text + i*VISIONDISCOVER_AI_QR_TEXT_MAX, UTF-8 且 NUL 结尾, 超长截断 */
#define VISIONDISCOVER_AI_QR_TEXT_MAX 1024

/* 二维码识别 (对标 Halcon find_data_code_2d 的检测+解码):
 *   img      : 输入图像, 支持 byte 8UC1 灰度 / 8UC3 彩色 (BGR)
 *   roi      : 可为 NULL (全图); 非 NULL 时支持多连通域, 逐连通域包围盒分别解码,
 *              输出 4 角点坐标已映射回原图绝对坐标系 (与 Halcon reduced domain 语义一致)
 *   capacity : 0=查询模式 (仅回填 out_count, 输出缓冲区传 NULL);
 *              >0=输出模式 (输出指针全部非空校验, 容量不足返回 VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL)
 *   out_boxes : capacity*8 个 double, 每个二维码 4 角点, 顺序
 *               【col0,row0,col1,row1,col2,row2,col3,row3】 —— col=x 在前, row=y 在后,
 *               顺时针 左上→右上→右下→左下 (与 Halcon 通用 (row,col) 相反, 换算见报告)
 *   out_text : capacity * VISIONDISCOVER_AI_QR_TEXT_MAX 字节, 每个二维码 UTF-8 内容 NUL 结尾
 *   out_count: 识别到的二维码个数 (查询/输出模式均回填)
 * 未识别到二维码时返回 VISIONDISCOVER_AI_OK 且 out_count=0 (不作为错误)。
 * 返回: VISIONDISCOVER_AI_OK / VISIONDISCOVER_AI_ERR_NULL_POINTER / VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL /
 *       VISIONDISCOVER_AI_ERR_INVALID_PARAM / VISIONDISCOVER_AI_ERR_IMAGE_EMPTY / VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED /
 *       VISIONDISCOVER_AI_ERR_QR_NOT_AVAILABLE / VISIONDISCOVER_AI_ERR_QR_DECODE */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_img_qr(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, int capacity,
                              double* out_boxes, char* out_text, int* out_count);

/* 释放二维码识别全局资源 (对标 Halcon clear_data_code_2d_model; 幂等, 未初始化返回 VISIONDISCOVER_AI_OK) */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_qr_release();

/* ============================ 边缘模板匹配 (对标 Halcon create_shape_model / find_shape_model) ============================
 * 算法内核来自 VisionDiscovery_2d / EdgeMatchCpp (Apache-2.0):
 *   灰度边缘点方向余弦打分 + 金字塔由粗到精 + 角度分层收敛 + 亚像素爬山, 旋转解析计算。
 * 参数命名/取值语义对齐 Halcon:
 *   VisionDiscover_AI_crt_shape_model  <-> create_shape_model(Template : : NumLevels, AngleStart, AngleExtent,
 *                              AngleStep, Optimization, Metric, Contrast, MinContrast : ModelID)
 *   VisionDiscover_AI_find_shape_model <-> find_shape_model(Image : : ModelID, AngleStart, AngleExtent, MinScore,
 *                              NumMatches, MaxOverlap, SubPixel, NumLevels, Greediness :
 *                              Row, Column, Angle, Score)
 *   VisionDiscover_AI_free_shape_model <-> clear_shape_model(ModelID)
 * 与 Halcon 的差异: Halcon 用 reduce_domain 限定搜索域, 本库以显式 roi 参数等价表达。
 * 不参与 check_compat_full golden 哈希校验, 独立 test_shape_match.cpp 验证;
 * 未编译 EdgeMatchCpp 时以桩实现编译, 返回 VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE。 */
#define VISIONDISCOVER_AI_ERR_SHAPE_MODEL_CREATE      (-140)  /* 模板构建失败 (无有效边缘/参数非法) */
#define VISIONDISCOVER_AI_ERR_SHAPE_MATCH             (-141)  /* 匹配执行失败 */
#define VISIONDISCOVER_AI_ERR_SHAPE_MODEL_INVALID     (-142)  /* 模板句柄无效/已释放 */
#define VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE (-143)  /* 构建未启用 EdgeMatchCpp (桩实现) */

/* 创建形状模板 (对标 Halcon create_shape_model):
 *   tmpl         : 模板图像, 支持 byte 8UC1 灰度 / 8UC3 彩色 (内部转灰度; Halcon 要求 byte 单通道)
 *   roi          : 可为 NULL (整图建模); 非 NULL 时取所有连通域包围盒的并集作为模板 ROI
 *   num_levels   : 金字塔层数, 0=自动 (对齐 Halcon NumLevels=0/'auto')
 *   angle_start  : 起始角度 (弧度, 对齐 Halcon)
 *   angle_extent : 角度范围 (弧度, 对齐 Halcon; 0 表示单角度)
 *   angle_step   : 粗层角度步长 (弧度), 0=自动 (默认 6°); 内部分层后逐层减半
 *   optimization : 'none' / 'auto' / 'point_reduction_low' / 'point_reduction_medium' /
 *                  'point_reduction_high' (NULL 或 "" = auto); 控制边缘点数量上限
 *   metric       : 'use_polarity' (默认); EdgeMatch 内核为极性敏感, 其他取值返回 INVALID_PARAM
 *   min_contrast : 边缘梯度幅值门限 (对齐 Halcon MinContrast), <=0 时用默认 40
 * 返回: VISIONDISCOVER_AI_OK / NULL_POINTER / INVALID_PARAM / IMAGE_EMPTY / TYPE_UNSUPPORTED /
 *       VISIONDISCOVER_AI_ERR_SHAPE_MODEL_CREATE / VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_crt_shape_model(VISIONDISCOVER_AI_IMG tmpl, VISIONDISCOVER_AI_REG roi, int num_levels,
                                       double angle_start, double angle_extent, double angle_step,
                                       const char* optimization, const char* metric, int min_contrast,
                                       VISIONDISCOVER_AI_SHAPEMODEL* out_model);

/* 形状模板匹配 (对标 Halcon find_shape_model):
 *   img          : 搜索图像, byte 8UC1 / 8UC3
 *   roi          : 可为 NULL (全图); 非 NULL 时逐连通域包围盒搜索, 输出坐标映射回原图 (等价 reduce_domain)
 *   model        : VisionDiscover_AI_crt_shape_model 返回的句柄
 *   angle_start  : 搜索起始角 (弧度); 传 NAN 使用建模时参数
 *   angle_extent : 搜索角范围 (弧度); 传 NAN 使用建模时参数
 *   min_score    : 最低分数 [0,1] (对齐 Halcon MinScore)
 *   num_matches  : 期望最多返回几个匹配 (>=1; 对齐 Halcon NumMatches)
 *   max_overlap  : 允许的重叠比例 [0,1) (对齐 Halcon MaxOverlap; 用于多目标去重)
 *   sub_pixel    : 'none' / 'interpolation' (默认) / 'least_squares' (对齐 Halcon SubPixel)
 *   num_levels   : 使用金字塔层数, 0=全部 (对齐 Halcon NumLevels)
 *   greediness   : 贪婪度 [0,1] (对齐 Halcon Greediness)
 *   capacity     : 0=查询模式 (仅回填 out_count); >0=输出模式 (输出指针全部非空校验,
 *                  容量不足返回 VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL)
 *   out_rows/out_cols/out_angles/out_scores: capacity 个元素, 按分数降序;
 *                  angle 为弧度 (对齐 Halcon Angle); (row,col) 为模板中心在原图绝对坐标
 * 无匹配时返回 VISIONDISCOVER_AI_OK 且 out_count=0。
 * 返回: VISIONDISCOVER_AI_OK / NULL_POINTER / CAPACITY_TOO_SMALL / INVALID_PARAM / IMAGE_EMPTY /
 *       TYPE_UNSUPPORTED / VISIONDISCOVER_AI_ERR_SHAPE_MODEL_INVALID / VISIONDISCOVER_AI_ERR_SHAPE_MATCH /
 *       VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_find_shape_model(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, VISIONDISCOVER_AI_SHAPEMODEL model,
                                        double angle_start, double angle_extent, double min_score,
                                        int num_matches, double max_overlap, const char* sub_pixel,
                                        int num_levels, double greediness, int capacity,
                                        double* out_rows, double* out_cols, double* out_angles,
                                        double* out_scores, int* out_count);

/* 释放形状模板 (对标 Halcon clear_shape_model; NULL 时返回 VISIONDISCOVER_AI_OK) */
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_free_shape_model(VISIONDISCOVER_AI_SHAPEMODEL model);

#ifdef __cplusplus
}
#endif

#endif /* VISIONDISCOVER_AI_H */
