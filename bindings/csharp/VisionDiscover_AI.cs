// ============================================================================
//  VisionDiscover_AI.cs — VisionDiscover_AI C# P/Invoke 转接口
// ============================================================================
//  用途:
//    C# (.NET 8 / .NET Framework 4.7.2+) 调用 VisionDiscover_AI.dll 的
//    纯 C 导出接口。每个函数与 include/VisionDiscover_AI.h 一一对应。
//
//  部署:
//    把 VisionDiscover_AI.dll 与 opencv_world4120.dll (以及 OCR 需要的
//    paddle_inference.dll / mklml.dll / libiomp5md.dll / mkldnn.dll / common.dll)
//    放到 C# 程序的输出目录或 PATH 中; 本文件用 DllImport("VisionDiscover_AI")
//    按名称加载, 不写死路径。
//
//  约定:
//    - 所有句柄在 C# 侧为 IntPtr, 必须经对应的 VisionDiscover_AI_*_free 释放;
//      推荐使用 SafeHandle 或 VisionDiscover_AI::VisionDiscover_AIException + try/finally 管理生命周期。
//    - 元组输出遵循 capacity 两段式:
//        先 capacity=0 且数组传 null 查询个数 (outCount),
//        再按个数分配数组重新调用。
//    - 文本为 UTF-8; 定长文本缓冲步长见 OcrTextMax / QrTextMax。
//    - 坐标: Row 向下、Column 向右; 角度为弧度。
// ============================================================================
#nullable enable

using System;
using System.Runtime.InteropServices;

namespace VisionDiscover_AI
{
    /// <summary>算子返回码 (VISIONDISCOVER_AIStatus 及 AI 扩展错误码)。</summary>
    public enum VisionDiscover_AIStatus
    {
        Ok = 0,
        NullPointer = 1,
        InvalidHandle = 2,
        InvalidParam = 3,
        ImageEmpty = 4,
        TypeUnsupported = 5,
        ChannelsUnsupported = 6,
        RoiOutOfBounds = 7,
        RoiEmpty = 8,
        NotImplemented = 9,
        Io = 10,
        CapacityTooSmall = 11,
        Internal = 12,

        /// <summary>OCR 模型目录/文件缺失或配置非法。</summary>
        OcrModelLoad = -120,
        /// <summary>OCR 推理执行失败。</summary>
        OcrInfer = -121,
        /// <summary>未加载 OCR 模型或已释放。</summary>
        OcrNotLoaded = -122,

        /// <summary>二维码解码器初始化失败。</summary>
        QrInit = -130,
        /// <summary>二维码解码执行失败。</summary>
        QrDecode = -131,
        /// <summary>构建未启用 ZXing-C++ (桩实现)。</summary>
        QrNotAvailable = -132,

        /// <summary>形状模板构建失败 (无有效边缘/参数非法)。</summary>
        ShapeModelCreate = -140,
        /// <summary>形状模板匹配执行失败。</summary>
        ShapeMatch = -141,
        /// <summary>形状模板句柄无效或已释放。</summary>
        ShapeModelInvalid = -142,
        /// <summary>构建未启用 EdgeMatchCpp (桩实现)。</summary>
        ShapeMatchUnavailable = -143
    }

    /// <summary>
    /// VisionDiscover_AI.dll 原始 P/Invoke 声明。
    /// 句柄参数/返回值统一为 <see cref="IntPtr"/>, 必须由对应的 VisionDiscover_AI_*_free 释放。
    /// </summary>
    public static class VisionDiscover_AI
    {
        private const string Dll = "VisionDiscover_AI";
        private const CallingConvention Cdecl = CallingConvention.Cdecl;

        // 定长文本缓冲步长 (字节)
        /// <summary>OCR 每条文本在 out_text 缓冲中的固定步长 (字节, UTF-8, NUL 结尾)。</summary>
        public const int OcrTextMax = 256;
        /// <summary>二维码每条文本在 out_text 缓冲中的固定步长 (字节, UTF-8, NUL 结尾)。</summary>
        public const int QrTextMax = 1024;

        // ==================== 公共 ====================

        /// <summary>库版本字符串指针 (UTF-8, NUL 结尾)。请用 <see cref="GetVersion"/> 转换为 string。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern IntPtr VisionDiscover_AI_get_ver();

        /// <summary>当前线程最近一次错误描述指针 (UTF-8, NUL 结尾)。请用 <see cref="GetLastError"/>。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern IntPtr VisionDiscover_AI_get_err();

        /// <summary>把 VisionDiscover_AI_get_ver() 的 UTF-8 指针转换为托管字符串。</summary>
        public static string GetVersion()
        {
            IntPtr p = VisionDiscover_AI_get_ver();
            return p == IntPtr.Zero ? string.Empty : (Marshal.PtrToStringUTF8(p) ?? string.Empty);
        }

        /// <summary>把 VisionDiscover_AI_get_err() 的 UTF-8 指针转换为托管字符串。</summary>
        public static string GetLastError()
        {
            IntPtr p = VisionDiscover_AI_get_err();
            return p == IntPtr.Zero ? string.Empty : (Marshal.PtrToStringUTF8(p) ?? string.Empty);
        }

        /// <summary>清除当前线程的错误状态。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_clr_err();

        /// <summary>释放图像句柄 (传 IntPtr.Zero 安全)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_img_free(IntPtr img);

        /// <summary>释放区域句柄 (传 IntPtr.Zero 安全)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_reg_free(IntPtr region);

        /// <summary>释放亚像素轮廓句柄 (传 IntPtr.Zero 安全)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_cnt_free(IntPtr contour);

        /// <summary>释放 2D 变换矩阵句柄 (传 IntPtr.Zero 安全)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_hmat2d_free(IntPtr matrix);

        /// <summary>释放卡尺句柄 (传 IntPtr.Zero 安全)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern void VisionDiscover_AI_cal_free(IntPtr caliper);

        // ==================== 图像 IO 与创建 ====================

        /// <summary>读图像 (png/bmp/jpg/tiff 等); 彩色图保持 3 通道。</summary>
        /// <param name="path">文件路径 (UTF-8)。</param>
        /// <param name="outImg">输出图像句柄, 需 VisionDiscover_AI_img_free。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_rd_img(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string path, out IntPtr outImg);

        /// <summary>写图像 (按扩展名编码)。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="path">输出文件路径。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_wr_img(
            IntPtr img, [MarshalAs(UnmanagedType.LPUTF8Str)] string path);

        /// <summary>深拷贝图像。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="outImg">输出新图像句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_copy_img(IntPtr img, out IntPtr outImg);

        /// <summary>生成全 0 常量图像。</summary>
        /// <param name="type">'byte' | 'uint2' | 'int2' | 'real'。</param>
        /// <param name="width">宽度 (Column 方向像素数)。</param>
        /// <param name="height">高度 (Row 方向像素数)。</param>
        /// <param name="outImg">输出图像句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_img_const(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string type,
            int width, int height, out IntPtr outImg);

        /// <summary>生成常灰度值图像 (灰度值超类型范围时饱和)。</summary>
        /// <param name="type">像素类型字符串。</param>
        /// <param name="width">宽度。</param>
        /// <param name="height">高度。</param>
        /// <param name="grayValue">常量灰度值。</param>
        /// <param name="outImg">输出图像句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_img_like(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string type,
            int width, int height, double grayValue, out IntPtr outImg);

        /// <summary>获取图像尺寸。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="width">输出宽度 (像素列数)。</param>
        /// <param name="height">输出高度 (像素行数)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_get_img_size(
            IntPtr img, out int width, out int height);

        /// <summary>获取像素类型字符串。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="typeBuf">输出缓冲 (建议 32 字节, ASCII/UTF-8)。</param>
        /// <param name="bufLen">缓冲字节数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_get_img_type(
            IntPtr img, byte[] typeBuf, int bufLen);

        /// <summary>像素类型转换 (整型四舍五入并饱和; real 保留浮点)。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="type">目标类型字符串。</param>
        /// <param name="outImg">输出图像句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_conv_type(
            IntPtr img, [MarshalAs(UnmanagedType.LPUTF8Str)] string type, out IntPtr outImg);

        /// <summary>彩色转灰度: gray = 0.299R + 0.587G + 0.114B (仅 3 通道 byte)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_rgb2gray(IntPtr img, out IntPtr outImg);

        /// <summary>读取单点灰度值。</summary>
        /// <param name="img">输入图像。</param>
        /// <param name="row">行坐标 (0 基)。</param>
        /// <param name="col">列坐标 (0 基)。</param>
        /// <param name="value">输出灰度值。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_get_gray(
            IntPtr img, int row, int col, out double value);

        // ==================== 图像算术 ====================

        /// <summary>逐像素加法: out = (img1 + img2) * mult + add。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_add(
            IntPtr img1, IntPtr img2, double mult, double add, out IntPtr outImg);

        /// <summary>逐像素减法: out = (img1 - img2) * mult + sub。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_sub(
            IntPtr img1, IntPtr img2, double mult, double sub, out IntPtr outImg);

        /// <summary>逐像素乘法: out = img1 * img2 * mult + add。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_mul(
            IntPtr img1, IntPtr img2, double mult, double add, out IntPtr outImg);

        /// <summary>绝对差 |img1 - img2|。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_absdiff(
            IntPtr img1, IntPtr img2, out IntPtr outImg);

        /// <summary>灰度取反: byte:255-g, uint2:65535-g, int2:32767-g, real:1.0-g。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_inv(IntPtr img, out IntPtr outImg);

        /// <summary>逐像素最小值。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_min(
            IntPtr img1, IntPtr img2, out IntPtr outImg);

        /// <summary>逐像素最大值。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_max(
            IntPtr img1, IntPtr img2, out IntPtr outImg);

        /// <summary>灰度线性变换: out = img * mult + add。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_scale(
            IntPtr img, double mult, double add, out IntPtr outImg);

        // ==================== 几何变换 ====================

        /// <summary>ROI 裁剪, 闭区间 [row1,col1]..[row2,col2]; 越界报错。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_crop_rect(
            IntPtr img, int row1, int col1, int row2, int col2, out IntPtr outImg);

        /// <summary>镜像。</summary>
        /// <param name="direction">'row'(上下) | 'column'(左右) | 'both' | 'diagonal'(转置)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_mirror(
            IntPtr img, [MarshalAs(UnmanagedType.LPUTF8Str)] string direction, out IntPtr outImg);

        /// <summary>绕点 (rowOrigin,colOrigin) 旋转 phi 弧度; 输出同尺寸, 边界填 0。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_warp_rot(
            IntPtr img, double phi, double rowOrigin, double colOrigin, out IntPtr outImg);

        /// <summary>缩放到指定尺寸。</summary>
        /// <param name="interpolation">'nearest_neighbor' | 'bilinear' | 'bicubic'(未实现)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_zoom_sz(
            IntPtr img, int width, int height,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string interpolation, out IntPtr outImg);

        /// <summary>按比例缩放: scaleRow 乘行向尺寸, scaleCol 乘列向尺寸。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_zoom_fac(
            IntPtr img, double scaleRow, double scaleCol,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string interpolation, out IntPtr outImg);

        // ==================== 预处理滤波 / 阈值 ====================

        /// <summary>高斯滤波; size ∈ {3,5,7,9,11}; 边界 mirrored。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_gauss(IntPtr img, int size, out IntPtr outImg);

        /// <summary>均值滤波; maskWidth×maskHeight 为奇数; 边界 mirrored。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_mean(
            IntPtr img, int maskWidth, int maskHeight, out IntPtr outImg);

        /// <summary>中值滤波; maskType ∈ {square,circle}; 不支持 int2。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_median(
            IntPtr img, [MarshalAs(UnmanagedType.LPUTF8Str)] string maskType,
            int height, int width, out IntPtr outImg);

        /// <summary>图像增强: out = g + factor * (g - mean(mask))。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_emphasize(
            IntPtr img, int maskWidth, int maskHeight, double factor, out IntPtr outImg);

        /// <summary>直方图均衡化 (仅 byte)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_eqhist(IntPtr img, out IntPtr outImg);

        /// <summary>阈值分割: 输出 { minGray &lt;= g &lt;= maxGray } 的区域。</summary>
        /// <param name="minGray">灰度下限 (含)。</param>
        /// <param name="maxGray">灰度上限 (含)。</param>
        /// <param name="outRegion">输出区域句柄, 需 VisionDiscover_AI_reg_free。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_thr_range(
            IntPtr img, double minGray, double maxGray, out IntPtr outRegion);

        /// <summary>动态阈值 (对标 dyn_threshold)。</summary>
        /// <param name="orig">输入图像。</param>
        /// <param name="threshImg">阈值参考图 (尺寸/类型一致)。</param>
        /// <param name="offset">偏移量。</param>
        /// <param name="lightDark">'light' | 'dark' | 'equal' | 'not_equal'。</param>
        /// <param name="outRegion">输出区域句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_thr_local(
            IntPtr orig, IntPtr threshImg, double offset,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string lightDark, out IntPtr outRegion);

        // ==================== 区域生成 ====================

        /// <summary>平行坐标轴矩形区域 (闭区间)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_reg_rect(
            int row1, int col1, int row2, int col2, out IntPtr outRegion);

        /// <summary>任意方向矩形区域。</summary>
        /// <param name="row">中心行坐标。</param>
        /// <param name="col">中心列坐标。</param>
        /// <param name="phi">主轴角 (弧度)。</param>
        /// <param name="length1">主轴半长。</param>
        /// <param name="length2">垂直半宽。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_reg_rrect(
            double row, double col, double phi, double length1, double length2, out IntPtr outRegion);

        /// <summary>圆区域。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_reg_cir(
            double row, double col, double radius, out IntPtr outRegion);

        /// <summary>离散点集区域; rows/cols 为两个等长数组, 取前 count 个。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_reg_pts(
            int[] rows, int[] cols, int count, out IntPtr outRegion);

        // ==================== 区域运算 ====================

        /// <summary>8 邻域连通域拆分, 每个连通域成为元组中一个对象。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_ext_conn(IntPtr region, out IntPtr outRegion);

        /// <summary>元组内对象个数。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_obj_cnt(IntPtr region, out int count);

        /// <summary>提取第 index 个对象 (0 基)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_obj_sel(
            IntPtr region, int index, out IntPtr outRegion);

        /// <summary>元组全部对象合并为单对象。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_union1(IntPtr region, out IntPtr outRegion);

        /// <summary>逐对象并集 (长度不等时以各自末对象补齐)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_union2(
            IntPtr r1, IntPtr r2, out IntPtr outRegion);

        /// <summary>逐对象交集。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_inter(
            IntPtr r1, IntPtr r2, out IntPtr outRegion);

        /// <summary>逐对象差集 r1 \ r2。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_diff(
            IntPtr r1, IntPtr r2, out IntPtr outRegion);

        /// <summary>形状变换。</summary>
        /// <param name="shape">'rectangle1' | 'rectangle2' | 'convex' | 'inner_circle' | 'outer_circle'。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_shape_trans(
            IntPtr region, [MarshalAs(UnmanagedType.LPUTF8Str)] string shape, out IntPtr outRegion);

        /// <summary>孔洞填充。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_fill_up(IntPtr region, out IntPtr outRegion);

        /// <summary>单特征筛选 (minValue &lt;= feature &lt;= maxValue)。</summary>
        /// <param name="feature">'area' | 'width' | 'height' | 'row' | 'column' | 'row1' | 'column1'
        /// | 'row2' | 'column2' | 'ra' | 'rb' | 'circularity'。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_shape_filter(
            IntPtr region, [MarshalAs(UnmanagedType.LPUTF8Str)] string feature,
            double minValue, double maxValue, out IntPtr outRegion);

        /// <summary>把区域绘制到图像副本。</summary>
        /// <param name="region">待绘制区域。</param>
        /// <param name="img">底图。</param>
        /// <param name="grayValue">绘制灰度值。</param>
        /// <param name="type">'fill'(填充) | 'margin'(仅边界)。</param>
        /// <param name="outImg">输出图像句柄。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_paint(
            IntPtr region, IntPtr img, double grayValue,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string type, out IntPtr outImg);

        // ==================== 区域特征 ====================

        /// <summary>逐对象面积与亚像素质心。</summary>
        /// <param name="region">区域元组。</param>
        /// <param name="areas">面积输出数组 (长度 &gt;= capacity)。</param>
        /// <param name="rows">质心行坐标输出数组。</param>
        /// <param name="cols">质心列坐标输出数组。</param>
        /// <param name="capacity">数组容量; 0 表示仅查询个数。</param>
        /// <param name="outCount">实际对象数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_cal_ac(
            IntPtr region, double[]? areas, double[]? rows, double[]? cols,
            int capacity, out int outCount);

        /// <summary>逐对象最小外接正矩形。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_rect1(
            IntPtr region, double[]? row1, double[]? col1, double[]? row2, double[]? col2,
            int capacity, out int outCount);

        /// <summary>逐对象最小外接旋转矩形 (面积最小; length1 &gt;= length2)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_rect2(
            IntPtr region, double[]? row, double[]? col, double[]? phi,
            double[]? length1, double[]? length2, int capacity, out int outCount);

        // ==================== 区域形态学 ====================

        /// <summary>矩形结构元腐蚀。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_erode_rect(
            IntPtr region, int maskWidth, int maskHeight, out IntPtr outRegion);

        /// <summary>矩形结构元膨胀。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_dilate_rect(
            IntPtr region, int maskWidth, int maskHeight, out IntPtr outRegion);

        /// <summary>圆盘结构元腐蚀。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_erode_cir(
            IntPtr region, double radius, out IntPtr outRegion);

        /// <summary>圆盘结构元膨胀。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_dilate_cir(
            IntPtr region, double radius, out IntPtr outRegion);

        /// <summary>矩形开运算 (先腐蚀后膨胀)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_open_rect(
            IntPtr region, int maskWidth, int maskHeight, out IntPtr outRegion);

        /// <summary>矩形闭运算 (先膨胀后腐蚀)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_close_rect(
            IntPtr region, int maskWidth, int maskHeight, out IntPtr outRegion);

        /// <summary>圆盘开运算。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_open_cir(
            IntPtr region, double radius, out IntPtr outRegion);

        /// <summary>圆盘闭运算。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_morph_close_cir(
            IntPtr region, double radius, out IntPtr outRegion);

        // ==================== 卡尺测量 / 亚像素轮廓 ====================

        /// <summary>生成卡尺句柄。</summary>
        /// <param name="row">卡尺中心行坐标。</param>
        /// <param name="col">卡尺中心列坐标。</param>
        /// <param name="phi">主轴角 (弧度)。</param>
        /// <param name="length1">主轴半长。</param>
        /// <param name="length2">垂直半宽。</param>
        /// <param name="width">目标图像宽度 (执行卡尺时校验)。</param>
        /// <param name="height">目标图像高度。</param>
        /// <param name="interpolation">'nearest_neighbor' | 'bilinear'。</param>
        /// <param name="outCaliper">输出卡尺句柄, 需 VisionDiscover_AI_cal_free。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_cal_rrect(
            double row, double col, double phi, double length1, double length2,
            int width, int height,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string interpolation, out IntPtr outCaliper);

        /// <summary>单边缘检测 (沿卡尺主轴取 profile 后求一阶导极值)。</summary>
        /// <param name="img">输入图像 (尺寸需与卡尺定义一致)。</param>
        /// <param name="caliper">卡尺句柄。</param>
        /// <param name="sigma">高斯平滑 sigma。</param>
        /// <param name="threshold">梯度幅值门限。</param>
        /// <param name="transition">'all' | 'positive' | 'negative'。</param>
        /// <param name="select">'all' | 'first' | 'last'。</param>
        /// <param name="rowEdges">输出边缘行坐标数组。</param>
        /// <param name="colEdges">输出边缘列坐标数组。</param>
        /// <param name="amplitude">输出带符号梯度幅值数组。</param>
        /// <param name="distance">输出相邻边缘距离数组 (首个为 0)。</param>
        /// <param name="capacity">输出数组容量; 0=仅查询个数。</param>
        /// <param name="outCount">实际边缘数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cal_ext_edge(
            IntPtr img, IntPtr caliper, double sigma, double threshold,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string transition,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string select,
            double[]? rowEdges, double[]? colEdges, double[]? amplitude, double[]? distance,
            int capacity, out int outCount);

        /// <summary>成对边缘检测 (对标 measure_pairs)。</summary>
        /// <param name="pairWidth">输出每组边缘对的内宽。</param>
        /// <param name="pairSize">输出与下一对的外宽 (最后一对为 0)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cal_ext_edge_pair(
            IntPtr img, IntPtr caliper, double sigma, double threshold,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string transition,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string select,
            double[]? rowBegin, double[]? colBegin, double[]? ampFirst,
            double[]? rowEnd, double[]? colEnd, double[]? ampSecond,
            double[]? pairWidth, double[]? pairSize, int capacity, out int outCount);

        /// <summary>亚像素轮廓提取 (对标 edges_sub_pix)。</summary>
        /// <param name="filter">目前仅 'canny'。</param>
        /// <param name="sigma">高斯平滑。</param>
        /// <param name="threshold">滞后低阈值 (高阈值 = 2.5 * threshold)。</param>
        /// <param name="outContour">输出轮廓句柄, 需 VisionDiscover_AI_cnt_free。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_ext_cnt(
            IntPtr img, [MarshalAs(UnmanagedType.LPUTF8Str)] string filter,
            double sigma, double threshold, out IntPtr outContour);

        // ==================== 轮廓拟合与访问 ====================

        /// <summary>逐轮廓直线拟合。</summary>
        /// <param name="algorithm">'tukey' | 'regression'。</param>
        /// <param name="clippingFactor">Tukey 截断系数 (&gt;0)。</param>
        /// <param name="rowBegin">输出线段起点行坐标。</param>
        /// <param name="colBegin">输出线段起点列坐标。</param>
        /// <param name="rowEnd">输出线段终点行坐标。</param>
        /// <param name="colEnd">输出线段终点列坐标。</param>
        /// <param name="nx">输出法线行分量。</param>
        /// <param name="ny">输出法线列分量。</param>
        /// <param name="dist">输出法线式距离 (dist &gt;= 0)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_ft_line(
            IntPtr contour, [MarshalAs(UnmanagedType.LPUTF8Str)] string algorithm,
            double clippingFactor,
            double[]? rowBegin, double[]? colBegin, double[]? rowEnd, double[]? colEnd,
            double[]? nx, double[]? ny, double[]? dist, int capacity, out int outCount);

        /// <summary>逐轮廓圆拟合。</summary>
        /// <param name="algorithm">'algebraic' | 'geometric'。</param>
        /// <param name="maxNumIterations">geometric 最大迭代次数 (0=默认)。</param>
        /// <param name="rows">输出圆心行坐标。</param>
        /// <param name="cols">输出圆心列坐标。</param>
        /// <param name="radius">输出半径。</param>
        /// <param name="startPhi">输出首点极角 [0,2π)。</param>
        /// <param name="endPhi">输出末点极角 [0,2π)。</param>
        /// <param name="pointOrder">输出点序: 0=positive, 1=negative。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_ft_cir(
            IntPtr contour, [MarshalAs(UnmanagedType.LPUTF8Str)] string algorithm,
            int maxNumIterations,
            double[]? rows, double[]? cols, double[]? radius,
            double[]? startPhi, double[]? endPhi, int[]? pointOrder,
            int capacity, out int outCount);

        /// <summary>元组内轮廓条数。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_get_num(IntPtr contour, out int count);

        /// <summary>第 index 条轮廓的亚像素点序列。</summary>
        /// <param name="index">轮廓索引 (0 基)。</param>
        /// <param name="rows">输出点行坐标数组。</param>
        /// <param name="cols">输出点列坐标数组。</param>
        /// <param name="capacity">数组容量; 0=仅查询点数。</param>
        /// <param name="outCount">实际点数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_get_pts(
            IntPtr contour, int index, double[]? rows, double[]? cols,
            int capacity, out int outCount);

        // ==================== 2D 变换 ====================

        /// <summary>单位矩阵。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_hmat2d_id(out IntPtr outMatrix);

        /// <summary>复合平移: out = 平移(tx,ty) ∘ h。</summary>
        /// <param name="tx">沿 Column 平移量。</param>
        /// <param name="ty">沿 Row 平移量。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_hmat2d_trans(
            IntPtr h, double tx, double ty, out IntPtr outMatrix);

        /// <summary>复合旋转: out = 绕点(rowPoint,colPoint)旋转(phi) ∘ h。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_hmat2d_rot(
            IntPtr h, double phi, double rowPoint, double colPoint, out IntPtr outMatrix);

        /// <summary>复合缩放: out = 绕点缩放(sx,sy) ∘ h。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_hmat2d_scale(
            IntPtr h, double sx, double sy, double rowPoint, double colPoint, out IntPtr outMatrix);

        /// <summary>矩阵复合: out = left · right (点先经 right 再经 left)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_hmat2d_comp(
            IntPtr left, IntPtr right, out IntPtr outMatrix);

        /// <summary>由参考位姿 (row1,col1,angle1) 与目标位姿 (row2,col2,angle2) 构造刚体变换。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_vec_angle2rig(
            double row1, double col1, double angle1,
            double row2, double col2, double angle2, out IntPtr outMatrix);

        /// <summary>点对最小二乘刚体变换 (Kabsch)。注意: px/qx 为 Column, py/qy 为 Row。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_vec2rig(
            double[] px, double[] py, double[] qx, double[] qy,
            int count, out IntPtr outMatrix);

        /// <summary>点对最小二乘相似变换 (含等比缩放)。注意: px/qx 为 Column, py/qy 为 Row。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_vec2sim(
            double[] px, double[] py, double[] qx, double[] qy,
            int count, out IntPtr outMatrix);

        /// <summary>点对单应变换 (&gt;=4 点; pw/qw 必须全为 1)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_vec2proj(
            double[] px, double[] py, double[] pw,
            double[] qx, double[] qy, double[] qw,
            int count, out IntPtr outMatrix);

        /// <summary>点仿射变换 (不做齐次除)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_pt_warp_aff(
            IntPtr h, double row, double col, out double rowT, out double colT);

        /// <summary>点投影变换 (做齐次除)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_pt_warp_proj(
            IntPtr h, double row, double col, out double rowT, out double colT);

        /// <summary>图像仿射变换 (输出同尺寸, 边界填 0, 双线性)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_warp_aff(
            IntPtr h, IntPtr img, out IntPtr outImg);

        /// <summary>图像投影变换 (输出同尺寸, 边界填 0, 双线性)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_warp_proj(
            IntPtr h, IntPtr img, out IntPtr outImg);

        /// <summary>区域仿射变换 (最近邻)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_warp_aff(
            IntPtr h, IntPtr region, out IntPtr outRegion);

        /// <summary>区域投影变换 (最近邻)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_reg_warp_proj(
            IntPtr h, IntPtr region, out IntPtr outRegion);

        /// <summary>轮廓逐点仿射变换。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_warp_aff(
            IntPtr h, IntPtr contour, out IntPtr outContour);

        /// <summary>轮廓逐点投影变换。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_cnt_warp_proj(
            IntPtr h, IntPtr contour, out IntPtr outContour);

        // ==================== 几何计算 ====================

        /// <summary>直线 A→B 与 Column 轴夹角, 范围 (-π, π]。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_geo_angle_lx(
            double row1, double col1, double row2, double col2, out double angle);

        /// <summary>直线 AB 转向直线 CD 的夹角, 范围 (-π, π]。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_geo_angle_ll(
            double rowA, double colA, double rowB, double colB,
            double rowC, double colC, double rowD, double colD, out double angle);

        /// <summary>两点距离。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_geo_dist_pp(
            double row1, double col1, double row2, double col2, out double distance);

        /// <summary>点 P 到直线 AB 的距离 (不带符号)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_geo_dist_pl(
            double row, double col, double row1, double col1, double row2, double col2,
            out double distance);

        // ==================== OCR ====================

        /// <summary>加载 Paddle-OCR 模型 (全局单例, 多线程安全; 重复调用先释放旧模型)。</summary>
        /// <param name="detModelDir">DBNet 检测模型目录。</param>
        /// <param name="recModelDir">识别模型目录 (含 dict.txt)。</param>
        /// <param name="useGpu">0=CPU, 非 0=GPU (需要 GPU 版 Paddle Inference)。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_ocr_load_model(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string detModelDir,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string recModelDir, int useGpu);

        /// <summary>释放全局 OCR 模型 (幂等)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_ocr_release();

        /// <summary>OCR 文字识别 (对标 text_ocr)。</summary>
        /// <param name="img">输入图像 (byte 8UC1 / 8UC3)。</param>
        /// <param name="roi">搜索区域句柄, IntPtr.Zero=全图; 多连通域逐区域识别。</param>
        /// <param name="confThreshold">置信度下限 [0,1]。</param>
        /// <param name="capacity">0=查询数量; &gt;0=输出。</param>
        /// <param name="textBoxes">每条文本 8 个 double: [col0,row0,...,col3,row3], 共 capacity*8。</param>
        /// <param name="confidence">每条文本置信度, 共 capacity 个。</param>
        /// <param name="text">capacity * OcrTextMax 字节, 每条 UTF-8 且 NUL 结尾。</param>
        /// <param name="outCount">识别条目数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_ocr(
            IntPtr img, IntPtr roi, double confThreshold, int capacity,
            double[]? textBoxes, double[]? confidence, byte[]? text, out int outCount);

        // ==================== 二维码 ====================

        /// <summary>二维码识别 (对标 find_data_code_2d)。</summary>
        /// <param name="img">输入图像 (byte 8UC1 / 8UC3)。</param>
        /// <param name="roi">搜索区域句柄, IntPtr.Zero=全图; 多连通域逐区域识别。</param>
        /// <param name="capacity">0=查询数量; &gt;0=输出。</param>
        /// <param name="boxes">每个二维码 8 个 double: [col0,row0,...,col3,row3], 共 capacity*8。</param>
        /// <param name="text">capacity * QrTextMax 字节, 每个 UTF-8 且 NUL 结尾。</param>
        /// <param name="outCount">识别到的二维码个数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_img_qr(
            IntPtr img, IntPtr roi, int capacity,
            double[]? boxes, byte[]? text, out int outCount);

        /// <summary>释放二维码识别全局资源 (幂等)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_qr_release();

        // ==================== 形状模板匹配 ====================

        /// <summary>创建形状模板 (对标 create_shape_model)。</summary>
        /// <param name="tmpl">模板图像 (byte 8UC1/8UC3)。</param>
        /// <param name="roi">模板区域句柄, IntPtr.Zero=整图; 多连通域取包围盒并集。</param>
        /// <param name="numLevels">金字塔层数, 0=自动。</param>
        /// <param name="angleStart">起始角 (弧度)。</param>
        /// <param name="angleExtent">角度范围 (弧度; 0=单角度)。</param>
        /// <param name="angleStep">粗层角度步长 (弧度; 0=自动 6°)。</param>
        /// <param name="optimization">'none' | 'auto' | 'point_reduction_low' | 'point_reduction_medium' | 'point_reduction_high'。</param>
        /// <param name="metric">仅支持 'use_polarity'。</param>
        /// <param name="minContrast">边缘梯度门限 (&lt;=0 用默认 40)。</param>
        /// <param name="outModel">输出模板句柄, 需 VisionDiscover_AI_free_shape_model。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_crt_shape_model(
            IntPtr tmpl, IntPtr roi, int numLevels,
            double angleStart, double angleExtent, double angleStep,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string? optimization,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string? metric,
            int minContrast, out IntPtr outModel);

        /// <summary>形状模板匹配 (对标 find_shape_model)。</summary>
        /// <param name="img">搜索图像 (byte 8UC1/8UC3)。</param>
        /// <param name="roi">搜索区域句柄, IntPtr.Zero=全图。</param>
        /// <param name="model">模板句柄。</param>
        /// <param name="angleStart">搜索起始角 (弧度); double.NaN=用建模参数。</param>
        /// <param name="angleExtent">搜索角范围 (弧度); double.NaN=用建模参数。</param>
        /// <param name="minScore">最低分数 [0,1]。</param>
        /// <param name="numMatches">最多返回个数 (&gt;=1)。</param>
        /// <param name="maxOverlap">允许重叠比例 [0,1)。</param>
        /// <param name="subPixel">'none' | 'interpolation' | 'least_squares'。</param>
        /// <param name="numLevels">使用金字塔层数, 0=全部。</param>
        /// <param name="greediness">贪婪度 [0,1]。</param>
        /// <param name="capacity">输出数组容量; 0=仅查询个数。</param>
        /// <param name="rows">输出模板中心行坐标。</param>
        /// <param name="cols">输出模板中心列坐标。</param>
        /// <param name="angles">输出角度 (弧度)。</param>
        /// <param name="scores">输出分数, 按降序。</param>
        /// <param name="outCount">实际匹配数。</param>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_find_shape_model(
            IntPtr img, IntPtr roi, IntPtr model,
            double angleStart, double angleExtent, double minScore,
            int numMatches, double maxOverlap,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string subPixel,
            int numLevels, double greediness, int capacity,
            double[]? rows, double[]? cols, double[]? angles, double[]? scores,
            out int outCount);

        /// <summary>释放形状模板 (幂等, IntPtr.Zero 返回 Ok)。</summary>
        [DllImport(Dll, CallingConvention = Cdecl, ExactSpelling = true)]
        public static extern VisionDiscover_AIStatus VisionDiscover_AI_free_shape_model(IntPtr model);
    }

    /// <summary>算子调用失败时由 <see cref="VisionDiscover_AI_Api.Check"/> 抛出的异常。</summary>
    public sealed class VisionDiscover_AIException : Exception
    {
        public VisionDiscover_AIException(VisionDiscover_AIStatus status, string message) : base(message) => Status = status;

        /// <summary>失败状态码。</summary>
        public VisionDiscover_AIStatus Status { get; }
    }

    /// <summary>调用辅助: 把返回码转成异常。</summary>
    public static class VisionDiscover_AI_Api
    {
        /// <summary>返回码非 Ok 时抛出 <see cref="VisionDiscover_AIException"/>, 错误文本取自 VisionDiscover_AI_get_err()。</summary>
        public static void Check(VisionDiscover_AIStatus status)
        {
            if (status == VisionDiscover_AIStatus.Ok) return;
            string message = VisionDiscover_AI.GetLastError();
            if (string.IsNullOrEmpty(message)) message = $"VisionDiscover_AI 调用失败: {status}";
            throw new VisionDiscover_AIException(status, message);
        }

        /// <summary>库版本字符串。</summary>
        public static string Version() => VisionDiscover_AI.GetVersion();
    }
}
