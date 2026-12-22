// ============================================================================
//  Program.cs — VisionDiscover_AI C# 调用示例
// ============================================================================
//  演示:
//    1. 用 VisionDiscover_AI 读图 -> 转灰度 -> 阈值 -> 连通域 -> 面积/质心/外接矩形;
//    2. 句柄用 try/finally 配对释放 (或自行封装 SafeHandle);
//    3. 可选传入模板图, 演示形状模板创建与匹配;
//    4. VisionDiscover_AI_Api.Check 把返回码转 VisionDiscover_AIException, 统一错误处理。
//
//  运行前:
//    把 VisionDiscover_AI.dll、opencv_world4120.dll 以及 OCR 运行库放到
//    程序输出目录或 PATH 中 (见仓库 README "部署")。
//
//  用法:
//    VisionDiscover_AI_Demo <图像路径> [模板路径]
// ============================================================================

using System;
using System.Text;
using VisionDiscover_AI;

namespace VisionDiscover_AI.Demo
{
    internal static class Program
    {
        private static int Main(string[] args)
        {
            if (args.Length < 1)
            {
                Console.WriteLine("用法: VisionDiscover_AI_Demo <图像路径> [模板路径]");
                return 2;
            }

            IntPtr img = IntPtr.Zero;
            IntPtr gray = IntPtr.Zero;
            IntPtr region = IntPtr.Zero;
            IntPtr blobs = IntPtr.Zero;

            try
            {
                Console.WriteLine($"VisionDiscover_AI 版本: {VisionDiscover_AI_Api.Version()}");

                // ---- 1. 读图 ----
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_rd_img(args[0], out img));
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_get_img_size(img, out int width, out int height));

                var typeBuf = new byte[32];
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_get_img_type(img, typeBuf, typeBuf.Length));
                string type = Encoding.UTF8.GetString(typeBuf).TrimEnd('\0');
                Console.WriteLine($"图像: {width} x {height}, 类型 {type}");

                // ---- 2. 彩色转灰度; 已是灰度则沿用原图 ----
                IntPtr work = img;
                if (VisionDiscover_AI.VisionDiscover_AI_img_rgb2gray(img, out gray) == VisionDiscover_AIStatus.Ok)
                {
                    work = gray;
                }
                else
                {
                    VisionDiscover_AI.VisionDiscover_AI_clr_err(); // 灰度图转灰度会失败, 清掉错误状态
                }

                // ---- 3. 阈值分割 + 连通域 ----
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_img_thr_range(work, 100, 255, out region));
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_reg_ext_conn(region, out blobs));

                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_reg_obj_cnt(blobs, out int count));
                Console.WriteLine($"连通域个数: {count}");

                if (count > 0)
                {
                    var areas = new double[count];
                    var rows = new double[count];
                    var cols = new double[count];
                    VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_reg_cal_ac(blobs, areas, rows, cols, count, out count));

                    for (int i = 0; i < count; i++)
                    {
                        Console.WriteLine($"  #{i} 面积={areas[i]:F1} 质心=({rows[i]:F2}, {cols[i]:F2})");
                    }

                    // ---- 4. 外接矩形 ----
                    var r1 = new double[count];
                    var c1 = new double[count];
                    var r2 = new double[count];
                    var c2 = new double[count];
                    VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_reg_rect1(blobs, r1, c1, r2, c2, count, out count));
                    for (int i = 0; i < count; i++)
                    {
                        Console.WriteLine($"  外接矩形 #{i}: ({r1[i]:F0},{c1[i]:F0})-({r2[i]:F0},{c2[i]:F0})");
                    }
                }

                // ---- 5. 可选: 形状模板匹配 ----
                if (args.Length >= 2)
                {
                    RunShapeMatch(img, args[1]);
                }
            }
            catch (VisionDiscover_AIException ex)
            {
                Console.Error.WriteLine($"VisionDiscover_AI 错误 {(int)ex.Status}: {ex.Message}");
                return 1;
            }
            finally
            {
                if (blobs != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_reg_free(blobs);
                if (region != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_reg_free(region);
                if (gray != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_img_free(gray);
                if (img != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_img_free(img);
            }

            return 0;
        }

        /// <summary>形状模板匹配示例: 模板图整图建模, 在目标图中搜索最佳匹配。</summary>
        private static void RunShapeMatch(IntPtr searchImage, string templatePath)
        {
            IntPtr template = IntPtr.Zero;
            IntPtr model = IntPtr.Zero;

            try
            {
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_rd_img(templatePath, out template));

                // 建模: 全角度范围 (-180°..180°), 6° 步长, 自动优化
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_crt_shape_model(
                    template, IntPtr.Zero, 0,
                    -Math.PI, 2.0 * Math.PI, 6.0 * Math.PI / 180.0,
                    "auto", "use_polarity", 40, out model));

                // 先查询匹配个数 (capacity=0), 再分配输出数组
                VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_find_shape_model(
                    searchImage, IntPtr.Zero, model,
                    double.NaN, double.NaN, 0.6, 1, 0.3,
                    "interpolation", 0, 0.9, 0,
                    null, null, null, null, out int n));

                Console.WriteLine($"形状匹配命中: {n}");
                if (n > 0)
                {
                    var rows = new double[n];
                    var cols = new double[n];
                    var angles = new double[n];
                    var scores = new double[n];
                    VisionDiscover_AI_Api.Check(VisionDiscover_AI.VisionDiscover_AI_find_shape_model(
                        searchImage, IntPtr.Zero, model,
                        double.NaN, double.NaN, 0.6, n, 0.3,
                        "interpolation", 0, 0.9, n,
                        rows, cols, angles, scores, out n));

                    for (int i = 0; i < n; i++)
                    {
                        Console.WriteLine(
                            $"  #{i} 中心=({rows[i]:F2}, {cols[i]:F2}) " +
                            $"角度={angles[i] * 180.0 / Math.PI:F2}° 分数={scores[i]:F4}");
                    }
                }
            }
            finally
            {
                if (model != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_free_shape_model(model);
                if (template != IntPtr.Zero) VisionDiscover_AI.VisionDiscover_AI_img_free(template);
            }
        }
    }
}
