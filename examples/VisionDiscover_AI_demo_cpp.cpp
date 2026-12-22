/*
 * VisionDiscover_AI_demo_cpp.cpp — VisionDiscover_AI C++ 封装库调用示例
 *
 * 演示 VisionDiscover_AI.hpp:
 *   - RAII 句柄, 无需手工 free;
 *   - 失败抛 VisionDiscover_AI::Error (含状态码与错误文本);
 *   - 元组输出直接返回 std::vector, 内部完成 capacity 两段式查询。
 *
 * 编译 (MSVC):
 *   cl /nologo /O2 /EHsc /std:c++17 VisionDiscover_AI_demo_cpp.cpp /I ..\include /link ..\build\Release\VisionDiscover_AI.lib
 * 运行:
 *   VisionDiscover_AI_demo_cpp.exe <图像路径>
 */
#include "VisionDiscover_AI.hpp"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: VisionDiscover_AI_demo_cpp <图像路径>\n");
        return 2;
    }

    try {
        std::printf("VisionDiscover_AI 版本: %s\n", VisionDiscover_AI::version().c_str());

        VisionDiscover_AI::Image img = VisionDiscover_AI::Image::read(argv[1]);
        std::printf("图像: %d x %d, 类型 %s\n",
                    img.width(), img.height(), img.type().c_str());

        /* 彩色图尝试转灰度; 已是灰度则沿用原图 */
        VisionDiscover_AI::Image gray;
        try {
            gray = img.toGray();
        } catch (const VisionDiscover_AI::Error&) {
            VisionDiscover_AI::clearError();
        }
        const VisionDiscover_AI::Image& work = gray.empty() ? img : gray;

        /* 阈值 + 连通域; Region/Image 全部自动释放 */
        VisionDiscover_AI::Region blobs = work.threshold(100.0, 255.0).connected();
        std::printf("连通域个数: %d\n", blobs.count());

        const std::vector<VisionDiscover_AI::AreaCenter> stats = blobs.areaCenter();
        for (std::size_t i = 0; i < stats.size(); ++i) {
            std::printf("  #%zu 面积=%.1f 质心=(%.2f, %.2f)\n",
                        i, stats[i].area, stats[i].row, stats[i].col);
        }

        /* 按面积筛选, 取最大外接矩形 */
        const VisionDiscover_AI::Region large = blobs.filter("area", 500.0, 1.0e12);
        const std::vector<VisionDiscover_AI::Rect1> boxes = large.boundingRects();
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            std::printf("  外接矩形 #%zu: (%g,%g)-(%g,%g)\n",
                        i, boxes[i].row1, boxes[i].col1, boxes[i].row2, boxes[i].col2);
        }

        /* 几何计算 */
        const double d = VisionDiscover_AI::distancePointPoint(0.0, 0.0, 3.0, 4.0);
        std::printf("示例点距: %.3f\n", d);
    } catch (const VisionDiscover_AI::Error& e) {
        std::fprintf(stderr, "VisionDiscover_AI 错误 %d: %s\n", e.code(), e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "标准异常: %s\n", e.what());
        return 1;
    }
    return 0;
}
