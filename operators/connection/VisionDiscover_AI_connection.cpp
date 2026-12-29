/*
 * VisionDiscover_AI_reg_ext_conn.cpp — 连通域拆分与对象管理
 * (对齐 Halcon connection / count_obj / select_obj; 8 邻域)
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_ext_conn(VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            /* 性能: 只在非零包围盒内做连通域标记 (框外全零不影响连通关系与标签顺序),
             * 坐标加回包围盒偏移; 小尺寸组件用直接循环提取掩码, 避免逐组件 compare 调度开销 */
            const cv::Rect mbb = cv::boundingRect(it.mask);
            if (mbb.width == 0) continue;
            const cv::Mat sub = it.mask(mbb);
            cv::Mat labels, stats, centroids;
            const int n = cv::connectedComponentsWithStats(sub, labels, stats, centroids, 8, CV_32S);
            const int r_off = it.r0 + mbb.y, c_off = it.c0 + mbb.x;
            const int base = static_cast<int>(res->items.size());
            const int cnt = n - 1;
            if (cnt <= 0) continue;
            res->items.resize(base + cnt);
            /* 性能: 逐组件并行提取掩码 (每个组件独立分配/写入, 输出顺序与标签顺序一致) */
            cv::parallel_for_(cv::Range(0, cnt), [&](const cv::Range& rg) {
                for (int k = rg.start; k < rg.end; ++k) {
                    const int lb = k + 1;
                    const int x = stats.at<int>(lb, cv::CC_STAT_LEFT);
                    const int y = stats.at<int>(lb, cv::CC_STAT_TOP);
                    const int w = stats.at<int>(lb, cv::CC_STAT_WIDTH);
                    const int h = stats.at<int>(lb, cv::CC_STAT_HEIGHT);
                    VISIONDISCOVER_AI_RegionItem& item = res->items[base + k];
                    item.r0 = r_off + y;
                    item.c0 = c_off + x;
                    item.mask.create(h, w, CV_8UC1);
                    if (w * h <= 1024) {
                        for (int r = 0; r < h; ++r) {
                            const int* lp = labels.ptr<int>(y + r) + x;
                            uchar* mp = item.mask.ptr<uchar>(r);
                            for (int c = 0; c < w; ++c) mp[c] = (lp[c] == lb) ? 255 : 0;
                        }
                    } else {
                        cv::compare(labels(cv::Rect(x, y, w, h)), lb, item.mask, cv::CMP_EQ);
                    }
                }
            });
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_obj_cnt(VISIONDISCOVER_AI_REG region, int* count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(count);
    *count = static_cast<int>(region->items.size());
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_obj_sel(VISIONDISCOVER_AI_REG region, int index, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(index >= 0 && index < static_cast<int>(region->items.size()),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_reg_obj_sel 索引越界");
    try {
        *out = new VISIONDISCOVER_AI_Region_{ { region->items[index] } };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
