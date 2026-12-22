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
            cv::Mat labels, stats, centroids;
            const int n = cv::connectedComponentsWithStats(it.mask, labels, stats, centroids, 8, CV_32S);
            /* label 0 为背景, 跳过 */
            for (int lb = 1; lb < n; ++lb) {
                const int x = stats.at<int>(lb, cv::CC_STAT_LEFT);
                const int y = stats.at<int>(lb, cv::CC_STAT_TOP);
                const int w = stats.at<int>(lb, cv::CC_STAT_WIDTH);
                const int h = stats.at<int>(lb, cv::CC_STAT_HEIGHT);
                if (stats.at<int>(lb, cv::CC_STAT_AREA) <= 0) continue;
                VISIONDISCOVER_AI_RegionItem item;
                item.r0 = it.r0 + y;
                item.c0 = it.c0 + x;
                /* 性能: 组件 bbox 内一次性 compare 提取掩码 (替代逐行 compare+拷贝) */
                cv::compare(labels(cv::Rect(x, y, w, h)), lb, item.mask, cv::CMP_EQ);
                res->items.push_back(std::move(item));
            }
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
