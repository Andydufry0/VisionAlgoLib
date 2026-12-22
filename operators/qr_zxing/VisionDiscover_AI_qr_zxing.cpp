/*
 * VisionDiscover_AI_qr_zxing.cpp — 二维码识别算子 (ZXing-C++ 封装)
 *
 * 对标 Halcon 数据码算子链:
 *   create_data_code_2d_model('QR Code') -> find_data_code_2d(Image : SymbolXLDs :
 *   DataCodeHandle : ResultHandles, DecodedDataStrings) -> clear_data_code_2d_model
 * C ABI 精简为 VisionDiscover_AI_img_qr + VisionDiscover_AI_qr_release(幂等)。
 *
 * 规范对齐:
 *   - 导出接口经 try/VISIONDISCOVER_AI_CATCH_ALL 捕获, C++ 异常不外抛到 C 层;
 *   - capacity=0 查询模式; capacity>0 全部输出指针非空校验, 容量不足返回 CAPACITY_TOO_SMALL;
 *   - 输出缓冲区全部调用方分配, 库不向外返回 malloc/new 指针;
 *   - 全局解码入口 std::mutex 互斥, 多线程调用安全;
 *   - 不参与 check_compat_full golden 哈希校验 (独立 test_qr.cpp);
 *   - 未链接 ZXing-C++ 时以桩实现编译, SDK 其余算子不受影响。
 *
 * 坐标约定: 每个二维码输出 4 角点【col,row】×4, 顺时针 左上→右上→右下→左下,
 * 与 OCR 算子一致 (Halcon 通用为 (row,col), 换算见 VisionDiscover_AI.h 注释)。
 */
#include "VisionDiscover_AI_core.h"

#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <mutex>

#ifdef VISIONDISCOVER_AI_HAVE_ZXING
#include "ReadBarcode.h"
#include "ImageView.h"
#endif

namespace {

/* 全局互斥: 串行化解码临界区 (与 OCR predictor 的全局互斥约束保持一致) */
std::mutex& qr_mutex() {
    static std::mutex m;
    return m;
}

struct QrItem {
    std::vector<cv::Point2f> pts; /* 4 角点, 原图绝对坐标 (x=col, y=row) */
    std::string text;
};

#ifdef VISIONDISCOVER_AI_HAVE_ZXING

/* 环境变量开关 (现场调参): VISIONDISCOVER_AI_QR_TRY_HARDER / VISIONDISCOVER_AI_QR_TRY_INVERT / VISIONDISCOVER_AI_QR_DOWNSCALE */
bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T';
}

/* 单个区域解码: gray/BGR 直接喂给 ZXing, 结果角点加区域偏移。
 * 大图两阶段策略: 先按 prescale 降采样快速定位, 未命中再回退全分辨率 (保证小码不漏检)。 */
void decode_region(const cv::Mat& src, int offX, int offY, std::vector<QrItem>& out) {
    if (src.empty()) return;
    ZXing::ReaderOptions opts;
    opts.setFormats(ZXing::BarcodeFormat::QRCode); /* 仅二维码, 避免其他码制扫描开销 */
    opts.setTryHarder(env_flag("VISIONDISCOVER_AI_QR_TRY_HARDER", false)); /* 工业图质稳定默认关闭, 弱图可开 */
    opts.setTryRotate(true);                       /* 支持 90/180/270 旋转 */
    opts.setTryInvert(env_flag("VISIONDISCOVER_AI_QR_TRY_INVERT", false)); /* 反色码 (浅码深底) 可开 */
    opts.setTryDownscale(env_flag("VISIONDISCOVER_AI_QR_DOWNSCALE", false)); /* 已自行按 prescale 降采样, 关闭内部二次降采样 */
    opts.setMaxNumberOfSymbols(16);

    auto scan = [&](const cv::Mat& m, double scale) {
        const bool mGray = (m.type() == CV_8UC1);
        ZXing::ImageView iv(m.data, m.cols, m.rows,
                            mGray ? ZXing::ImageFormat::Lum : ZXing::ImageFormat::BGR,
                            int(m.step));
        const ZXing::Barcodes results = ZXing::ReadBarcodes(iv, opts);
        for (const auto& r : results) {
            if (!r.isValid() || r.text().empty()) continue;
            const ZXing::Position& p = r.position();
            const ZXing::PointI q[4] = {p.topLeft(), p.topRight(), p.bottomRight(), p.bottomLeft()};
            QrItem item;
            item.pts.reserve(4);
            for (int k = 0; k < 4; ++k) {
                item.pts.emplace_back(float(q[k].x * scale + offX), float(q[k].y * scale + offY));
            }
            item.text = r.text();
            out.push_back(std::move(item));
        }
    };

    cv::Mat base = src;
    cv::Mat grayBuf;
    if (env_flag("VISIONDISCOVER_AI_QR_GRAY", false) && src.channels() == 3) {
        cv::cvtColor(src, grayBuf, cv::COLOR_BGR2GRAY); /* 统一走 Lum, 减少 ZXing 内部转换 */
        base = grayBuf;
    }

    /* 降采样因子: 环境变量优先; 默认按面积自动 (>1.2MP 用 2x) */
    int prescale = 1;
    if (const char* ps = std::getenv("VISIONDISCOVER_AI_QR_PRESCALE")) {
        prescale = std::atoi(ps);
    } else if (int64_t(base.cols) * base.rows > 1200000) {
        prescale = 2;
    }
    if (prescale > 1) {
        cv::Mat small;
        cv::resize(base, small, cv::Size(base.cols / prescale, base.rows / prescale),
                   0, 0, cv::INTER_AREA);
        scan(small, double(prescale));
    }
    if (out.empty()) scan(base, 1.0); /* 大图未命中 → 全分辨率兜底 */
}

#endif /* VISIONDISCOVER_AI_HAVE_ZXING */

} /* namespace */

/* ============================ 对外导出接口 ============================ */

/* 释放全局资源 (对标 Halcon clear_data_code_2d_model; 幂等) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_qr_release() {
    try {
        std::lock_guard<std::mutex> lk(qr_mutex());
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

/* 二维码识别 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_qr(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, int capacity,
                         double* out_boxes, char* out_text, int* out_count) {
    try {
        /* 1) 参数/指针校验先于依赖库状态检查 (NULL 负向用例不依赖 ZXing 是否启用) */
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
        VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "输入图像为空");
        VISIONDISCOVER_AI_REQUIRE(img->mat.type() == CV_8UC1 || img->mat.type() == CV_8UC3,
                     VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "二维码识别仅支持 byte 8UC1 灰度 / 8UC3 彩色(BGR) 图像");
        VISIONDISCOVER_AI_REQUIRE(capacity >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "capacity 不能为负");
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
        const bool query = (capacity == 0);
        if (!query) {
            VISIONDISCOVER_AI_REQUIRE(out_boxes != nullptr && out_text != nullptr,
                         VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 out_boxes/out_text 存在 NULL");
        }

#ifdef VISIONDISCOVER_AI_HAVE_ZXING
        /* 2) ROI 多连通域: 逐连通域包围盒裁剪解码 (空元组 -> 0 条结果, 不作为错误) */
        std::vector<QrItem> items;
        {
            std::lock_guard<std::mutex> lk(qr_mutex());
            if (roi == nullptr) {
                decode_region(img->mat, 0, 0, items);
            } else {
                for (const VISIONDISCOVER_AI_RegionItem& it : roi->items) {
                    if (it.mask.empty()) continue;
                    int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
                    if (!dd::region_item_bbox(it, r1, c1, r2, c2)) continue;
                    const cv::Rect box(c1, r1, c2 - c1 + 1, r2 - r1 + 1);
                    const cv::Rect safe = box & cv::Rect(0, 0, img->mat.cols, img->mat.rows);
                    if (safe.width <= 0 || safe.height <= 0) continue;
                    decode_region(img->mat(safe), safe.x, safe.y, items);
                }
            }
        }

        /* 3) 输出顺序稳定化: 按行优先 (y, x) 排序 */
        std::sort(items.begin(), items.end(), [](const QrItem& a, const QrItem& b) {
            if (a.pts[0].y != b.pts[0].y) return a.pts[0].y < b.pts[0].y;
            return a.pts[0].x < b.pts[0].x;
        });

        /* 4) 回填调用方缓冲区 (固定步长协议, 库不向外返回内存) */
        const int n = int(items.size());
        if (query) { *out_count = n; return VISIONDISCOVER_AI_OK; }
        VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL,
                     "输出缓冲区容量不足, 先以 capacity=0 查询 out_count");
        for (int i = 0; i < n; ++i) {
            double* box = out_boxes + size_t(i) * 8;
            for (int k = 0; k < 4; ++k) {
                box[2 * k + 0] = items[i].pts[k].x; /* Col (x) 在前 */
                box[2 * k + 1] = items[i].pts[k].y; /* Row (y) 在后 */
            }
            char* t = out_text + size_t(i) * VISIONDISCOVER_AI_QR_TEXT_MAX;
            const size_t len = std::min(items[i].text.size(), size_t(VISIONDISCOVER_AI_QR_TEXT_MAX - 1));
            std::memcpy(t, items[i].text.data(), len);
            t[len] = '\0';
        }
        *out_count = n;
        return VISIONDISCOVER_AI_OK;
#else
        (void)roi;
        (void)out_boxes;
        (void)out_text;
        (void)query;
        return dd::set_error(VISIONDISCOVER_AI_ERR_QR_NOT_AVAILABLE,
                             "构建未启用 ZXing-C++ (third_party/zxing-cpp 缺失), 二维码算子为桩实现");
#endif
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
