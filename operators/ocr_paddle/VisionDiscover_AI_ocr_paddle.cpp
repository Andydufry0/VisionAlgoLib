/*
 * VisionDiscover_AI_ocr_paddle.cpp — Paddle-OCR C++ 推理封装
 *
 * 规范对齐 (严格遵循项目既有约定):
 *   - 全部导出接口经 try/VISIONDISCOVER_AI_CATCH_ALL 捕获, C++ 异常不外抛到 C 层;
 *   - 输出内存全部由调用方分配 (固定步长协议), 库不向外返回 malloc/new 指针;
 *   - 参数校验使用 VISIONDISCOVER_AI_REQUIRE / VISIONDISCOVER_AI_REQUIRE_NOT_NULL + dd::set_error (thread_local 错误);
 *   - 全局单例 predictor 由 std::mutex 互斥保护 (推理为串行临界区), 多线程调用安全;
 *   - CPU 线程数按硬件自动探测并限制上限 (面向低配工控机), 见 choose_threads;
 *   - 本文件不参与 check_compat_full golden 哈希校验 (AI 推理输出非逐位确定性), 独立测试程序 test_ocr.cpp。
 *
 * 模型约定 (PaddleOCR 官方 C++ 导出模型):
 *   det: <dir>/inference.pdmodel + inference.pdiparams          (DBNet, 输入 "x" NCHW RGB 归一化)
 *   rec: <dir>/inference.pdmodel + inference.pdiparams + dict.txt (CRNN/SVTR, CTC blank = index 0,
 *        类别表 = [blank] + dict + [space]; 量化模型 (含 fake_quantize 节点) 自动启用 oneDNN INT8)
 * 仅封装 C++ 版 Paddle Inference 推理库, 禁止使用 Python 版 PaddleOCR。
 */
#include "VisionDiscover_AI_core.h"
#include "VisionDiscover_AI_ocr_paddle.h"

#include <mutex>
#include <memory>
#include <thread>
#include <cstdlib>
#include <unordered_set>
#include <fstream>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <cmath>

#ifdef VISIONDISCOVER_AI_HAVE_PADDLE
/* Paddle Inference 3.x C++ API (paddle_infer 命名空间, 官方推荐入口):
 *   paddle_infer::Config + paddle_infer::CreatePredictor -> shared_ptr<Predictor>
 *   Predictor: GetInputHandle/GetOutputHandle (zero-copy Tensor) + Run() */
#include "paddle_inference_api.h"
#endif

namespace {

/* ---------- 全局单例后端 (全部入口经 std::mutex 互斥) ---------- */
struct OcrBackend {
    std::mutex mtx;
    bool loaded = false;
#ifdef VISIONDISCOVER_AI_HAVE_PADDLE
    std::shared_ptr<paddle_infer::Predictor> det;  /* DBNet 文本检测 */
    std::shared_ptr<paddle_infer::Predictor> rec;  /* CRNN/SVTR 文本识别 */
    std::vector<std::string> dict;                 /* 字符表: 字典行 + 空格; CTC blank = dict.size() */
#endif
};
OcrBackend& backend() { static OcrBackend b; return b; }

#ifdef VISIONDISCOVER_AI_HAVE_PADDLE

/* det 超参 (PaddleOCR 官方默认: limit_type=max, unclip_ratio=2.0) */
constexpr int   kDetMaxSideLen  = 960;
constexpr float kDetDbThresh    = 0.3f;
constexpr float kDetBoxThresh   = 0.6f;
constexpr float kDetUnclipRatio = 2.0f;
/* rec 超参 (官方: img_h=48, img_w<=320, use_space_char=True, 归一化 (v/255-0.5)/0.5, RGB 通道序) */
constexpr int   kRecImgH = 48;
constexpr int   kRecImgW = 320;
constexpr float kRecMean  = 127.5f;
constexpr float kRecScale = 2.0f / 255.0f;
/* ROI 处理超参 (大量小块连通域场景优化):
 * 小块 ROI (最长边 <= kRoiBatchMaxSide) 语义 = 文字所在位置 (Halcon text_ocr region 语义),
 * 跳过 det 直接批量 rec, 输出框取 ROI 包围盒四点; 大 ROI / 全图走 det+rec 完整流程 */
constexpr int   kRoiBatchMaxSide = 128;  /* 小块 ROI 判定阈值 */
constexpr int   kSingleLineMaxSide = 320; /* 整图单行裁剪判定: 最长边上限 (rec 上限宽) */
constexpr int   kSingleLineMaxH = 64;    /* 整图单行裁剪判定: 高度上限 */
constexpr int   kRecBatchSize    = 16;   /* rec 批大小 (官方 rec_batch_num 量级, CPU 实测 16 优于 8) */
constexpr int   kRecBatchWidthTol = 32;  /* 同批宽度差容忍 (限制填充浪费) */
/* det/rec 共用 ImageNet 归一化 (det 官方口径): (v - mean) * scale, mean/scale 先乘 255 */
constexpr float kMean[3]  = { 0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f };
constexpr float kScale[3] = { 1.0f / (0.229f * 255.0f), 1.0f / (0.224f * 255.0f), 1.0f / (0.225f * 255.0f) };

bool file_readable(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

/* 单调毫秒时钟 (内部耗时分解用) */
double now_mono_ms() {
    using clk = std::chrono::steady_clock;
    static const clk::time_point t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

/* 模型目录 -> (pdmodel, pdiparams); 兼容 inference.* / model.* 两种命名 */
bool find_model_files(const std::string& dir, std::string& model_file, std::string& params_file, std::string& err) {
    const char* mk[] = { "inference.pdmodel", "model.pdmodel" };
    const char* pk[] = { "inference.pdiparams", "params.pdiparams" };
    std::string m, p;
    for (const char* n : mk) { const std::string c = dir + "/" + n; if (file_readable(c)) { m = c; break; } }
    for (const char* n : pk) { const std::string c = dir + "/" + n; if (file_readable(c)) { p = c; break; } }
    if (m.empty() || p.empty()) { err = "模型目录缺少 inference.pdmodel/inference.pdiparams: " + dir; return false; }
    model_file = m;
    params_file = p;
    return true;
}

/* 检测模型是否含量化算子 (PaddleSlim 量化导出的 pdmodel 含 fake_quantize 节点)。
 * 量化模型必须显式 EnableMkldnnInt8 才会走 oneDNN INT8 内核 (否则仍以 fp32 计算);
 * fp32 模型误开 INT8 反而变慢, 故按模型内容自动判定。 */
bool model_has_quant_ops(const std::string& model_file) {
    std::ifstream f(model_file, std::ios::binary);
    if (!f.good()) return false;
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return buf.find("fake_quantize") != std::string::npos
        || buf.find("quantize_linear") != std::string::npos
        || buf.find("dequantize_linear") != std::string::npos;
}

/* 加载识别字典 (UTF-8); use_space_char=True: 空格置于末位索引, CTC blank 紧随其后 */
bool load_dict(const std::string& dir, std::vector<std::string>& dict, std::string& err) {
    const std::string p = dir + "/dict.txt";
    std::ifstream f(p, std::ios::binary);
    if (!f.good()) { err = "识别模型目录缺少字典 dict.txt (如 ppocr_keys_v1.txt): " + dir; return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        dict.push_back(line);
    }
    if (dict.empty()) { err = "字典为空: " + p; return false; }
    dict.push_back(" ");
    return true;
}

/* ---------- 可移植线程策略 (面向低配工控机, 不绑定本机核数) ----------
 * 工控机常见 2~4 核, 且上位机业务线程需要余量, 单次推理不能吃满全部核心 (否则宿主卡死):
 *   det (大图卷积, 并行收益高): min(4, 核数/2), 至少 1  → 4 核=2, 8 核以上=4
 *   rec (单行/小批量, 线程同步开销大于收益): 固定 1     → 实测 1 线程优于 2/4/8/16
 * 覆盖: VISIONDISCOVER_AI_OCR_DET_THREADS / VISIONDISCOVER_AI_OCR_REC_THREADS (统一覆盖用 VISIONDISCOVER_AI_OCR_THREADS),
 *       取值自动钳制到 [1, min(8, 物理核数)], 遵守全局 MaxDop=8 且防止超订。
 * 默认总线程 <= 5, 4 核工控机为 det 2 + rec 1。 */
int choose_threads(bool is_rec) {
    const unsigned hw = std::thread::hardware_concurrency();
    const int cores = (hw == 0) ? 2 : static_cast<int>(hw); /* 探测失败按 2 核保守处理 */
    const int cap = std::min(8, std::max(1, cores));
    int nt = is_rec ? 1 : std::min(4, std::max(1, cores / 2));
    const char* shared = std::getenv("VISIONDISCOVER_AI_OCR_THREADS");
    const char* spec = std::getenv(is_rec ? "VISIONDISCOVER_AI_OCR_REC_THREADS" : "VISIONDISCOVER_AI_OCR_DET_THREADS");
    const char* env = spec ? spec : shared;
    if (env != nullptr) {
        const int v = std::atoi(env);
        if (v > 0) nt = std::min(v, cap);
    }
    return std::max(1, std::min(nt, cap));
}

std::shared_ptr<paddle_infer::Predictor> make_predictor(const std::string& dir, int use_gpu, bool is_rec,
                                                       std::string& err) {
    std::string m, p;
    if (!find_model_files(dir, m, p, err)) return nullptr;
    paddle_infer::Config cfg;
    cfg.SetModel(m, p); /* 官方 3.x API: SetModel(模型文件, 参数文件) */
    cfg.SwitchSpecifyInputNames(false);
    cfg.SetMkldnnCacheCapacity(10); /* 缓存多形状 MKLDNN primitive, 减少重复 priming */
    if (use_gpu) {
        cfg.EnableUseGpu(500, 0); /* 显存 500MB, 卡 0 */
    } else {
        cfg.DisableGpu();
        cfg.SetCpuMathLibraryNumThreads(choose_threads(is_rec));
        /* 量化模型: 必须显式开启 oneDNN INT8 才会走 INT8 内核, 否则仍按 fp32 计算
         * (官方 slim 量化 rec 实测 20ms -> 8ms)。仅对卷积开启: 末层 FC 量化会损失
         * CTC 空格类概率 (实测 "iPhone 15 Pro" -> "iPhone15Pro"), 卷积 INT8 兼顾速度与输出完整。
         * 环境变量: VISIONDISCOVER_AI_OCR_INT8=0/1 强制开关; VISIONDISCOVER_AI_OCR_INT8_OPS=conv2d,matmul 自定义范围。 */
        const bool quant_model = model_has_quant_ops(m);
        bool use_int8 = quant_model;
        if (const char* iv = std::getenv("VISIONDISCOVER_AI_OCR_INT8")) use_int8 = std::atoi(iv) != 0;
        if (is_rec && use_int8) {
            if (const char* ol = std::getenv("VISIONDISCOVER_AI_OCR_INT8_OPS")) {
                std::unordered_set<std::string> ops;
                std::string cur;
                for (const char* p = ol; ; ++p) {
                    if (*p == ',' || *p == '\0') { if (!cur.empty()) { ops.insert(cur); cur.clear(); } if (*p == '\0') break; }
                    else cur.push_back(*p);
                }
                cfg.EnableMkldnnInt8(ops);
            } else {
                cfg.EnableMkldnnInt8({ "conv2d" });
            }
        }
    }
    try {
        return paddle_infer::CreatePredictor(cfg);
    } catch (const std::exception& e) {
        err = std::string("创建 predictor 失败: ") + e.what();
        return nullptr;
    } catch (...) {
        err = "创建 predictor 未知异常";
        return nullptr;
    }
}

/* det 预处理 (官方 DetResizeForTest limit_type=max 口径): 最长边 > 960 才缩放, 边长 ceil 到 32 倍数 */
cv::Mat det_resize(const cv::Mat& bgr, float& ratio) {
    const int h = bgr.rows, w = bgr.cols;
    const int side = std::max(h, w);
    ratio = (side > kDetMaxSideLen) ? float(kDetMaxSideLen) / float(side) : 1.0f;
    const int rh = std::max(32, int(std::ceil(h * ratio / 32.0f)) * 32);
    const int rw = std::max(32, int(std::ceil(w * ratio / 32.0f)) * 32);
    cv::Mat out;
    if (rh != h || rw != w) cv::resize(bgr, out, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
    else                    out = bgr;
    return out;
}

/* det 推理: 输出 DB 概率图 [1,1,H,W] */
bool det_run(const std::shared_ptr<paddle_infer::Predictor>& det, const cv::Mat& bgr,
             float& ratio, cv::Mat& prob, std::string& err) {
    const double t0 = std::getenv("VISIONDISCOVER_AI_OCR_TIMING") ? now_mono_ms() : 0.0;
    const cv::Mat img = det_resize(bgr, ratio);
    const int rh = img.rows, rw = img.cols;
    /* NHWC -> NCHW + ImageNet 归一化 (逐行并行; 每像素运算独立, 与串行逐位一致) */
    std::vector<float> input(size_t(3) * rh * rw);
    const size_t plane = size_t(rh) * rw;
    cv::parallel_for_(cv::Range(0, rh), [&](const cv::Range& rg) {
        for (int r = rg.start; r < rg.end; ++r) {
            const uchar* p = img.ptr<uchar>(r);
            float* o0 = input.data() + size_t(r) * rw;
            float* o1 = o0 + plane;
            float* o2 = o1 + plane;
            for (int c = 0; c < rw; ++c) {
                const float b = p[c * 3 + 0], g = p[c * 3 + 1], rr = p[c * 3 + 2];
                o0[c] = (b - kMean[0]) * kScale[0];
                o1[c] = (g - kMean[1]) * kScale[1];
                o2[c] = (rr - kMean[2]) * kScale[2];
            }
        }
    });
    if (std::getenv("VISIONDISCOVER_AI_OCR_DEBUG")) {
        float imin = 1e9f, imax = -1e9f, isum = 0.0f;
        for (float v : input) { imin = std::min(imin, v); imax = std::max(imax, v); isum += v; }
        std::fprintf(stderr, "[ocr-dbg] det input stats: n=%d min=%.4f max=%.4f mean=%.4f (BGR)\n",
                     int(input.size()), imin, imax, isum / float(input.size()));
    }
    const auto in_names = det->GetInputNames();
    if (in_names.empty()) { err = "det 模型无输入张量"; return false; }
    auto in = det->GetInputHandle(in_names[0]);
    in->Reshape({ 1, 3, rh, rw });
    in->CopyFromCpu(input.data());
    try {
        if (!det->Run()) { err = "det 推理 Run 失败"; return false; }
    } catch (const std::exception& e) { err = std::string("det Run 异常: ") + e.what(); return false; }
    const auto out_names = det->GetOutputNames();
    if (out_names.empty()) { err = "det 模型无输出张量"; return false; }
    auto out = det->GetOutputHandle(out_names[0]);
    const auto shape = out->shape();
    if (shape.size() != 4 || shape[2] <= 0 || shape[3] <= 0) { err = "det 输出维度异常"; return false; }
    prob.create(int(shape[2]), int(shape[3]), CV_32FC1);
    out->CopyToCpu(prob.ptr<float>(0));
    if (t0 > 0.0) std::fprintf(stderr, "[ocr-time] det_run %.2fms (in=%dx%d)\n", now_mono_ms() - t0, rw, rh);
    if (std::getenv("VISIONDISCOVER_AI_OCR_DEBUG")) {
        double pmin = 0, pmax = 0, pmean = 0;
        cv::minMaxLoc(prob, &pmin, &pmax); pmean = cv::mean(prob)[0];
        std::fprintf(stderr, "[ocr-dbg] det in=%dx%d prob=%dx%d min=%.4f max=%.4f mean=%.4f\n",
                     rw, rh, prob.cols, prob.rows, pmin, pmax, pmean);
        const auto ons = det->GetOutputNames();
        for (const auto& nm : ons) std::fprintf(stderr, "[ocr-dbg] det out name=%s\n", nm.c_str());
        static int dumpIdx = 0;
        cv::imwrite("prob_dump_" + std::to_string(dumpIdx++) + ".png", prob * 255.0);
    }
    return true;
}

/* 文本框分数: 框区域内概率均值 (官方口径)
 * 性能: 仅分配框包围盒 ROI 掩膜, 不再为每个候选框分配整幅 prob 尺寸掩膜;
 * 多边形裁剪/掩膜非零像素集合与整幅掩膜完全一致。 */
float box_score(const cv::Mat& prob, const std::vector<cv::Point2f>& box) {
    std::vector<cv::Point> ip;
    ip.reserve(box.size());
    int x0 = prob.cols, y0 = prob.rows, x1 = -1, y1 = -1;
    for (const auto& p : box) {
        const int x = cvRound(p.x), y = cvRound(p.y);
        ip.emplace_back(x, y);
        x0 = std::min(x0, x); y0 = std::min(y0, y);
        x1 = std::max(x1, x); y1 = std::max(y1, y);
    }
    x0 = std::max(x0, 0); y0 = std::max(y0, 0);
    x1 = std::min(x1, prob.cols - 1); y1 = std::min(y1, prob.rows - 1);
    if (x1 < x0 || y1 < y0) return 0.0f;
    const cv::Rect roi(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    cv::Mat mask(roi.size(), CV_8UC1, cv::Scalar(0));
    for (auto& p : ip) { p.x -= x0; p.y -= y0; }
    cv::fillPoly(mask, std::vector<std::vector<cv::Point> >{ ip }, 255);
    return float(cv::mean(prob(roi), mask)[0]);
}

/* 角点排序: 左上→右上→右下→左下 (x±y 极值法, 对旋转矩形稳健) */
void order_corners(std::vector<cv::Point2f>& p) {
    int iTL = 0, iTR = 0, iBR = 0, iBL = 0;
    float sMin = 1e9f, sMax = -1e9f, dMin = 1e9f, dMax = -1e9f;
    for (int i = 0; i < 4; ++i) {
        const float s = p[i].x + p[i].y, d = p[i].x - p[i].y;
        if (s < sMin) { sMin = s; iTL = i; }
        if (s > sMax) { sMax = s; iBR = i; }
        if (d > dMax) { dMax = d; iTR = i; }
        if (d < dMin) { dMin = d; iBL = i; }
    }
    p = { p[iTL], p[iTR], p[iBR], p[iBL] };
}

/* DB 后处理: 阈值二值化 -> 轮廓 -> 分数过滤 -> 近似 unclip -> 映射回原图 */
std::vector<std::vector<cv::Point2f> > det_postprocess(const cv::Mat& prob, float ratio, const cv::Size& orig) {
    std::vector<std::vector<cv::Point2f> > boxes;
    cv::Mat u8;
    /* 性能: 单趟 compare 直接生成 0/255 二值图 (原 threshold+convertTo 两趟) */
    cv::compare(prob, kDetDbThresh, u8, cv::CMP_GT);
    std::vector<std::vector<cv::Point> > contours;
    cv::findContours(u8, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& c : contours) {
        if (int(c.size()) < 4) continue;
        const cv::RotatedRect rrect = cv::minAreaRect(c);
        const float area = float(rrect.size.area());
        if (area < 3.0f) continue;
        const double plen = cv::arcLength(c, true);
        if (plen < 1e-3) continue;
        std::vector<cv::Point2f> pts4;
        rrect.points(pts4);
        const float sc = box_score(prob, pts4);
        if (std::getenv("VISIONDISCOVER_AI_OCR_DEBUG"))
            std::fprintf(stderr, "[ocr-dbg] cand rect=(%.1f,%.1f %fx%f a=%.0f) score=%.4f\n",
                         rrect.center.x, rrect.center.y, rrect.size.width, rrect.size.height, area, sc);
        if (sc < kDetBoxThresh) continue;
        /* 近似 unclip: 旋转矩形沿长短轴各外扩 dist = area*unclip_ratio/perimeter
         * (官方使用 Clipper 多边形内缩; 旋转矩形外扩为确定性近似, 文档注明) */
        const float dist = float(area * kDetUnclipRatio / plen);
        const cv::RotatedRect ex(rrect.center,
                                 cv::Size2f(rrect.size.width + 2.0f * dist, rrect.size.height + 2.0f * dist),
                                 rrect.angle);
        std::vector<cv::Point2f> ex4;
        ex.points(ex4);
        order_corners(ex4);
        for (auto& q : ex4) {
            q.x /= ratio;
            q.y /= ratio;
            q.x = std::min(std::max(q.x, 0.0f), float(orig.width) - 1.0f);
            q.y = std::min(std::max(q.y, 0.0f), float(orig.height) - 1.0f);
        }
        boxes.push_back(std::move(ex4));
    }
    return boxes;
}

/* 按四角点透视裁剪文本行 (官方 get_rotate_crop_image 口径) */
cv::Mat crop_box(const cv::Mat& bgr, const std::vector<cv::Point2f>& p4) {
    const float w1 = float(cv::norm(p4[1] - p4[0])), w2 = float(cv::norm(p4[2] - p4[3]));
    const float h1 = float(cv::norm(p4[3] - p4[0])), h2 = float(cv::norm(p4[2] - p4[1]));
    const int cw = int(std::max(w1, w2) + 0.5f);
    const int ch = int(std::max(h1, h2) + 0.5f);
    if (cw < 1 || ch < 1) return cv::Mat();
    const std::vector<cv::Point2f> dst = { { 0.0f, 0.0f }, { float(cw), 0.0f },
                                           { float(cw), float(ch) }, { 0.0f, float(ch) } };
    cv::Mat M = cv::getPerspectiveTransform(p4, dst);
    cv::Mat crop;
    cv::warpPerspective(bgr, crop, M, cv::Size(cw, ch), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    /* 竖排文本行旋转为横排 (官方约定) */
    if (crop.rows > crop.cols * 1.5) cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
    return crop;
}

/* rec 预处理 (官方口径): 高度 48, 宽度按比例缩放不超过限宽, 右侧 0 填充 */
cv::Mat rec_resize_pad(const cv::Mat& crop, int wMax) {
    const int w = crop.cols, h = crop.rows;
    float ratio = float(kRecImgH) / float(h);
    int rw = int(std::floor(w * ratio + 0.5f));
    if (rw > wMax) { ratio = float(wMax) / float(w); rw = wMax; }
    int rh = int(std::floor(h * ratio + 0.5f));
    rh = std::max(1, std::min(rh, kRecImgH));
    cv::Mat rs;
    cv::resize(crop, rs, cv::Size(std::max(1, rw), rh), 0, 0, cv::INTER_LINEAR);
    cv::Mat pad(kRecImgH, wMax, CV_8UC3, cv::Scalar(0, 0, 0));
    rs.copyTo(pad(cv::Rect(0, 0, rs.cols, rs.rows)));
    return pad;
}

/* CTC 贪心解码单行: blank = dict.size() (类别数 = 字典行数+2, blank 为最后一类) */
void ctc_decode(const float* data, int64_t W, int64_t C, const std::vector<std::string>& dict,
                std::string& text, double& conf) {
    /* PaddleOCR 官方 CTCLabelDecode 约定: 类别表 = [blank] + dict + [space],
     * blank 固定在 index 0, space 在末位 (use_space_char=True) */
    const int n = int(dict.size());
    const int space = n + 1;
    double confsum = 0.0;
    int cnt = 0, last = -1;
    text.clear();
    for (int64_t t = 0; t < W; ++t) {
        const float* row = data + size_t(t) * size_t(C);
        int best = 0;
        float bv = row[0];
        for (int64_t c = 1; c < C; ++c) if (row[c] > bv) { bv = row[c]; best = int(c); }
        if (best != 0 && best != last) { /* index 0 = blank */
            if (best <= n) text += dict[best - 1];
            else if (best == space) text += " ";
            confsum += bv;
            ++cnt;
        }
        last = best;
    }
    /* 去首尾空格: rec-only 裁剪含边缘留白时 CTC 会在两端解出空格; 对齐 Halcon 返回纯文本 */
    const size_t b = text.find_first_not_of(' ');
    if (b == std::string::npos) { text.clear(); conf = 0.0; return; }
    const size_t e = text.find_last_not_of(' ');
    text = text.substr(b, e - b + 1);
    conf = cnt > 0 ? confsum / cnt : 0.0;
}

/* rec 推理输出解析: 兼容 [B,W,C] / [1,W,C] / [W,1,C] / [W,C] 布局, 解出 B 行 */
bool rec_decode_output(const paddle_infer::Tensor& out, int B, const std::vector<std::string>& dict,
                       std::vector<std::string>& texts, std::vector<double>& confs, std::string& err) {
    const auto sh = out.shape();
    if (sh.empty()) { err = "rec 输出维度异常"; return false; }
    int64_t B2 = 1, W = 0, C = 0;
    if (sh.size() == 4)      { B2 = sh[0]; W = sh[sh.size() - 2]; C = sh.back(); }
    else if (sh.size() == 3) { B2 = sh[0]; W = sh[1]; C = sh[2]; }
    else if (sh.size() == 2) { W = sh[0]; C = sh[1]; }
    else { err = "rec 输出维度异常"; return false; }
    if (W <= 0 || C < int(dict.size()) + 1) { err = "rec 输出类别数与字典不匹配"; return false; }
    if (B2 != B) { err = "rec 输出 batch 数与请求不符"; return false; }
    std::vector<float> data(size_t(B) * size_t(W) * size_t(C));
    out.CopyToCpu(data.data());
    texts.resize(B);
    confs.resize(B);
    const int64_t C1 = (sh.size() == 4 && sh[1] == 1) ? C : C; /* [B,1,W,C] 与 [B,W,C] 同布局展开 */
    /* 性能: 批内各行 CTC 解码并行 (各自写 texts[b]/confs[b], 无共享写) */
    cv::parallel_for_(cv::Range(0, B), [&](const cv::Range& rg) {
        for (int b = rg.start; b < rg.end; ++b)
            ctc_decode(data.data() + size_t(b) * size_t(W) * size_t(C), W, C1, dict, texts[b], confs[b]);
    });
    return true;
}

/* rec 批推理 (官方 sorted-batch 思路): 行 crop 按宽度排序分组 (批内宽度差 <= kRecBatchWidthTol,
 * 每批 <= kRecBatchSize), 组内 pad 到同宽合成 [B,3,48,W] 一次 Run */
bool rec_run_batch(const std::shared_ptr<paddle_infer::Predictor>& rec, const std::vector<std::string>& dict,
                   const std::vector<cv::Mat>& crops, std::vector<std::string>& texts,
                   std::vector<double>& confs, std::string& err) {
    const double t0 = std::getenv("VISIONDISCOVER_AI_OCR_TIMING") ? now_mono_ms() : 0.0;
    const int N = int(crops.size());
    texts.clear();
    confs.clear();
    if (N == 0) return true;
    texts.resize(N);
    confs.resize(N);
    /* 按有效宽度 (截断到 kRecImgW) 升序的索引序列: 宽行截断后同属 320 组, 避免按原始宽度各自成组 */
    std::vector<int> order(N);
    for (int i = 0; i < N; ++i) order[i] = i;
    auto effW = [&crops](int i) { return std::min(crops[i].cols, kRecImgW); };
    std::sort(order.begin(), order.end(), [&effW](int a, int b) { return effW(a) < effW(b); });
    const auto in_names = rec->GetInputNames();
    if (in_names.empty()) { err = "rec 模型无输入张量"; return false; }
    int gi = 0;
    while (gi < N) {
        /* 贪心分组: 有效宽度差不超过容忍值且不超过批大小 */
        int gj = gi + 1;
        const int wMax0 = effW(order[gi]);
        while (gj < N && gj - gi < kRecBatchSize && effW(order[gj]) <= wMax0 + kRecBatchWidthTol) ++gj;
        const int B = gj - gi;
        /* 批宽量化到 16 倍数: 稳定输入形状集合, 避免 MKLDNN 对每个新形状反复 priming (32 对齐多 8% 计算) */
        int wg = std::min(effW(order[gj - 1]), kRecImgW);
        wg = std::max(32, int(std::ceil(wg / 16.0)) * 16);
        /* 组装 [B,3,48,Wg] 输入 (官方 RGB 通道序 + (v/255-0.5)/0.5 归一化)
         * 性能: 先批量缩放/填充各行 crop, 再按 (b,row) 并行写入 NCHW 缓冲。 */
        std::vector<float> input(size_t(B) * 3 * kRecImgH * wg);
        std::vector<cv::Mat> pads(B);
        for (int b = 0; b < B; ++b) pads[b] = rec_resize_pad(crops[order[gi + b]], wg);
        const size_t plane = size_t(kRecImgH) * wg;
        cv::parallel_for_(cv::Range(0, B * kRecImgH), [&](const cv::Range& rg) {
            for (int idx = rg.start; idx < rg.end; ++idx) {
                const int b = idx / kRecImgH, r = idx % kRecImgH;
                const uchar* p = pads[b].ptr<uchar>(r);
                float* dst = input.data() + size_t(b) * 3 * plane + size_t(r) * wg;
                for (int c = 0; c < wg; ++c) {
                    const float bch = p[c * 3 + 0], gch = p[c * 3 + 1], rch = p[c * 3 + 2];
                    dst[c] = (rch - kRecMean) * kRecScale; /* R */
                    dst[c + plane] = (gch - kRecMean) * kRecScale; /* G */
                    dst[c + 2 * plane] = (bch - kRecMean) * kRecScale; /* B */
                }
            }
        });
        auto in = rec->GetInputHandle(in_names[0]);
        in->Reshape({ B, 3, kRecImgH, wg });
        in->CopyFromCpu(input.data());
        try {
            if (!rec->Run()) { err = "rec 推理 Run 失败"; return false; }
        } catch (const std::exception& e) { err = std::string("rec Run 异常: ") + e.what(); return false; }
        const auto out_names = rec->GetOutputNames();
        if (out_names.empty()) { err = "rec 模型无输出张量"; return false; }
        auto out = rec->GetOutputHandle(out_names[0]);
        std::vector<std::string> btexts;
        std::vector<double> bconfs;
        if (!rec_decode_output(*out, B, dict, btexts, bconfs, err)) return false;
        for (int b = 0; b < B; ++b) {
            texts[order[gi + b]] = std::move(btexts[b]);
            confs[order[gi + b]] = bconfs[b];
        }
        gi = gj;
    }
    if (t0 > 0.0) std::fprintf(stderr, "[ocr-time] rec_batch n=%d %.2fms\n", N, now_mono_ms() - t0);
    return true;
}

/* rec 单行推理 (批接口的单元素包装) */
bool rec_run(const std::shared_ptr<paddle_infer::Predictor>& rec, const std::vector<std::string>& dict,
             const cv::Mat& crop3, std::string& text, double& conf, std::string& err) {
    std::vector<cv::Mat> one{ crop3 };
    std::vector<std::string> texts;
    std::vector<double> confs;
    if (!rec_run_batch(rec, dict, one, texts, confs, err)) return false;
    text = std::move(texts[0]);
    conf = confs[0];
    return true;
}

#endif /* VISIONDISCOVER_AI_HAVE_PADDLE */

} /* anonymous namespace */

namespace dd_ocr {

BackendStatus load_backend(const std::string& det_model_dir, const std::string& rec_model_dir,
                           int use_gpu, std::string& err) {
    std::lock_guard<std::mutex> lk(backend().mtx);
#ifdef VISIONDISCOVER_AI_HAVE_PADDLE
#ifndef VISIONDISCOVER_AI_OCR_PADDLE_GPU
    /* CPU-only 推理库上 use_gpu=1 会被推理库静默回退为 CPU, 显式拒绝以避免虚假的 GPU 数据 */
    if (use_gpu != 0) {
        err = "链接的 Paddle Inference 库为 CPU-only 构建 (官方 Windows 发布包 WITH_GPU OFF), 不支持 use_gpu=1";
        return BackendStatus::kError;
    }
#endif
    std::vector<std::string> dict;
    if (!load_dict(rec_model_dir, dict, err)) return BackendStatus::kError;
    auto det = make_predictor(det_model_dir, use_gpu, false, err);
    if (!det) return BackendStatus::kError;
    auto rec = make_predictor(rec_model_dir, use_gpu, true, err);
    if (!rec) return BackendStatus::kError;
    /* 全部就绪后原子替换 (失败不留半初始化状态) */
    backend().det = det;
    backend().rec = rec;
    backend().dict = std::move(dict);
    backend().loaded = true;
    return BackendStatus::kOk;
#else
    (void)det_model_dir; (void)rec_model_dir; (void)use_gpu;
    err = "Paddle Inference 推理库未链接 (构建时未检测到 VISIONDISCOVER_AI_PADDLE_ROOT), OCR 后端不可用";
    return BackendStatus::kNotLoaded;
#endif
}

void release_backend() {
    std::lock_guard<std::mutex> lk(backend().mtx);
#ifdef VISIONDISCOVER_AI_HAVE_PADDLE
    backend().det.reset();
    backend().rec.reset();
    backend().dict.clear();
#endif
    backend().loaded = false;
}

bool is_loaded() {
    std::lock_guard<std::mutex> lk(backend().mtx);
    return backend().loaded;
}

BackendStatus infer(const cv::Mat& gray, const std::vector<cv::Rect>* rois, double conf_thresh,
                    std::vector<OcrItem>& out, std::string& err) {
    std::lock_guard<std::mutex> lk(backend().mtx);
    out.clear();
#ifdef VISIONDISCOVER_AI_HAVE_PADDLE
    if (!backend().loaded || !backend().det || !backend().rec) { err = "OCR 模型未加载"; return BackendStatus::kNotLoaded; }
    try {
        /* 工作区列表 (对标 Halcon text_ocr 多 region 语义):
         * rois 为 nullptr → 全图; 非空 → 逐连通域包围盒分别识别 (空列表 = 0 条结果) */
        std::vector<cv::Rect> workList;
        if (rois != nullptr) {
            for (const cv::Rect& rc : *rois) {
                const cv::Rect w = rc & cv::Rect(0, 0, gray.cols, gray.rows);
                if (w.width >= 4 && w.height >= 4) workList.push_back(w); /* 空/过小区域跳过 */
            }
        } else {
            workList.push_back(cv::Rect(0, 0, gray.cols, gray.rows));
        }
        if (workList.empty()) return BackendStatus::kOk; /* 无识别结果 → 0 条, 非错误 */

        /* 场景划分: 小块 ROI (最长边 <= kRoiBatchMaxSide 且 >=2 个) 走直连 rec 批处理,
         * 其余走 det+rec 逐区域路径 —— 大量小块连通域场景的 det Run 次数从 N 次降为 0 次。
         * 整图输入 (rois==nullptr) 放宽为单行裁剪判定: 高度 <=64 且最长边 <=320 (rec 上限宽)
         * 时按单行直连 rec, 免 det (官方 rec-only 模式, 单行裁剪图 det 无语义增益) */
        const bool wholeImage = (rois == nullptr);
        std::vector<int> largeIdx, smallIdx;
        for (int i = 0; i < int(workList.size()); ++i) {
            const cv::Rect& w = workList[i];
            const bool singleLine = wholeImage && w.height <= kSingleLineMaxH
                                    && std::max(w.width, w.height) <= kSingleLineMaxSide;
            ((singleLine || std::max(w.width, w.height) <= kRoiBatchMaxSide) ? smallIdx : largeIdx).push_back(i);
        }
        if (smallIdx.size() < 2) {
            /* 单个小块 ROI 且无大区域时也直连 rec: ≤128px 输入至多容纳单行文本,
             * 跳过 det 无语义损失 (官方 rec-only 模式), 单行裁剪图耗时从 det+rec 降为 rec */
            if (smallIdx.size() == 1 && largeIdx.empty()) {
                /* 保留在 smallIdx 走直连路径 */
            } else {
                largeIdx.insert(largeIdx.end(), smallIdx.begin(), smallIdx.end());
                smallIdx.clear();
            }
        }

        /* ---- 逐区域路径 (大 ROI / 全图): det + 批量 rec ---- */
        for (int idx : largeIdx) {
            const cv::Rect& work = workList[idx];
            const cv::Mat crop = gray(work);          /* 只读视图, 不深拷贝 (灰度或 BGR) */
            cv::Mat bgr;
            if (crop.channels() == 1) cv::cvtColor(crop, bgr, cv::COLOR_GRAY2BGR);
            else                      bgr = crop;
            float ratio = 1.0f;
            cv::Mat prob;
            if (!det_run(backend().det, bgr, ratio, prob, err)) return BackendStatus::kError;
            const auto boxes = det_postprocess(prob, ratio, cv::Size(work.width, work.height));
            if (boxes.empty()) continue;
            std::vector<cv::Mat> crops;
            crops.reserve(boxes.size());
            std::vector<std::vector<cv::Point2f> > absPts;
            absPts.reserve(boxes.size());
            for (const auto& b : boxes) {
                const cv::Mat c3 = crop_box(bgr, b);
                if (c3.empty()) continue;
                crops.push_back(c3);
                std::vector<cv::Point2f> ap;
                ap.reserve(b.size());
                for (const auto& q : b) ap.push_back(cv::Point2f(q.x + float(work.x), q.y + float(work.y)));
                absPts.push_back(std::move(ap));
            }
            std::vector<std::string> texts;
            std::vector<double> confs;
            if (!rec_run_batch(backend().rec, backend().dict, crops, texts, confs, err)) return BackendStatus::kError;
            for (int i = 0; i < int(crops.size()); ++i) {
                if (confs[i] < conf_thresh) continue; /* 置信度过滤 (等价 Halcon min_confidence) */
                OcrItem it;
                it.text = std::move(texts[i]);
                it.conf = confs[i];
                it.pts = std::move(absPts[i]);
                out.push_back(std::move(it));
            }
        }

        /* ---- 小块 ROI 直连 rec 批处理路径 ----
         * 每个 ROI 裁剪灰度→扩展 BGR→统一高度 48 批量送 rec (宽度分组 pad), 无 det Run;
         * 输出框取 ROI 包围盒四点 (col,row 顺时针), 坐标即原图绝对坐标 */
        if (!smallIdx.empty()) {
            std::vector<cv::Mat> crops;
            std::vector<std::vector<cv::Point2f> > absPts;
            crops.reserve(smallIdx.size());
            absPts.reserve(smallIdx.size());
            for (int idx : smallIdx) {
                const cv::Rect& roi = workList[idx];
                cv::Mat bgr;
                if (gray.channels() == 1) cv::cvtColor(gray(roi), bgr, cv::COLOR_GRAY2BGR);
                else                      bgr = gray(roi); /* 彩色输入直接使用, 免转换 */
                std::vector<cv::Point2f> ap = {
                    cv::Point2f(float(roi.x), float(roi.y)),
                    cv::Point2f(float(roi.x + roi.width - 1), float(roi.y)),
                    cv::Point2f(float(roi.x + roi.width - 1), float(roi.y + roi.height - 1)),
                    cv::Point2f(float(roi.x), float(roi.y + roi.height - 1))
                }; /* 左上→右上→右下→左下 (col,row) */
                crops.push_back(bgr);
                absPts.push_back(std::move(ap));
            }
            std::vector<std::string> texts;
            std::vector<double> confs;
            if (!rec_run_batch(backend().rec, backend().dict, crops, texts, confs, err)) return BackendStatus::kError;
            for (int i = 0; i < int(crops.size()); ++i) {
                if (confs[i] < conf_thresh) continue; /* 置信度过滤 (等价 Halcon min_confidence) */
                OcrItem it;
                it.text = std::move(texts[i]);
                it.conf = confs[i];
                it.pts = std::move(absPts[i]);
                out.push_back(std::move(it));
            }
        }
        return BackendStatus::kOk;
    } catch (const std::exception& e) { err = std::string("OCR 推理异常: ") + e.what(); return BackendStatus::kError; }
    catch (...) { err = "OCR 推理未知异常"; return BackendStatus::kError; }
#else
    (void)gray; (void)rois; (void)conf_thresh;
    err = "OCR 模型未加载 (Paddle Inference 未链接)";
    return BackendStatus::kNotLoaded;
#endif
}

} /* namespace dd_ocr */

/* ============================ 对外导出接口 ============================ */

/* 加载全局 OCR 模型 (重复调用先释放旧模型) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_ocr_load_model(const char* det_model_dir, const char* rec_model_dir, int use_gpu) {
    try {
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(det_model_dir);
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(rec_model_dir);
        VISIONDISCOVER_AI_REQUIRE(det_model_dir[0] != '\0' && rec_model_dir[0] != '\0',
                     VISIONDISCOVER_AI_ERR_INVALID_PARAM, "模型目录不能为空字符串");
        std::string err;
        const dd_ocr::BackendStatus st = dd_ocr::load_backend(det_model_dir, rec_model_dir, use_gpu, err);
        if (st == dd_ocr::BackendStatus::kOk) return VISIONDISCOVER_AI_OK;
        return dd::set_error(VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD, err);
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

/* 释放全局 OCR 模型 (幂等) */
VISIONDISCOVER_AI_API int VisionDiscover_AI_ocr_release() {
    try {
        dd_ocr::release_backend();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

/* 图像文字识别 */
VISIONDISCOVER_AI_API int VisionDiscover_AI_img_ocr(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, double conf_thresh, int capacity,
                          double* out_text_boxes, double* out_confidence, char* out_text, int* out_count) {
    try {
        /* 1) 参数/指针校验先于模型状态检查: NULL 负向用例不依赖模型是否加载 */
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
        VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "输入图像为空");
        VISIONDISCOVER_AI_REQUIRE(img->mat.type() == CV_8UC1 || img->mat.type() == CV_8UC3,
                     VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "OCR 仅支持 byte 8UC1 灰度 / 8UC3 彩色(BGR) 图像");
        VISIONDISCOVER_AI_REQUIRE(capacity >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "capacity 不能为负");
        VISIONDISCOVER_AI_REQUIRE(conf_thresh >= 0.0 && conf_thresh <= 1.0,
                     VISIONDISCOVER_AI_ERR_INVALID_PARAM, "conf_thresh 取值须在 [0,1] (等价 Halcon min_confidence)");
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
        const bool query = (capacity == 0);
        if (!query) {
            /* 输出模式: 全部输出指针逐个校验 (与其他多输出算子一致) */
            VISIONDISCOVER_AI_REQUIRE(out_text_boxes != nullptr && out_confidence != nullptr && out_text != nullptr,
                         VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 out_text_boxes/out_confidence/out_text 存在 NULL");
        }

        /* 2) ROI 多连通域: 逐区域项取包围盒 (对标 Halcon text_ocr 多 region 语义;
         *    roi 非空但为空元组 → 0 条结果, 不作为错误) */
        std::vector<cv::Rect> roiRects;
        const std::vector<cv::Rect>* roiPtr = nullptr;
        if (roi != nullptr) {
            for (const VISIONDISCOVER_AI_RegionItem& it : roi->items) {
                if (it.mask.empty()) continue;
                int a1 = 0, b1 = 0, a2 = 0, b2 = 0;
                if (!dd::region_item_bbox(it, a1, b1, a2, b2)) continue;
                roiRects.emplace_back(b1, a1, b2 - b1 + 1, a2 - a1 + 1);
            }
            roiPtr = &roiRects; /* 空列表 → 后端返回 0 条结果 */
        }

        /* 3) 推理 (后端内部持互斥锁) */
        std::vector<dd_ocr::OcrItem> items;
        std::string err;
        const dd_ocr::BackendStatus st = dd_ocr::infer(img->mat, roiPtr, conf_thresh, items, err);
        if (st == dd_ocr::BackendStatus::kNotLoaded) return dd::set_error(VISIONDISCOVER_AI_ERR_OCR_NOT_LOADED, err);
        if (st == dd_ocr::BackendStatus::kError) return dd::set_error(VISIONDISCOVER_AI_ERR_OCR_INFER, err);

        /* 4) 回填调用方缓冲区 (固定步长协议, 库不向外返回内存) */
        const int n = int(items.size());
        if (query) { *out_count = n; return VISIONDISCOVER_AI_OK; }
        VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL,
                     "输出缓冲区容量不足, 先以 capacity=0 查询 out_count");
        for (int i = 0; i < n; ++i) {
            double* box = out_text_boxes + size_t(i) * 8;
            /* 严格对齐 Halcon text_box 输出顺序: 【col0,row0,col1,row1,col2,row2,col3,row3】
             * col=x 列在前, row=y 行在后; 顺时针四点 左上→右上→右下→左下, 原图绝对坐标 (亚像素) */
            for (int k = 0; k < 4; ++k) {
                box[2 * k + 0] = items[i].pts[k].x; /* Col (x) 在前 */
                box[2 * k + 1] = items[i].pts[k].y; /* Row (y) 在后 */
            }
            out_confidence[i] = items[i].conf;
            char* t = out_text + size_t(i) * VISIONDISCOVER_AI_OCR_TEXT_MAX;
            const size_t len = std::min(items[i].text.size(), size_t(VISIONDISCOVER_AI_OCR_TEXT_MAX - 1));
            std::memcpy(t, items[i].text.data(), len);
            t[len] = '\0';
        }
        *out_count = n;
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
