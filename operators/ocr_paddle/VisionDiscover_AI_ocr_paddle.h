/*
 * VisionDiscover_AI_ocr_paddle.h — Paddle-OCR 推理后端内部接口 (库内部, 不对外导出)
 *
 * 职责:
 *   - 全局单例 predictor (std::mutex 互斥保护, 多线程安全);
 *   - 灰度图 (VISIONDISCOVER_AI_Image_::mat, CV_8UC1) -> cv::Mat 预处理 (灰度扩展为 3 通道 BGR 喂给模型);
 *   - 调用 Paddle Inference C++ 稳定 API (paddle_inference_api.h):
 *     DBNet 文本检测 (det) + CRNN/SVTR CTC 识别 (rec);
 *   - 结果回填调用方缓冲区 (本库从不向外返回库内申请的内存)。
 *
 * 构建开关: CMake 检测到 VISIONDISCOVER_AI_PADDLE_ROOT 时定义 VISIONDISCOVER_AI_HAVE_PADDLE 并真实链接;
 * 未定义时后端为桩实现 (load 返回失败, infer 返回未加载), 其余 93 个算子不受影响。
 */
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace dd_ocr {

/* 单条 OCR 结果 */
struct OcrItem {
    std::vector<cv::Point2f> pts;  /* 4 角点 (x=Col, y=Row), 原图坐标, 左上→右上→右下→左下 */
    double conf = 0.0;             /* 识别置信度 (CTC 选中字符平均概率) */
    std::string text;              /* UTF-8 文本 */
};

/* 后端调用状态 (导出层据此映射为 VISIONDISCOVER_AI_ERR_OCR_* 错误码) */
enum class BackendStatus {
    kOk = 0,        /* 成功 */
    kNotLoaded,     /* 模型未加载 / 后端未链接 */
    kError          /* 模型/推理错误 (err 含描述) */
};

/* 加载模型 (内部持锁); 失败返回 kError 并填充 err */
BackendStatus load_backend(const std::string& det_model_dir, const std::string& rec_model_dir,
                           int use_gpu, std::string& err);
/* 释放全局模型 (幂等, 内部持锁) */
void release_backend();
/* 是否已加载 (内部持锁) */
bool is_loaded();
/* 推理 (内部持锁, 串行执行):
 * gray = CV_8UC1 灰度或 CV_8UC3 BGR 彩色;
 * rois 非空时为多连通域包围盒列表 —— 逐区域分别执行检测+识别 (对标 Halcon text_ocr 多 region 语义),
 *      空列表表示 0 条结果; rois 为 nullptr 时全图识别;
 * 结果 pts 已映射回原图绝对坐标系, 顺序 左上→右上→右下→左下 (顺时针, x=Col, y=Row) */
BackendStatus infer(const cv::Mat& gray, const std::vector<cv::Rect>* rois, double conf_thresh,
                    std::vector<OcrItem>& out, std::string& err);

} /* namespace dd_ocr */
