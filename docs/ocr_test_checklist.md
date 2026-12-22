# OCR 算子 (VisionDiscover_AI_img_ocr) 测试清单

> 对标 Halcon `text_ocr` / `read_ocr_classifier` / `clear_ocr_classifier`。
> 本清单为**文档项**, 仅 lab 环境手工/脚本执行用; `test_ocr.cpp` 为自动化子集 (不依赖模型的部分在桩模式下即可执行)。
> OCR 属 AI 推理算子, **不参与** `check_compat_full` golden 哈希校验。

## 1. 功能测试

| # | 场景 | 素材/构造 | 预期 |
|---|------|-----------|------|
| F1 | 倾斜文本 | 含 10°~45° 倾斜文本行的图片 (相机实拍或旋转合成) | 检出条数 ≥1; 每条四点【col0,row0,...】顺时针 (鞋带面积>0), 坐标随倾斜角变化且贴合文本行; 文本正确 |
| F2 | 水平文本 | 白底黑字标准截图 | 检出条数与文本行数一致; 四点退化为轴对齐矩形 (row0≈row1, col1≈col2) |
| F3 | 无文本图 | 全白/全黑/纯噪声图 | 返回 `VISIONDISCOVER_AI_OK` 且 `out_count=0`, 禁止返回错误码 |
| F4 | 小文本 | 字高 8~16px 的低分辨率文本 | 能检出 (det 限边 960 内缩放对小块友好); 文本可能误识, 置信度应如实反映 |
| F5 | 模糊文本 | 高斯模糊 σ=1~3 的文本图 | 不崩溃; 或检出且置信度明显低于清晰版本 |
| F6 | 彩色图输入 | 8UC3 BGR 彩色文本图 (rd_img 读入) | 与对应灰度图结果一致 (彩色路径直接使用 BGR, 不做转换) |
| F7 | 灰度图输入 | 8UC1 灰度文本图 | 正常识别 (内部扩展 3 通道) |
| F8 | 单 ROI | 单矩形 region 限制识别范围 | 仅输出 ROI 内文本; 框坐标已映射回原图绝对坐标系 |
| F9 | 多连通域 ROI | union2 两个不相交矩形 (2 连通域) | 逐连通域分别识别; 检出框均落在某一连通域包围盒内 (坐标为原图绝对坐标) |
| F10 | 空 ROI | 0 连通域空区域 (不相交矩形取交集构造) | 返回 `VISIONDISCOVER_AI_OK` 且 `out_count=0` |
| F11 | conf_thresh 过滤 | 同一图, 阈值 0.3 vs 0.9 | 阈值 0.9 的输出条数 ≤ 阈值 0.3 (等价 Halcon min_confidence 单调性) |
| F12 | capacity=0 查询 | 任意图 | 仅回填 `out_count`, 输出缓冲区可全为 NULL |
| F13 | capacity 不足 | capacity = n-1 | 返回 `VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL` |

## 2. 性能测试 (lab 环境, 记录进测试报告)

| # | 场景 | 方法 | 记录项 |
|---|------|------|--------|
| P1 | 1080P 单图耗时 (CPU) | 1920×1080 文本图, `VisionDiscover_AI_img_ocr` 全图, warm-up 预热后计时 20 次 | median / p95 (ms) |
| P2 | 1080P 单图耗时 (GPU) | 同 P1, `VisionDiscover_AI_ocr_load_model(..., use_gpu=1)`; **Windows 官方发布仅 CPU 推理库, GPU 轮需 Linux/GPU 版库**, CPU-only 库上 load 返回 `VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD` | median / p95 (ms), 并注明 GPU 型号 |
| P3 | 1000 次循环压测 (CPU) | 同一 1080P 图循环 1000 次调用 | 平均耗时、最大耗时、条数稳定性 (1000 次 out_count 恒定) |
| P4 | 1000 次循环压测 (GPU) | 同 P3, GPU 模式 | 平均/最大耗时; 观察显存是否随循环增长 (泄漏征兆) |
| P5 | ROI 提速比 | 全图 vs 单 ROI (1/4 画面) | ROI 模式耗时应显著低于全图 (裁剪后 det 输入变小) |

## 3. 安全测试 (崩溃/错误码验证, 大部分已自动化于 test_ocr.cpp)

| # | 场景 | 预期 |
|---|------|------|
| S1 | img=NULL / out_count=NULL / capacity>0 时三个输出指针逐个 NULL | `VISIONDISCOVER_AI_ERR_NULL_POINTER`, 不崩溃 |
| S2 | capacity<0 或 conf_thresh<0 / >1 | `VISIONDISCOVER_AI_ERR_INVALID_PARAM` |
| S3 | real/uint2 等非法图像类型 | `VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED` |
| S4 | 空图像 (未初始化 Mat 不可经 C 层构造, 以 0×0 或 empty 验证) | `VISIONDISCOVER_AI_ERR_IMAGE_EMPTY` |
| S5 | 模型未加载时调用 VisionDiscover_AI_img_ocr | `VISIONDISCOVER_AI_ERR_OCR_NOT_LOADED` |
| S6 | 模型目录不存在/缺 inference.pdmodel | `VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD` |
| S7 | det/rec 模型互换目录 (错误配对) | 加载或首次推理返回错误码, 不崩溃 |
| S8 | release 后再次 release | `VISIONDISCOVER_AI_OK` (幂等) |
| S9 | capacity=0 查询后紧接正常输出 (典型两段式用法) | 两段结果条数一致 |

## 4. 稳定性测试

| # | 场景 | 方法 | 通过标准 |
|---|------|------|----------|
| T1 | 多线程并发推理 | 8 线程 × 100 次 `VisionDiscover_AI_img_ocr` (全局同一 predictor, 内部 std::mutex 串行) | 全部返回 `VISIONDISCOVER_AI_OK`; 结果与单线程一致; 无死锁 (总耗时 ≈ 单线程×8) |
| T2 | 多线程混跑 load/release | 线程 A 循环 load/release, 线程 B/C 同时推理 | 不崩溃, 不死锁 (推理线程可能收到 NOT_LOADED/OK, 均为合法返回) |
| T3 | 循环 load-release 泄漏检查 | load→推理→release 循环 500 次, 任务管理器/PM 精度监控进程内存 | 内存曲线平稳 (波动 < 20MB, 推理框架内部缓存波动除外) |
| T4 | 长时间 soak | CPU 模式 10000 次连续推理 | 无句柄泄漏 (Process Explorer 句柄数平稳), 无内存增长, 无崩溃 |
| T5 | 异常输入 soak | 随机在循环中混入 NULL 指针/非法 capacity/未加载调用 | 每次均返回对应错误码, 无崩溃, VISIONDISCOVER_AI_CATCH_ALL 兜底生效 |

## 自动化覆盖说明

- `test_ocr.cpp` 离线段: S1/S2/S3/S5/S6/S8 + 多连通域/空 ROI 调用不崩溃 (桩模式即验证)。
- `test_ocr.cpp` 在线段 (需模型): F2/F3/F8/F9/F10/F12/F13 + 四点顺时针结构校验 (F1 结构性部分)。
- F1(精度)/F4~F7/P1~P5/T1~T5: lab 环境配置 `VISIONDISCOVER_AI_PADDLE_ROOT` 与模型后按本清单执行并记录。

## 低配工控机可移植性验证

在 4 核 / 2 核工控机上按下列方式验证线程策略 (无需改代码):

| # | 场景 | 方法 | 通过标准 |
|---|------|------|----------|
| P6 | 4 核模拟 | `VISIONDISCOVER_AI_OCR_DET_THREADS=2 VISIONDISCOVER_AI_OCR_REC_THREADS=1` 跑 F2/F3/P1 | 单行 ≤ 60ms; 宿主进程可正常响应 |
| P7 | 2 核模拟 | `VISIONDISCOVER_AI_OCR_DET_THREADS=1 VISIONDISCOVER_AI_OCR_REC_THREADS=1` | 不崩溃、不卡死; 结果与多线程一致 |
| P8 | 超订防护 | 设置 `VISIONDISCOVER_AI_OCR_THREADS=64` | 实际线程被钳制到物理核数, 不卡死 |
| P9 | 默认策略 | 不设环境变量 | det ≤ 4 线程、rec = 1 线程; 4 核机上总线程 ≤ 3 |

## INT8 量化模型验证

| # | 场景 | 方法 | 通过标准 |
|---|------|------|----------|
| Q1 | 量化模型自动识别 | 传 `models/rec_int8` | 单行 ≤ 10ms; 不崩溃 |
| Q2 | fp32 模型不误开 INT8 | 传 `models/rec` | 耗时与未量化一致 (~20ms), 不应变慢 |
| Q3 | INT8 输出完整性 | 识别含空格文本 | 空格保留 (限制在 conv2d, 不量化末层 FC) |
| Q4 | 强制关闭 INT8 | `VISIONDISCOVER_AI_OCR_INT8=0` + 量化模型 | 回退 fp32 执行, 结果一致 |
| Q5 | 算子范围覆盖 | `VISIONDISCOVER_AI_OCR_INT8_OPS=conv2d,matmul` | 可自定义, 不崩溃 |

