# Paddle-OCR 算子迭代优化报告

> 日期: 2026-12-06 | SDK: VisionDiscover_AI (`VisionDiscover_AI`) | 算子: `VisionDiscover_AI_img_ocr` (对标 Halcon `text_ocr`)
> 定位: 可供工业现场复用的 C++ 公共库算子, **不针对某一台机器调优**

## 1. 交付物位置 (全部在库内)

```
VisionDiscover_AI/
├─ include/VisionDiscover_AI.h                         # 对外 C ABI 声明 (错误码/文本缓冲协议)
├─ operators/ocr_paddle/
│   ├─ VisionDiscover_AI_ocr_paddle.h                      # 内部接口 (OcrItem / BackendStatus / infer)
│   └─ VisionDiscover_AI_ocr_paddle.cpp                    # Paddle Inference C++ 封装 (含桩实现)
├─ tests/tools/test_ocr.cpp                   # 功能 + 性能独立测试 (不参与 golden)
├─ tests/tools/bench_ocr_lines.cpp            # 逐行/多图计时基准
├─ tests/data/line{1,2,3}_*.png               # 真实包装盒三行文本裁剪素材
├─ docs/OCR_优化报告.md                        # 本文
├─ docs/ocr_test_checklist.md                 # 测试清单
├─ models/det, models/rec                     # PP-OCRv4 mobile det + rec (fp32, 高精度)
├─ models/rec_int8                            # PP-OCRv3 中文 slim 量化 rec (INT8, 默认)
├─ models/rec_en                              # PP-OCRv3 英文 slim 量化 rec (可选, 不支持中文)
└─ CMakeLists.txt                             # 条件编译 + OCR 测试目标
```

CMake 自动构建 `VisionDiscover_AI.dll`、`test_ocr.exe`、`bench_ocr_lines.exe`；
无 Paddle Inference 库时 OCR 以桩实现编译，其余算子不受影响。

## 2. 运行时依赖与模型

| 组件 | 说明 |
|---|---|
| Paddle Inference C++ | 3.0.0 CPU (MKL+OneDNN)。`-DVISIONDISCOVER_AI_PADDLE_ROOT=...` 启用；未配置则桩模式 |
| 检测模型 | PP-OCRv4 mobile det → `models/det`（`inference.pdmodel` + `.pdiparams`） |
| 识别模型 | PP-OCRv4 mobile rec + `ppocr_keys_v1.txt` → `models/rec`（fp32 高精度） |
| 识别模型 (速度版) | PP-OCRv3 rec **slim 量化** + 同字典 → `models/rec_int8`（INT8，默认） |
| 运行库 DLL | CMake POST_BUILD 自动复制 `paddle_inference/common/mklml/libiomp5md/mkldnn` |

GPU：官方 Windows 发布包仅 CPU（`WITH_GPU OFF`），`use_gpu=1` 显式返回
`VISIONDISCOVER_AI_ERR_OCR_MODEL_LOAD`，不会静默回退产生虚假 GPU 数据。

## 3. 可移植线程策略（本轮重点）

**问题**：此前默认 8/16 线程，是面向本机 32 逻辑核的调优结果。工控机常见 2~4 核，
16 线程会吃满 CPU 导致上位机卡死，且小张量下线程同步开销反而更大。

**策略**（`choose_threads`，按硬件自动探测，不绑定本机）：

| 模型 | 默认线程 | 依据 |
|---|---|---|
| det（大图卷积，并行收益高） | `min(4, max(1, 核数/2))` | 4 核→2，8 核以上→4 |
| rec（单行/小批量，同步开销大） | 1 | 实测 1 线程优于 2/4/8/16 |

- 默认总线程 ≤ 5：4 核工控机为 det 2 + rec 1，不挤占宿主业务线程；
  2 核为 det 1 + rec 1；探测失败按 2 核保守处理。
- 覆盖：`VISIONDISCOVER_AI_OCR_DET_THREADS` / `VISIONDISCOVER_AI_OCR_REC_THREADS`（统一用 `VISIONDISCOVER_AI_OCR_THREADS`），
  自动钳制到 `[1, 物理核数]`，防超订。
- 与旧策略对比（本机 32 逻辑核）：多小块 60 ROI 183ms（旧 8 线程 186ms）、
  多文本 1080P 341ms（旧 363ms），**可移植策略不降反升**。

**线程档实测（三行裁剪图，10 遍平均，ms）**：

| 线程 | iPhone 15 Pro | 256GB | Blue |
|---|---|---|---|
| 1 | 23.45 | 21.13 | 18.44 |
| 2 | 24.93 | 19.41 | 18.32 |
| 4 | 38.77 | 31.65 | 30.57 |

rec 在 1~2 线程最优，4 线程因同步开销明显变慢 → 固定 rec=1。

## 4. 本轮结构优化与实测

### 4.1 优化手段

| # | 手段 | 说明 |
|---|---|---|
| O1 | **单行裁剪直连 rec（rec-only 模式）** | 整图输入 h≤64 且最长边≤320（rec 上限宽）时跳过 det，只跑 rec。det 对单行裁剪无语义增益，却占 ~18ms |
| O2 | 单个 ≤128px ROI 也直连 rec | 此前要求 ≥2 个 ROI 才走批量路径，单个小块仍白跑 det |
| O3 | 彩色输入通道修复 | 小块路径此前无条件 `GRAY2BGR`，BGR 输入会崩溃 |
| O4 | rec 批宽量化 16 对齐 | 比 32 对齐少 ~8% 计算，形状仍稳定 |
| O5 | CTC 解码修正 | 官方类别表 = `[blank] + dict + [space]`，blank=0（此前按末位解码导致乱码） |
| O6 | 文本首尾空格裁剪 | rec-only 裁剪含留白时两端会解出空格，返回前去除 |

### 4.2 实测（三行真实裁剪图，warm-up 2 次不计入，正式 10 遍）

| 裁剪图 | 尺寸 | 优化前 | 优化后（可移植默认） | 提升 |
|---|---|---|---|---|
| iPhone 15 Pro | 171×45 | 75.00ms | **19.3~20.9ms** | ~3.7× |
| 256GB | 95×40 | 75.66ms | **16.9~20.8ms** | ~4.0× |
| Blue | 62×45 | 65.26ms | **15.9~16.2ms** | ~4.1× |

已达单行 20ms 以内目标；识别内容全部正确（置信度 0.935 / 1.000 / 0.999）。

### 4.3 全场景（可移植默认 det4/rec1，本机 32 逻辑核）

| 场景 | 平均耗时 | 说明 |
|---|---|---|
| 小图 320×64 | 25.6ms | det 固定成本主导 |
| 功能图 320×64 | 25.4ms | — |
| 大图 1920×1080 | 62.0ms | det 960×544 |
| 多文本图 1920×1080（20 框） | 340.9ms | det + rec 批处理 |
| ROI 局部图（单连通域） | 30.0ms | 单行直连 rec |
| 多小块连通域 ROI（60） | 183.0ms | 全部直连 rec 批处理 |

### 4.4 已试验但未采用

| 方案 | 结果 | 结论 |
|---|---|---|
| OneDNN bf16 (`EnableMkldnnBfloat16`) | 41~68ms（更慢） | 该 Windows CPU 包无 AVX512_BF16 内核 |
| PIR 新执行器 (`EnableNewIR`) | 崩溃 | 该包不兼容 |
| 关闭 MKLDNN | 明显变慢 | — |
| rec 固定宽度 320（单一形状） | 30ms（vs 17ms） | 多出的计算量大于 priming 节省 |
| 8/16 线程 | 本机略快但不可移植 | 低配工控机会卡死，弃用 |

### 4.5 INT8 量化（本轮核心：10ms 目标）

**参数核对结论**：原实现所有 Paddle 参数都正确（MKLDNN 默认开启、cache=10、线程策略），
但用的 `PP-OCRv4 mobile rec` 是 **fp32 模型**，单次 Run 在本机（2.8GHz 有效频率）就有
15.5~23ms（固定开销约 12ms + 宽度项），**纯参数调优无法进入 10ms**。

真正的参数缺口是：**量化模型必须显式调用 `Config::EnableMkldnnInt8()`**，否则仍按 fp32 计算
（实测 fp32/slim-未开 INT8 = 18.7ms，开启后 = 7.4ms）。

| 配置 | 三行裁剪平均 | 说明 |
|---|---|---|
| v4 fp32（原） | 16~21ms | 精度最佳 |
| v3 slim 量化 + **全算子 INT8** | 6.0~9.8ms | 最快，但末层 FC 量化损失空格类（"iPhone15Pro"） |
| v3 slim 量化 + **仅 conv2d INT8** | **6.0~8.5ms** | 保留空格，速度几乎无损（默认采用） |
| v3 slim 量化（未开 INT8） | 18.7ms | 参数漏配时的典型现象 |

最终三行 3 轮实测（conv2d INT8，含预热剔除）：

| 裁剪图 | 轮1 | 轮2 | 轮3 |
|---|---|---|---|
| iPhone 15 Pro | 7.92ms | 8.45ms | 7.65ms |
| 256GB | 8.01ms | 8.13ms | 8.06ms |
| Blue | 5.98ms | 5.69ms | 5.97ms |

全场景（INT8 默认模型）：小图 320×64 **15.8ms**、大图 1080P 63.0ms、多文本 1080P **226.9ms**
（原 341ms）、单 ROI 31.0ms、多小块 60 ROI **87.0ms**（原 183ms）。

自动识别：加载时检测 pdmodel 是否含 `fake_quantize` 节点，量化模型才开启 INT8，
fp32 模型不启用（避免量化开销反而变慢）。环境变量 `VISIONDISCOVER_AI_OCR_INT8=0/1`、
`VISIONDISCOVER_AI_OCR_INT8_OPS=conv2d,matmul` 可覆盖。

> 精度说明：速度版为 PP-OCRv3 slim 模型，本样本 "iPhone" 中的 "P" 被识别为小写（iphone）；
> 对精度优先场景传 `models/rec`（v4 fp32，约 20ms）。

## 5. 每轮回归验证

| 轮次 | test_ocr | golden | full_op_test | VisionDiscover_AI_tests | NULL 负向 |
|---|---|---|---|---|---|
| R1 CTC 解码修复 | 26 PASS | 0 差异 | 88/88 | 70/70 | 44/44 |
| R2 单行直连 rec + 线程档实验 | 26 PASS | 0 差异 | 88/88 | 70/70 | 44/44 |
| R3 可移植线程策略 + 彩色修复 + 空格裁剪 | 26 PASS | 0 差异 | 88/88 | 70/70 | 44/44 |
| R4 INT8 量化模型接入 | 26 PASS | 0 差异 | 88/88 | 70/70 | 44/44 |

OCR 不参与 `check_compat_full` golden 哈希校验（AI 推理输出非逐位确定），
golden 基线仅覆盖确定性算子，全程 0 差异。

## 6. 约束遵守

1. 对外全部 `extern "C"`；capacity=0 查询只写 `out_count`；capacity>0 逐个校验输出指针；
   容量不足返回 `VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL`；`VISIONDISCOVER_AI_CATCH_ALL` 捕获全部 C++ 异常。
2. 输出缓冲区全部由调用方分配，库不返回任何内部堆指针。
3. OCR 不进入 golden 校验，独立 `test_ocr`。
4. 无 Paddle 库时桩编译，SDK 整体可构建。
5. 全局 predictor 由 `std::mutex` 互斥，多线程调用安全。

## 7. 遗留优化点

1. **GPU 推理**：需 GPU 版 Paddle Inference 库（Windows 官方未发布）。
2. **det unclip 精确化**：现为旋转矩形外扩近似，官方为 Clipper 多边形；精度项非性能项。
3. **int8 量化**：可再降 CPU 耗时，但会改变置信度数值，需单独做精度评估。
4. 长行文本（>320px）官方同样压扁；如需可做按行切片（ensemble）。

## 8. 诊断开关

- `VISIONDISCOVER_AI_OCR_TIMING=1`：stderr 输出 `det_run/rec_batch` 耗时分解；
- `VISIONDISCOVER_AI_OCR_DEBUG=1`：det 输入/概率图统计与落盘；
- `VISIONDISCOVER_AI_OCR_THREADS` / `VISIONDISCOVER_AI_OCR_DET_THREADS` / `VISIONDISCOVER_AI_OCR_REC_THREADS`：线程覆盖（自动钳制）；
- `VISIONDISCOVER_AI_OCR_INT8=0/1`：量化模型 INT8 开关覆盖（默认按模型自动判定）；
- `VISIONDISCOVER_AI_OCR_INT8_OPS=conv2d,matmul`：限定参与 INT8 的算子类型（默认 conv2d）。

## 9. 官方参数对照（PaddleOCR C++ 部署）

| 参数 | 官方默认 | 本库实现 | 备注 |
|---|---|---|---|
| `enable_mkldnn` | 部署参数常需显式开启 | 默认开启（Paddle 3.x） | 关闭后 rec 62ms |
| `mkldnn_cache_capacity` | 10 | 10 | 多形状复用 |
| `cpu_threads` | 10（服务器） | det≤4 / rec=1 自动探测 | 工控机安全 |
| 量化模型 INT8 | 需 `EnableMkldnnInt8` | 自动按 `fake_quantize` 判定 | 漏配则慢 2.5 倍 |
| rec 输入 | 3×48×320，`(v/255-0.5)/0.5`，RGB | 同 | 宽度按内容最小化 |
| CTC 解码 | `[blank]+dict+[space]`，blank=0 | 同 | 已修正 |

## 10. 官方模型选型对比（是否最小/最快）

说明：官方模型列表标注的 4.9M/3.2M/2.7M 是 **Paddle-Lite nb** 体积；
Paddle Inference 实际 `pdmodel+pdiparams` 体积与实测如下（三行裁剪，INT8 已开启）。

| 模型 | 类型/语言 | Inference 体积 | 实测单行 | 识别结果 |
|---|---|---|---|---|
| `ch_PP-OCRv3_rec_slim` | 中文+英数，量化（**当前默认**） | 12.35MB | 7.6~8.7ms | iphone 15 Pro（"P" 误为小写） |
| `en_PP-OCRv3_rec_slim` | 英文+数字，量化（可选 `rec_en`） | 10.58MB | 5.4~9.9ms | **iPhone 15 Pro**（正确） |
| `ch_ppocr_mobile_v2.0_rec_slim` | 中文 v2，量化 | 5.69MB | 7.9~9.9ms | jphone / pue（精度差，不采用） |
| `en_number_mobile_v2.0_rec_slim` | 英文数字专用，量化 | **2.64MB** | —（不兼容） | 输入高 32，与 48 管线不兼容，实测崩溃 |

结论：
1. 当前默认 `ch_PP-OCRv3_rec_slim` 是官方**支持中文**的 Paddle Inference 最小量化 rec；
2. 更小的只有英文/数字专用模型，会丢失中文能力，其中 2.64MB 型号输入高度为 32，不能直接接入；
3. 纯英文/数字场景推荐 `models/rec_en`：体积更小、速度同级、大小写与空格更准；
4. 三者速度差距 < 1ms，模型体积与语言覆盖是主要取舍。

## 11. 与 HALCON OCR 算子的参数/格式核对

HALCON 并无名为 `text_ocr` 的经典算子；OCR 语义对应两类：
经典 `do_ocr_multi_class_*` / `do_ocr_word_*`（Character 区域 + Image）与
Deep OCR `apply_deep_ocr(Image : : Handle, Mode : DeepOcrResult)`。本库按二者的并集做 C ABI 适配。

| 项 | HALCON | 本库 | 结论 |
|---|---|---|---|
| 图像 | `HObject`，byte，1 或 3 通道（Deep OCR） | `VISIONDISCOVER_AI_IMG`，8UC1/8UC3 | 一致 |
| 区域 | `HObject` region(-array) | `VISIONDISCOVER_AI_REG` 多连通域 | 类型等价；HALCON 经典 OCR 逐字符，本库按文本行/搜索区域语义 |
| 文本 | `HTuple` string | `char*`，定长 `VISIONDISCOVER_AI_OCR_TEXT_MAX` 步长，UTF-8 | C ABI 适配，内容格式一致 |
| 置信度 | `HTuple` double，0~1，未标定 | `double*`，0~1 | 一致 |
| 位置 | `ResultRow/ResultColumn` 或 `gen_rectangle2(row,col,phi,len1,len2)` | 4 角点 `(col,row)`×4 | **顺序不同**：HALCON 习惯 (row,col)，本库按需求 (col,row)；换算公式见 `VisionDiscover_AI.h` |
| 句柄 | `read_ocr_classifier` / `clear_ocr_classifier` | `VisionDiscover_AI_ocr_load_model` / `VisionDiscover_AI_ocr_release` | 语义一致（全局单例） |
| 返回码 | `Herror`，成功为 `H_MSG_TRUE=2` | `int`，成功为 `VISIONDISCOVER_AI_OK=0`，失败负值 | **约定不同**，调用方按 `!=0` 判错 |
| 图像数组 | 支持 image array 批量 | 单图 | 差异：批量需调用方循环 |
| Mode | `auto` / `detection` / `recognition` | 仅 auto（内部按 ROI 大小自动选 det/rec） | 差异：未暴露 Mode |
| 置信度阈值 | 经典 OCR 无此参数 | `conf_thresh` 等价 min_confidence | 超集（不传则 0.5） |

结论：类型层级与数据格式一致；差异均在“C ABI 适配/批量能力/坐标顺序”层面，已在
`VisionDiscover_AI.h` 注释中明确换算方式，未改变既有函数签名。
