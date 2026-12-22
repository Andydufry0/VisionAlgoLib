# 形状模板匹配算子 (VisionDiscover_AI_crt_shape_model / VisionDiscover_AI_find_shape_model) 实现与验证报告

> 对标 Halcon 模板匹配算子链：`create_shape_model` → `find_shape_model` → `clear_shape_model`。
> 算法内核：开源仓库 [Andydufry0/VisionDiscovery_2d](https://github.com/Andydufry0/VisionDiscovery_2d) 的 C++ 实现 `EdgeMatchCpp/`（Apache-2.0）。
> 源码已内置到 `third_party/visiondiscovery2d/`，内核算法未改写；本库只做 C ABI 封装与参数映射。
> 本算子不参与 `check_compat_full` golden 哈希校验，由 `tests/tools/test_shape_match.cpp` 独立验证。

## 1. 仓库与许可证

| 项 | 内容 |
|---|---|
| 仓库 | `https://github.com/Andydufry0/VisionDiscovery_2d` |
| 许可证 | Apache License 2.0（`third_party/visiondiscovery2d/LICENSE`） |
| C++ 内核 | `EdgeMatchCpp/`（C# 主程序 `Vision-Discovery` 的 C++ 对照实现） |
| 内置路径 | `VisionDiscover_AI/third_party/visiondiscovery2d/EdgeMatchCpp` |
| 依赖 | OpenCV（core / imgproc），MSVC `/arch:AVX2` 编译，运行时自动检测 AVX2，无 AVX2 走标量路径 |
| 改动范围 | 仅 `src/par.cpp` 修复线程池生命周期竞态（见第 5 节）；匹配/建模算法文件未改 |

## 2. 接口与约束

```c
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_crt_shape_model(VISIONDISCOVER_AI_IMG tmpl, VISIONDISCOVER_AI_REG roi, int num_levels,
                                       double angle_start, double angle_extent, double angle_step,
                                       const char* optimization, const char* metric,
                                       int min_contrast, VISIONDISCOVER_AI_SHAPEMODEL* out_model);

VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_find_shape_model(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, VISIONDISCOVER_AI_SHAPEMODEL model,
                                        double angle_start, double angle_extent, double min_score,
                                        int num_matches, double max_overlap, const char* sub_pixel,
                                        int num_levels, double greediness, int capacity,
                                        double* out_rows, double* out_cols, double* out_angles,
                                        double* out_scores, int* out_count);

VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_free_shape_model(VISIONDISCOVER_AI_SHAPEMODEL model);
```

| 约束 | 落实方式 |
|---|---|
| C ABI | `extern "C"`（`VISIONDISCOVER_AI_EXTERN_C`），导出名经 `dumpbin /exports` 验证 |
| 句柄模型 | `VISIONDISCOVER_AI_SHAPEMODEL` 内部 `shared_ptr<const ShapeModelData>`；匹配期间释放句柄不会悬空 |
| capacity=0 查询 | 仅回填 `out_count`，输出缓冲区可为 NULL |
| capacity>0 校验 | 逐个校验 `out_rows/out_cols/out_angles/out_scores/out_count`；不足返回 `VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL` |
| 调用方内存 | 4 个结果数组由调用方分配，库不向外返回 malloc/new 缓冲区 |
| 异常隔离 | 全部入口 `try { ... } VISIONDISCOVER_AI_CATCH_ALL()`，C++ 异常不出 C 层 |
| 条件编译 | 无 `EdgeMatchCpp` 时 `VisionDiscover_AI_shape_match.cpp` 编译为桩实现，返回 `VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE`，SDK 其余算子不受影响 |
| 多线程 | 内核内部线程池，`MaxDop=8`；按核数预留：≤4 核预留 1、>4 核预留 2（4 核=3、2 核=1） |
| golden | 不加入 `check_compat_full`（AI/第三方算法算子口径），独立测试验证 |
| 零结果 | 返回 `VISIONDISCOVER_AI_OK` 且 `out_count=0` |

新增错误码：`-140 VISIONDISCOVER_AI_ERR_SHAPE_MODEL_CREATE`、`-141 VISIONDISCOVER_AI_ERR_SHAPE_MATCH`、
`-142 VISIONDISCOVER_AI_ERR_SHAPE_MODEL_INVALID`、`-143 VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE`。

## 3. 与 HALCON 参数对齐

### 3.1 建模 `create_shape_model`

| HALCON 参数 | 本库参数 | 映射/说明 |
|---|---|---|
| `Template` | `tmpl` | byte 8UC1 / 8UC3（内部转灰度；HALCON 要求单通道 byte） |
| `NumLevels` | `num_levels` | 0=自动，语义一致 |
| `AngleStart` | `angle_start` | 弧度，语义一致 |
| `AngleExtent` | `angle_extent` | 弧度；0 表示单角度 |
| `AngleStep` | `angle_step` | 弧度；0=自动（默认 6°），内部分层逐层减半 |
| `Optimization` | `optimization` | `none`→1600 点、`auto`/`point_reduction_low`→800、`medium`→500、`high`→300（每层边缘点上限） |
| `Metric` | `metric` | 内核极性敏感，仅支持 `use_polarity`，其他返回 `VISIONDISCOVER_AI_ERR_INVALID_PARAM` |
| `Contrast` | — | 内核不区分高低对比度双阈值，未暴露 |
| `MinContrast` | `min_contrast` | 边缘梯度幅值门限；≤0 用默认 40 |
| `ModelID` | `out_model` | 句柄 |

### 3.2 匹配 `find_shape_model`

| HALCON 参数 | 本库参数 | 映射/说明 |
|---|---|---|
| `Image` | `img` | byte 8UC1 / 8UC3 |
| `ModelID` | `model` | 句柄 |
| `AngleStart` / `AngleExtent` | `angle_start` / `angle_extent` | 弧度；传 `NAN` 使用建模参数 |
| `MinScore` | `min_score` | [0,1] |
| `NumMatches` | `num_matches` | ≥1；多目标采用“找到后用高斯模糊覆盖目标区域再重搜”实现 |
| `MaxOverlap` | `max_overlap` | [0,1)；控制覆盖区域缩小比例 |
| `SubPixel` | `sub_pixel` | `none` / `interpolation`(默认) / `least_squares` |
| `NumLevels` | `num_levels` | 0=全部 |
| `Greediness` | `greediness` | [0,1] |
| `Row` / `Column` | `out_rows` / `out_cols` | 模板中心在原图的绝对坐标 |
| `Angle` | `out_angles` | 弧度（与 HALCON 一致） |
| `Score` | `out_scores` | 方向余弦均值，理论上限 1.0 |
| `reduce_domain` 限定搜索域 | `roi` | 等价表达：逐连通域取包围盒搜索，结果映射回原图绝对坐标 |

结果按分数降序回填；无匹配返回 `VISIONDISCOVER_AI_OK` 且 `out_count=0`。

## 4. 算法内核（未改写）

`EdgeMatchCpp` 的核心流程：

1. **建模**：Sobel 梯度 + 非极大值抑制提取边缘点，按梯度幅值从强到弱排序；每层金字塔从降采样 ROI 重新提取边缘点。
2. **打分**：方向余弦均值 `Σ(Tx·Sx + Ty·Sy) / (|T|·|S|) / N`，配合贪婪度提前终止。
3. **金字塔由粗到精**：最粗层全图全角度扫描，之后每层只在候选 ±2 邻域细化。
4. **角度分层收敛**：粗层 6°，逐层减半（6°→3°→1.5°→0.5°）。
5. **亚像素**：末级在双线性插值分数面上几何收缩爬山，位置与角度同时收敛。
6. **旋转解析**：旋转偏移量 + 旋转单位梯度直接计算，不做图像重采样。
7. **并行**：角度并行 + 动态分区，常驻线程池，主线程参与计算。

封装层只负责：图像类型归一（8UC3→灰度）、ROI 包围盒、参数校验与映射、多目标循环、结果排序与容量协议。

## 5. 上游补丁：线程池生命周期竞态

`src/par.cpp` 原实现中，`parallel_for` / `parallel_dynamic` 以“剩余任务数 == 0”提前返回，
但工作线程可能仍在 `nextIdx.fetch_add` 上访问已析构的栈变量，导致偶发
`0xC0000005` / `0xC0000409`（故障模块 `VisionDiscover_AI.dll` / `ucrtbase.dll`）。

修复方式：增加 `active` 计数，工作线程真正退出 `work()` 后才递减；主线程
`while (active.load(acquire) != 0) std::this_thread::yield();` 等待全部线程退出后再销毁捕获变量。
除该文件外，内核算法文件未修改。

验证：修复前 `EDGE_DOP=4` 6 次崩溃 3 次；修复后连续 10 次 0 崩溃。

## 6. 测试结果（本机实测，Release）

`tests/tools/test_shape_match.cpp`：**29 PASS / 0 FAIL / 0 SKIP**

| 分组 | 覆盖内容 |
|---|---|
| 参数/负向 | tmpl/out_model NULL、全白模板无边缘、num_levels<0、angle_extent<0、非法 optimization/metric、CV_32F、img/model NULL、free(NULL) |
| 建模 | 120×120 非对称 “F” 图案创建形状模板 |
| 平移 | 中心 (240,280) 误差 <2px，角度≈0°，score>0.9，capacity=0 查询 |
| 旋转 | OpenCV 旋转 20°，中心误差 <3px，角度≈±20° |
| 多目标/ROI | NumMatches=2 两目标位置正确；ROI 内识别 1 个 |
| 零匹配/彩色 | 无目标图 count=0；8UC3 彩色输入识别 1 个 |
| 性能 | 1080P，warm-up 2 + 10 次 |

实测输出（平移）：`row=279.50 col=239.50 angle=0.05° score=0.9989`；
旋转：`row=259.75 col=259.31 angle=-19.97° score=0.9948`。

回归结果：

| 测试 | 结果 |
|---|---|
| `check_compat_full`（新旧 DLL 逐行 diff） | 38 段哈希，**0 差异** |
| `full_op_test.exe`（全量冒烟） | **88/88 通过，0 失败，无句柄泄漏** |
| `VisionDiscover_AI_tests.exe` | **70 passed / 0 failed** |
| `test_qr.exe` | **26 PASS / 0 FAIL**（1080P 平均 1.904ms） |
| `test_ocr.exe` | **26 passed / 0 failed / 3 skipped**（GPU 轮跳过：链接的 Paddle 为 CPU-only 构建） |

## 7. 性能数据（1080P，120px 模板，±180° 全角度）

| 版本/配置 | 平均耗时 | 说明 |
|---|---|---|
| 修复线程池竞态后（默认） | **7.0~7.2 ms** | 连续 10 次 6.95~7.33ms，0 崩溃 |
| 最近一次完整测试 | 7.135 ms（min 6.650 / max 7.526） | warm-up 2 + 10 次 |
| `VISIONDISCOVER_AI_MATCH_DOWNSCALE=2` | 4.64 ms | 中心偏差 >3px，1 项用例失败，仅作现场提速选项 |
| `VISIONDISCOVER_AI_MATCH_DOWNSCALE=3` | 3.22 ms | 3 项用例失败，精度明显下降 |
| `VISIONDISCOVER_AI_MATCH_MAXLEVELS=2` | 19.37 ms | 反而更慢，弃用 |

默认保持 `InputDownscale=1`，保证亚像素/中心定位精度。

## 8. 可调参数（环境变量）

| 变量 | 默认 | 作用 |
|---|---|---|
| `EDGE_DOP` | 按核数自动（上限 8） | 内核并行度；4 核=3、2 核=1（为抓帧/PLC/UI 预留核数） |
| `VISIONDISCOVER_AI_MATCH_DOWNSCALE` | 1 | 搜索图降采样因子；>1 加速但精度下降 |
| `VISIONDISCOVER_AI_MATCH_MAXLEVELS` | 0（全部） | 限制金字塔层数；实测调小反而更慢 |

## 9. 局限与差异

- `metric` 仅支持 `use_polarity`，不支持 `ignore_global_polarity` / `ignore_local_polarity`。
- 不支持各向异性缩放、透视形变；仅旋转 + 平移。
- 模板图像仅支持 byte（8UC1/8UC3），不支持 uint2/real。
- `Contrast` 未暴露（内核无双阈值对比度参数），`MinContrast` 映射为单一梯度门限。
- 多目标是“模糊覆盖后再搜”的近似实现，密集重叠目标可能受 `MaxOverlap` 影响。
- ROI 取各连通域包围盒，非掩膜级像素级裁剪（与 `reduce_domain` 语义等价，边界略宽）。
- 内核线程池为进程级常驻；算子的模板句柄释放与并发匹配安全，但同一模板实例不保证并行加速。

## 10. 改动文件清单

| 文件 | 说明 |
|---|---|
| `include/VisionDiscover_AI.h` | 新增 `VISIONDISCOVER_AI_SHAPEMODEL`、错误码 -140~-143、3 个导出声明与 HALCON 对齐注释 |
| `operators/shape_match/VisionDiscover_AI_shape_match.cpp` | 新建：建模/匹配/释放封装、参数映射、ROI、多目标、容量协议、异常捕获、桩实现 |
| `tests/tools/test_shape_match.cpp` | 新建：29 项功能/边界/性能测试 |
| `CMakeLists.txt` | EdgeMatchCpp 探测（`VISIONDISCOVER_AI_ENABLE_EDGE_MATCH` / `VISIONDISCOVER_AI_EDGE_MATCH_DIR`）、静态链接、`VISIONDISCOVER_AI_HAVE_EDGE_MATCH` 宏、`test_shape_match` 工具目标 |
| `third_party/visiondiscovery2d/` | 新增：上游仓库源码（Apache-2.0，含 LICENSE）；其中 `EdgeMatchCpp/src/par.cpp` 修复线程池竞态 |
| `docs/SHAPE_MATCH_报告.md` | 本报告 |
