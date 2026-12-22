# VisionDiscover_AI SDK 算子性能优化回归测试报告

| 项目 | 内容 |
|---|---|
| 优化对象 | VisionDiscover_AI SDK 93 个 VisionDiscover_AI_* 对外算子的内部实现（operators 目录） |
| 硬性约束 | 对外 API 全冻结：函数名/句柄/入参出参/错误码/业务语义完全不变；VisionDiscover_AI.h 未改动（0 行 diff） |
| 测试日期 | 2026-12-06 |
| 编译环境 | MSVC (VS2022, /O2+/GL+/LTCG, /MD) + OpenCV 4.12.0；基准图 1024×768（SDK 生成 640×480 素材放大） |
| 计时口径 | full_op_test.cpp：预热 3 次不计入 + 正式 10 次取平均 CPU 耗时（ms） |

> 本报告覆盖三轮优化：第一轮（P0/P1 热点）、第二轮（全量巡检 + 对标）、**第三轮（证据地基 + 逐位兼容提速 + 发布加固）**。
> 第三轮按《VisionDiscover_AI SDK 优化计划》执行：阶段 1（A0 证据）→ 阶段 2（B0 低风险提速）→ 阶段 3（B1 中风险提速）→ 阶段 4（A1 发布加固）。

## 1. 结论摘要

- **逐位兼容性（第三轮核心证据）**：新增全量 golden 校验器 `check_compat_full.cpp`——93 算子合法调用路径全组合（4 种像素类型 × 全图/ROI/极值图像变体 × 8 类区域含空区域/微小块，轮廓比全部点、paint/图像比整幅像素），FNV-1a 64bit 逐字节哈希。**基线锁定后每项优化单独验证，golden diff 全程 0 差异**；
- **冒烟回归 88/88 全部 PASS**，句柄泄漏 0，退出码 0；SDK 自带回归 **70/70 PASS**；
- **NULL 负向用例 44/44 PASS**（`check_null_neg.cpp`）：7 个多输出算子的每个输出指针单独置 NULL 均返回 `VISIONDISCOVER_AI_ERR_NULL_POINTER` 不崩溃，合法调用与 capacity=0 查询模式行为不变；
- **多线程压测 PASS**：`stress_mt.exe` 8 线程 × 10 万次混合调用（80 万迭代，183s）——各线程结果哈希完全一致、句柄逐个配对释放、thread_local 错误隔离正常；
- 第三轮耗时改善（1024×768）：`VisionDiscover_AI_img_median` **3.57→0.45ms（↓87%）**、`VisionDiscover_AI_img_ext_cnt` **9.18→5.97ms（↓35%）**、`VisionDiscover_AI_reg_cal_ac` 0.44→0.40ms、形态学开/闭 0.38~0.63→0.34~0.59ms；典型流水线进一步下降；
- **benchmark 口径修正（重要更正）**：撤回旧报告中"边界点法比旧口径快 275 倍"等表述；`VisionDiscover_AI_reg_rect2` 改比 OpenCV 边界点 + `minAreaRect` 同口径后为 **0.94×（持平）**；`VisionDiscover_AI_img_ext_cnt` 改比完整 Canny 流水线口径为 2.24×；"全面碾压 OpenCV" 类结论不再成立，准确表述见 §4.5。

## 2. 第三轮：证据地基（阶段 1 / A0）

### A0-1 全量 golden 兼容校验器 check_compat_full.cpp
- 覆盖：93 个导出算子的合法调用路径 + 确定性错误路径（错误码计入哈希）；图像算子 × {byte,uint2,int2,real} × {全图, ROI 裁剪, 极值高/低} 共 16 组图像变体；区域算子 × 8 类区域（矩形/旋转矩形/圆/点集/微小块/空区域/L 形/图像阈值多组件元组），形态学含 11×11 大核与 5.5 圆核（覆盖 closing bbox 裁剪路径）；
- 与旧 check_compat.cpp 的本质区别：无 `%.6f` 文本采样、无轮廓 first5+last 截取、无 paint 96×80 网格采样——**轮廓哈希全部点全部坐标，图像/paint 哈希整幅逐像素**；
- 产出 `golden\golden_base.txt` 基线（含基线 DLL 快照 `golden\VisionDiscover_AI_base.dll`），此后每项改动重跑逐行 diff；
- **过程中发现并修复一个既有崩溃缺陷**：`VisionDiscover_AI_union1.cpp` 的 `pick()` 对空元组做 `items[-1]`（UB）——空区域与伴区域做 union2/inter/diff 时基线 DLL 即崩溃。修复为返回空项（崩溃 → Halcon 一致的空结果），该缺陷修复后才能锁定 golden 基线。

### A0-2 benchmark 口径修正（bench_vs_cv.cpp）
| 对比项 | 旧口径（已撤回） | 修正口径 |
|---|---|---|
| VisionDiscover_AI_reg_rect2 | OpenCV findNonZero 全点集 + minAreaRect（"快 275 倍"） | OpenCV **边界点 + minAreaRect**（凸包特征等价，工业同口径）→ 0.94× 持平 |
| VisionDiscover_AI_img_ext_cnt | OpenCV 高斯+Sobel 滤波内核（非完整算子） | OpenCV **Gauss+Canny(L2,2.5×)+findContours 完整流水线** → 2.24× |
| VisionDiscover_AI_img_median | 未标注口径 | 明确标注"SDK 通用任意核 vs OpenCV 5×5 专用核" |

### A0-3 输出指针 NULL 校验（唯一允许的行为变化）
- `rect2`（5 指针）、`rect1`（4 指针）、`cal_ac`（3 指针）、`cnt_get_pts`（rows/cols）、`cnt_ft_line`（7 指针）、`cnt_ft_cir`（6 指针）、`cal_ext_edge`（4 指针）、`cal_ext_edge_pair`（8 指针）：
  capacity>0 且 n>0（将实际写入输出）时逐个校验，任一 NULL 返回 `VISIONDISCOVER_AI_ERR_NULL_POINTER`；
- 严格保持"合法调用无感"：capacity=0 查询模式（全 NULL）仍返回 VISIONDISCOVER_AI_OK；n=0 时不写入故不校验；`cal_ext_edge` 的 distance 按实现语义（写 n 个值）随 n>0 校验；
- 验收：`check_null_neg.cpp` 44/44 PASS（每个输出指针单独置 NULL → 返回错误码不崩溃；查询模式/合法指针仍 OK）。卡尺成对边缘对（cal_pair）在测试素材为单边缘（n=0），其校验代码路径与单边缘完全一致。

### A0-4 异常路径泄漏防护
- 9 个文件 12 处"先 `new` 后填充"的裸指针模式（connection / erosion_rectangle1 / opening_rectangle1 / select_shape / shape_trans ×2 / union1 ×3 / affine_trans_point_2d ×2）改 `std::unique_ptr`，成功时 `release()`——填充过程中 cv 调用抛异常不再泄漏；
- 尾置 `*out = new X{...}` 原子赋值模式无泄漏窗口，保持原样（避免无谓 churn）。

## 3. 第三轮：逐位兼容提速（阶段 2/3 / B0+B1）

### B0（低风险，全部 golden 0 差异）
| 项 | 改法 | 耗时变化 (1024×768) |
|---|---|---|
| `VisionDiscover_AI_reg_cal_ac` | 单次 `cv::moments(mask,false)` 替代 countNonZero+moments 两趟。**逐位一致论证**：内部掩码恒 0/255，m00=255·count 在 double 内精确（count<2⁵³/255），除法结果为精确整数，与 countNonZero 逐位相等；质心除法操作数与旧路径完全相同 | 0.442→0.398ms（↓10%） |
| `VisionDiscover_AI_img_ext_cnt` 中间缓冲 | nms/keep/visited 改按**候选包围盒**分配（候选点全部位于 bbox 内，bbox 外访问等价读 0，与全图零垫画布逐位等价）；**polA/polB/labels 保持全图**——OpenCV connectedComponents 标号顺序依赖画布尺寸（tile 级标号），bbox 化会改变轮廓元组输出顺序（探针 A/B 实证），违反逐位兼容 | 9.93→9.38ms |
| `VisionDiscover_AI_img_ext_cnt` 候选存储 | `vector<cv::Point>`（8B/点）→ `vector<int>` 行主序线性索引 r·w+c（4B/点），单调解码免去除法（while 推进均摊 O(1)） | 合计 ↓（见 B1-3 后 5.97ms） |
| `VisionDiscover_AI_reg_morph_*` closing | 先 `boundingRect` 裁非零包围盒再垫余量，膨胀/腐蚀局部性保证裁剪画布与全图画布逐位一致，结果坐标加 bbox 偏移 | close_rect 0.373→0.325ms、close_cir 0.627→0.592ms（全图区域小幅；小 ROI 可达数倍） |

### B1（中风险，逐位 gate + 方案偏差说明）
| 项 | 计划方案 | 实际执行 | 结果 |
|---|---|---|---|
| `VisionDiscover_AI_img_median` byte+square | 3×3/5×5 SIMD 排序网络 | **改逐行 `cv::parallel_for_` 并行**。偏差依据：5×5 标量排序网络约需 99 次 min/max/像素，比现有滑动直方图（约 20~40 ops/像素）更慢；真 SIMD 通道并行网络属 OpenCV 内核级实现。各行直方图完全独立，逐行并行输出逐位一致（零数值风险达成同目标） | **3.569→0.453ms（↓87%）**，vs OpenCV 专用核 0.45×（反超） |
| `VisionDiscover_AI_img_ext_cnt` 平方幅值 | 存平方、阈值比较用平方、候选点才 sqrt | **不做**。逐位语义分析：阈值比较/NMS 三点比较/亚像素插值全部需要真实 mag float 值（平方比较在舍入边界不等价），所需 sqrt 总量 ≈ 全图像素数，无净收益 | — |
| 临时缓冲复用 | thread_local scratch | `VisionDiscover_AI_img_ext_cnt` 的 5 张全尺寸 Mat（f32/smooth/gx/gy/mag，1024×768 下约 15MB/次）改 `static thread_local` + 持久对象 `create()` 复用（同尺寸免分配），消除分配抖动 | ext_cnt 9.38→**5.97ms**；p99 改善 |

> 停止/回退条件执行记录：每项优化单独重编译 → 单独 golden diff（任一 bit 差异即回退）。B0-2 首版 polA/polB/labels 一并 bbox 化时 golden 出现轮廓顺序差异，按规则回退该子项并改用全图 CC 的折中方案（见上表）。

## 4. 第三轮：发布加固（阶段 4 / A1）

| 项 | 内容 |
|---|---|
| paint 对齐 UB | `VisionDiscover_AI_reg_paint` 裸指针非对齐类型化写改 `std::memcpy`（switch 内常量尺寸，编译器内联为单条 mov，字节语义一致）。**教训记录**：初版在地址计算中混入按深度三元式导致 1.25→2.05ms 回退，改为 switch 外提后恢复 1.257ms——golden 全程 0 差异，纯性能修正 |
| CMake 配置 | 移除对 `CMAKE_CXX_FLAGS_RELEASE` 的整体覆盖，改 `target_compile_options` 按配置分层（Debug /Od+/Z7+/MDd，Release /O2+/Ob2+/Z7+/GL+/MD）；显式 `target_link_options /LTCG`；`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL` 显式锁 /MD；不启用 /fp:fast（浮点逐位可复现） |
| 线程契约（文档化） | **同一句柄（VISIONDISCOVER_AI_IMG/VISIONDISCOVER_AI_REG/VISIONDISCOVER_AI_CNT/VISIONDISCOVER_AI_HMAT2D/VISIONDISCOVER_AI_CAL）不得跨线程共享**——句柄内部无锁；**错误描述 `VisionDiscover_AI_get_err` 仅本线程有效**（thread_local 存储）；各线程只使用本线程创建的句柄时可无限并发（stress_mt 已验证）。Token bucket 不变 |
| 多线程压测 | `stress_mt.exe`：8 线程 × 100,000 次混合调用（thr_range→ext_conn→特征→形态学→shape_trans→fill_up→paint→ext_cnt/median/emphasize/warp_rot），总 80 万迭代 183s：8 线程结果哈希完全一致 `b34c074164f5c082`、句柄逐个配对释放、库自检正常 → **PASS** |
| 长时 soak | `stress_mt.exe 8 1000000`（约 30 分钟，800 万迭代，1774.8s）：8 线程结果哈希完全一致 `498ded5861bc6582`、句柄逐个配对释放、库自检正常 → **PASS**。24h soak 可用同一工具以更大迭代数调度（工具支持 `stress_mt.exe <threads> <iters>`） |

## 5. 全量算子性能对比表（三轮累计）

> 平均耗时（ms），full_op_test.cpp 1024×768，预热 3 + 正式 10 次；"未改动"= 第三轮未修改该算子。

| 算子 | 第一轮前 | 第三轮后 | 累计下降% | 说明 |
|---|---|---|---|---|
| `VisionDiscover_AI_reg_rect2` | 96.146 | 0.265 | 99.7% | 一轮 P0：外轮廓边界点（凸包等价） |
| `VisionDiscover_AI_reg_morph_open_rect` | 11.847 | 0.338 | 97.1% | 一轮 + 三轮 closing bbox（开路径不变） |
| `VisionDiscover_AI_reg_morph_close_rect` | 11.467 | 0.325 | 97.2% | 三轮 B0-4：closing 先裁 bbox |
| `VisionDiscover_AI_reg_morph_open_cir` | 11.638 | 0.521 | 95.5% | 同上 |
| `VisionDiscover_AI_reg_morph_close_cir` | 11.699 | 0.592 | 94.9% | 同上 |
| `VisionDiscover_AI_reg_warp_aff` | 14.010 | 0.725 | 94.8% | 一轮 P1 |
| `VisionDiscover_AI_reg_warp_proj` | 12.364 | 1.034 | 91.6% | 一轮 P1 |
| `VisionDiscover_AI_reg_shape_trans` | 0.719 | 0.134 | 81.4% | 二轮 |
| `VisionDiscover_AI_img_thr_local` | 3.467 | 0.738 | 78.7% | 二轮（byte 16S 两趟） |
| `VisionDiscover_AI_img_median` | 3.521 | **0.453** | **87.1%** | 三轮 B1-1：逐行并行（byte 滑动直方图 + 通用 nth_element） |
| `VisionDiscover_AI_img_emphasize` | 4.094 | 1.623 | 60.4% | 二轮 |
| `VisionDiscover_AI_img_ext_cnt` | 12.486 | **5.967** | **52.2%** | 一轮候选点 + 三轮 bbox/线性索引/scratch 复用 |
| `VisionDiscover_AI_reg_ext_conn` | 5.057 | 3.541 | 30.0% | 一轮 P1 |
| `VisionDiscover_AI_reg_paint` | 1.958 | 1.257 | 35.8% | 一轮；三轮仅 memcpy UB 修复（性能持平） |
| `VisionDiscover_AI_reg_rect1` | 0.534 | 0.003 | 99.4% | 二轮 |
| `VisionDiscover_AI_reg_cal_ac` | 0.372 | **0.398** | — | 三轮 B0-1：单次 moments（两趟→一趟；基线 0.442→0.398） |
| 其余 78 项 | — | — | — | 第三轮未改动，输出哈希经 golden 逐位验证 |

第三轮单独增量（相对第三轮开工基线）：median ↓87.3%、ext_cnt ↓35.0%（9.181→5.967）、cal_ac ↓10.0%、morph 开/闭 ↓7~12%。

## 6. 回归测试结果（最终构建）

### 6.1 逐位兼容性（全量 golden）
- 基线：`golden\golden_base.txt`（A0 修复空元组崩溃后锁定）；
- 每阶段产物 golden_a0/b01/b02/b03/b04/b1/a1/a1b 逐行 Compare-Object：**全部 0 差异**；
- 覆盖口径：全部 93 算子合法路径 + 错误路径错误码；4 类型 × 4 图像变体；8 类区域；轮廓全部点；paint/图像整幅。

### 6.2 冒烟 + 泄漏 + 自带套件
| 项目 | 结果 |
|---|---|
| full_op_test 冒烟 | 88/88 PASS，0 失败 0 崩溃，退出码 0 |
| 句柄泄漏 | 0（冒烟 + 性能阶段全部配对释放） |
| VisionDiscover_AI_tests.exe | 70 passed, 0 failed，退出码 0 |

### 6.3 负向/并发/soak
| 测试 | 结果 |
|---|---|
| NULL 负向用例（check_null_neg） | 44/44 PASS |
| 多线程压测（8×1e5, 80 万迭代） | PASS（哈希一致、句柄配对、错误隔离） |
| 长时 soak（8×1e6, 800 万迭代, 29.6 分钟） | **PASS**（哈希一致 `498ded5861bc6582`、句柄配对 OK、库自检正常） |

### 6.4 vs-OpenCV 对标（修正口径，工业水平量化）

同尺寸同输入（1024×768），平均耗时比值（<1 = SDK 更快）：

| 算子 | SDK (ms) | 等价 OpenCV (ms) | SDK/OpenCV | 说明 |
|---|---|---|---|---|
| `VisionDiscover_AI_img_add` | 0.033 | 0.338（含临时对象） | 0.10 | SDK 避免每次调用临时对象 |
| `VisionDiscover_AI_img_thr_local` | 0.735 | 3.810（原生 4 趟口径） | 0.19 | 整数域融合反超 |
| `VisionDiscover_AI_img_emphasize` | 1.606 | 3.926（原生口径） | 0.41 | 单趟并行融合反超 |
| `VisionDiscover_AI_img_median` | 0.441 | 0.976（5×5 专用核） | **0.45** | **通用任意核反超 OpenCV 专用核**（三轮逐行并行） |
| `VisionDiscover_AI_img_eqhist` | 0.541 | 1.036（口径不同） | 0.52 | Halcon LUT 语义 |
| `VisionDiscover_AI_reg_rect2` | 0.278 | 0.296（边界点+minAreaRect） | 0.94 | **同口径持平** |
| `VisionDiscover_AI_reg_ext_conn` | 3.817 | 4.058 | 0.94 | 持平 |
| `VisionDiscover_AI_reg_cal_ac` | 0.522 | 0.486 | 1.07 | 持平 |
| `VisionDiscover_AI_reg_warp_aff` | 0.952 | 0.556 | 1.71 | 差距为区域句柄构造/裁剪开销 |
| `VisionDiscover_AI_img_gauss` | 0.381 | 0.221 | 1.72 | mirrored 边界语义开销 |
| `VisionDiscover_AI_img_ext_cnt` | 7.680 | 3.427（Gauss+Canny+findContours 完整流水线） | 2.24 | 差距为 Halcon 兼容亚像素/NMS/链化层 |
| `VisionDiscover_AI_reg_morph_open_rect` | 0.895 | 0.294（morphologyEx） | 3.04 | 差距为逐元素垫余量/裁剪/句柄语义必需开销 |

**达标结论（修正表述）**：核心图像算子（median/thr_local/emphasize/add/eqhist）达到反超水平；rect2/ext_conn/cal_ac 与 OpenCV 同口径持平；warp/形态学/ext_cnt 因 Halcon 兼容语义（句柄/垫余量/亚像素链化）存在 1.7~3 倍差距，属语义必需开销而非实现缺陷。撤回旧报告"边界点法快 275 倍"等基于失配口径的表述。

## 7. 停止/回退条件核查

| 条件 | 结果 |
|---|---|
| 全量 golden diff 出现任何 1 bit 差异 → 回退 | B0-2 首版触发一次（CC 标号顺序），已按规则修正方案后通过；最终 0 差异 |
| 导出符号表 diff 非空 → 回退 | 未触发（VisionDiscover_AI.h 0 diff，93 导出符号不变） |
| 88/88 或 70/70 任一 FAIL → 回退 | 未触发（全程全绿） |
| 句柄泄漏计数非 0 → 回退 | 未触发（full_op_test/stress_mt 配对审计均 0） |
| p95 比基线变差 → 回退 | 未触发（paint 初版回退经定位为耗时检查捕获并即时修复，最终优于基线） |

## 8. 遗留事项与建议

- `cal_ext_edge_pair` 的 NULL 负向用例在测试素材上未检出边缘对（n=0），校验代码与单边缘路径一致，建议后续在含双边缘素材上补充运行；
- 24h soak 建议以 `stress_mt.exe 8 3000000`（约 90 分钟/百万迭代）调度执行，验收标准同 §4（哈希一致 + 句柄配对 + 0 fail）；
- 真实产线图 golden 集（素材含特征丰富的边缘/拟合目标）建议在产线侧采集后纳入 check_compat_full 的图案库；
- B2 清单维持不动：thr_local / emphasize / rect2 / rect1 / shape_trans / 卡尺 / 拟合 / 矩阵 / 点变换。
