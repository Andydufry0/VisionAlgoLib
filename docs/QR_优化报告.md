# 二维码算子 (VisionDiscover_AI_img_qr) 实现与优化报告

> 对标 Halcon 数据码算子链：`create_data_code_2d_model('QR Code')` → `find_data_code_2d` → `clear_data_code_2d_model`。
> 实现库：ZXing-C++（Apache-2.0，源码内置于 `third_party/zxing-cpp`）。
> 本算子不参与 `check_compat_full` golden 哈希校验，由 `tests/tools/test_qr.cpp` 独立验证。

## 1. 接口与约束

```c
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_img_qr(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, int capacity,
                              double* out_boxes, char* out_text, int* out_count);
VISIONDISCOVER_AI_EXTERN_C int VisionDiscover_AI_qr_release();
```

| 约束 | 落实方式 |
|---|---|
| C ABI | `extern "C"` 声明（`VISIONDISCOVER_AI_EXTERN_C`），导出名经 `dumpbin` 验证 |
| capacity=0 查询 | 仅回填 `out_count`，输出缓冲区可为 NULL |
| capacity>0 校验 | 逐个校验 `out_boxes` / `out_text` / `out_count`，不足返回 `VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL` |
| 调用方内存 | 文本按 `VISIONDISCOVER_AI_QR_TEXT_MAX`(1024B) 定长步长写入调用方缓冲区，库不返回堆指针 |
| 异常隔离 | 全部入口 `try { ... } VISIONDISCOVER_AI_CATCH_ALL()`，C++ 异常不出 C 层 |
| 多线程 | 全局 `std::mutex` 串行化解码临界区 |
| 条件编译 | 无 `third_party/zxing-cpp` 时编译桩实现，返回 `VISIONDISCOVER_AI_ERR_QR_NOT_AVAILABLE`，SDK 正常构建 |
| 零结果 | 返回 `VISIONDISCOVER_AI_OK` 且 `out_count=0` |

## 2. 与 HALCON 参数对齐

| HALCON | 本库 | 说明 |
|---|---|---|
| `Image`（byte，1/3 通道） | `VISIONDISCOVER_AI_IMG`（8UC1/8UC3） | 一致 |
| `DataCodeHandle` | 无需句柄（ZXing 无模型） | `VisionDiscover_AI_qr_release` 幂等 |
| `SymbolXLDs` / `ResultHandles` | `out_boxes` 4 角点 | 简化为中心线四边形 |
| `DecodedDataStrings` | `out_text` + `out_count` | 一致 |
| `(row,col)` 坐标 | `(col,row)` 4 角点 | 按项目 OCR 约定；换算 `gen_rectangle2` 见 `VisionDiscover_AI.h` |
| 成功返回 `H_MSG_TRUE=2` | `VISIONDISCOVER_AI_OK=0` | 按 `!=0` 判错 |

只识别 QR Code（不启用 Data Matrix / 一维码），与 `find_data_code_2d` 的 `'QR Code'` 模型对应。

## 3. 实现要点

1. **图像直通**：`cv::Mat` 数据直接构造 `ZXing::ImageView`（8UC3→BGR，8UC1→Lum），无中间拷贝。
2. **ROI 多连通域**：逐连通域取包围盒裁剪解码，角点加区域偏移映射回原图绝对坐标；空元组返回 0。
3. **两阶段降采样**：面积 > 1.2MP 时先按 1/2 解码，命中即返回；未命中再全分辨率兜底，兼顾速度与小码召回。
4. **格式收窄**：`setFormats(QRCode)`、`tryHarder=false`、关闭 ZXing 内部二次降采样（已自行降采样），减少无效扫描。
5. **结果稳定化**：按 (row, col) 行优先排序后回填。

## 4. 测试结果（本机实测）

`tests/tools/test_qr.cpp`：**26 PASS / 0 FAIL / 0 SKIP**

覆盖：空指针 4 类、negative capacity、空图、CV_32F、release 幂等、纯白图零结果、
查询/输出模式、容量不足、内容正确性、4 角点结构、单 ROI、多连通域 ROI、空 ROI、
灰度输入、90° 旋转、双码图、真实图调用安全、1080P 性能。

功能用例使用 OpenCV `QRCodeEncoder` 合成已知内容 `HELLO-QR-123`，可断言文本与坐标：
`(72,72)(408,72)(408,408)(72,408)`，顺时针、col 在前。

## 5. 性能迭代（1080P，含 400px 二维码，warm-up 2 + 10 次）

| 版本 | 手段 | 平均耗时 |
|---|---|---|
| V0 | 全分辨率直接解码 | 6.57 ms |
| V1 | 自行 1/2 降采样 + 全分辨率兜底 | 2.02~2.15 ms |
| V2 | 关闭 ZXing 内部二次降采样 | **1.76~1.87 ms** |
| 对比 | 先转灰度再解码 | 2.34 ms（更慢，弃用） |
| 对比 | 1/3、1/4 降采样 | ~1.9 ms（无收益，弃用） |

最终稳定在 **1.7~2.0 ms**，较初版约 **3.5×**。ROI 场景直接裁剪，通常 < 1ms。

## 6. 真实样本说明

`tests/data/qr_01.jpg`（iPhone 包装盒）中的二维码带 Apple Logo 遮挡，属装饰性图形：
ZXing 与 OpenCV `QRCodeDetector` **均无法解码**（OpenCV 返回空串）。这属于素材本身不可解码，
不是算子缺陷；因此测试程序对该图仅做“调用安全”诊断，不要求返回结果。

## 7. 可调参数（环境变量）

| 变量 | 默认 | 作用 |
|---|---|---|
| `VISIONDISCOVER_AI_QR_PRESCALE` | 大图自动 2 | 降采样因子，1=关闭 |
| `VISIONDISCOVER_AI_QR_TRY_HARDER` | 0 | 弱图/低对比度可开，速度下降 |
| `VISIONDISCOVER_AI_QR_TRY_INVERT` | 0 | 浅码深底（反色码）开启 |
| `VISIONDISCOVER_AI_QR_DOWNSCALE` | 0 | ZXing 内部降采样，默认关闭 |
| `VISIONDISCOVER_AI_QR_GRAY` | 0 | 先转灰度再解码，实测更慢 |

## 8. 局限与后续

- 仅支持 QR Code，不支持 Micro QR / Data Matrix / 一维码（可按需扩展 `Barcodes` 格式掩码）。
- 单图调用，不支持 HALCON image array 批量；批量由调用方循环。
- 不返回模块尺寸、纠错级别、结构化附加等高级结果（HALCON 可通过 `get_data_code_2d_results` 获取）。
- 极端小码（模块 < 2px）在 1/2 降采样阶段可能漏检，已由全分辨率兜底覆盖。

## 9. 改动文件清单

| 文件 | 说明 |
|---|---|
| `include/VisionDiscover_AI.h` | 新增 QR 错误码 -130/-131/-132、`VISIONDISCOVER_AI_QR_TEXT_MAX`、2 个导出声明与 HALCON 对齐注释 |
| `operators/qr_zxing/VisionDiscover_AI_qr_zxing.cpp` | 新建：ZXing 解码、ROI、两阶段降采样、容量协议、异常捕获、桩实现 |
| `tests/tools/test_qr.cpp` | 新建：26 项功能/边界/性能测试 |
| `CMakeLists.txt` | ZXing 探测与静态链接、PCH 关闭、仅 QR 源文件 C++20、test_qr 目标 |
| `third_party/zxing-cpp/` | 新增：ZXing-C++ 源码（Apache-2.0，含 LICENSE） |
| `tests/data/qr_01.jpg` | 新增：真实包装图样本（装饰码，仅诊断） |
