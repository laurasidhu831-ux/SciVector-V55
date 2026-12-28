# V55 转换耗时 / Conversion time

[中文使用指南](USAGE_CN.md) · [English guide](USAGE_EN.md) · [首页 / Overview](README.md)

三张 1536 × 1024 的 8 位 RGB PNG 各跑一次。两版的两份底稿、最终 SVG、15 轮筛选记录和最终检查记录在这三张图上逐字节相同。整图耗时包括启动、权重检查、推理、矢量化和筛选，不含安装、编译和队列等待。原版为此前的内部构建，使用同机上一轮的秒级日志，含末尾一次成品复制。加速版从命令启动计到退出。这里只报告这次观察值，其他输入和机器的耗时会不同。

Each build processed each of the three 1536 × 1024 RGB PNGs once. Both drafts, the final SVG, all 15 selection records and the final audit matched byte for byte on all three inputs. Times include startup, model checks, inference, vectorization and refinement. They exclude installation, builds and queue time. The previous internal build on this machine was logged to the nearest second and included a final output copy. The preview was timed from process launch to exit. Times vary with the hardware and input.

| 图例 / Example | 原版 / Previous | 加速版 / Preview | 倍速 / Speedup | 节省时间 / Time saved |
| --- | ---: | ---: | ---: | ---: |
| 膜通道与跨膜运输 / Membrane transport | 190 s | 134.3 s | 1.41× | 29.3% |
| 囊泡的连续明暗 / Vesicle shading | 163 s | 118.9 s | 1.37× | 27.1% |
| 分泌通路中的密集细节 / Dense secretory pathway | 889 s | 383.6 s | 2.32× | 56.9% |
| **合计 / Total** | **1242 s** | **636.7 s** | **1.95×** | **48.7%** |

Apple M1 Pro · 32 GB · macOS 26.4.1 · Python 3.12.14 · Node.js 26.7.0 · Rust 1.97.1 · release

两版还分别通过 Sharp 与 resvg 做了原大和半倍渲染。三张图共 12 对渲染，新旧版本在各自引擎内的像素完全相同。另在临时副本改变填充色、移动路径并调整渐变色。每项修改都改变了显示，撤销后回到相同像素。

Sharp and resvg each rendered both builds at native size and half size. All 12 before-and-after pairs had identical pixels within each engine. Changing a fill, moving a path and changing gradient colors on scratch copies each changed the rendered result. Undoing the edits restored the original pixels.

## 改动范围

- 轮廓评分按扫描行算交点，保留原来的 4 × 4 子像素采样、叠放顺序和渐变取色。
- 两套 V52 权重各自推理。固定网络的输出只在单张图的转换期间复用。轮廓输入、参考图和拟合设置一致时才复用曲线结果。
- 渐变拟合对同一组像素只计算一次明暗和颜色范围。相同 SVG 和渲染设置的临时像素缓存上限为 48 MiB。缓存只用于比较，成品仍是矢量图。
- 同时最多运行两个 Rust 候选，按原顺序评估。大于 2,097,152 像素时依次执行。可设置 `SCIVECTOR_RUST_WORKERS=1` 减少内存需求。

大面积渐变、密集细节仍可能耗时，局部色带、接缝或细线偏差也可能保留。图片中的文字不能直接变成可编辑文本。

## What changed

- The contour scorer computes intersections once per scanline. It keeps the original 4 × 4 sampling, paint order and gradient evaluation.
- Both V52 checkpoints run separately. The fixed networks share predictions within a single conversion. Curve reuse requires identical geometry, reference image and fitting settings.
- Gradient fitting computes luminance and color limits once per sample set. A temporary 48 MiB cache holds repeated renders for the same SVG and render options. The final SVG remains vector graphics.
- Up to two Rust candidates run concurrently. Evaluation order is unchanged. Images over 2,097,152 pixels use one worker. Set `SCIVECTOR_RUST_WORKERS=1` to reduce memory use.

Broad gradients and dense details can still be slow. Check for banding, seams and missing fine lines. Text in an image cannot be converted directly to editable text.

## 复验 / Reproduce

源码包的 [assets](assets/) 目录包含三张原图和参考输出。运行前先按使用指南安装源码和配套权重，确保输出目录不存在。下面以囊泡图为例。另两张图可把 `gradient` 改为 `channel` 或 `network`。这个例子同时比较输出与原版的字节。

The [assets](assets/) directory in the source archive contains the three inputs and reference SVGs. Follow the installation guide for the source and weights. Use a fresh output directory. The example times the vesicle and compares the output to the previous SVG. Replace `gradient` with `channel` or `network` to check the others.

```sh
time python v55.py assets/gradient/source.png out/gradient
cmp assets/gradient/v55.svg out/gradient/v55.svg
shasum -a 256 out/gradient/v55.svg
```

| 图例 / Case | v55.svg SHA-256 |
| --- | --- |
| channel | `91d1e1179873393feb205dc8ba26181166130558e63ba80325d039f2363e8104` |
| gradient | `647cc059811112ca6ee530b768f0a25a3669ca8081da7b6efa9ba45bc374b0f0` |
| network | `197996ba2e3fb74d17c1497eb95c9acd72c31d8de454f71f49b0d72f9180d98d` |

复现环境的差异可能影响 SVG 字节。Different platforms or renderers may change the output bytes.
