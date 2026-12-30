# MiniCPM5-2B 双平台推理优化

在 **天数 BI-V150** 和 **曦云 C500** 上，用 Triton、vLLM 和 FlagGems 优化长上下文推理。项目来自 FlagOS 赛季二赛道二。

两张卡的优化重点不同。天数侧减少注意力内核重复读取 KV 和更新 softmax 的开销。曦云侧按矩阵大小选择 BF16 或 INT8，并减少采样时的全词表排序。

[优化路线](notes/design.md) · [探针与消融](experiments/README.md) · [逐轮数据](experiments/runs.csv) · [函数索引](notes/source-map.json) · [离线复算](verify.py)

## 相对本地原版，吞吐提高了多少？

| 单卡 | 输入长度 | 原版 → 优化版总吞吐（tok/s） | 达到原版的倍数 | 对照条件 |
| --- | ---: | ---: | ---: | --- |
| 天数 BI-V150 | 4K | 1,879.96 → 3,891.68 | **2.07×** | 默认前缀缓存 → 关闭前缀缓存 |
| 天数 BI-V150 | 16K | 861.99 → 3,386.78 | **3.93×** | 同上 |
| 曦云 C500 | 4K | 3,943.60 → 11,665.22 | **2.96×** | 跨实例，主机内存均为 64 GiB |
| 曦云 C500 | 16K | 6,185.07 → 10,834.41 | **1.75×** | 同上 |

总吞吐包含输入和输出 token。表中倍数用优化版总吞吐除以本地原版总吞吐。天数采用整包复测组（`repeat`）。缓存设置和机器实例的差异会影响对比，单项优化的效果可参考下方同机实验。4K 每轮 256 个请求，16K 每轮 128 个请求，均并发 64、输出 1,024 tokens，四轮去首轮。[测试条件与精度](experiments/README.md#端到端对照)

## 从瓶颈到验证

1. **定位耗时。** 分开观察混合批次和纯 Decode。天数 4K 混批窗口中，Prefill 内核占可见 GPU 内核时间的 29.71%。C500 的 BF16 4K 混批窗口中，投影占 67.95%。
2. **按负载选路径。** 天数让同组查询头复用 KV，长序列 Decode 减少重复缩放。曦云按矩阵行数切换 BF16 与 INT8，融合 Gate/Up 和 SiLU，并优化 Top-P 采样。
3. **先核对数值，再看服务。** 天数检查 65 组注意力输入和 20 组 Decode 输入。曦云对照固定前缀的下一词预测，再用整模测试筛选候选配置。一次 8 warps 试验让局部耗时下降约 12%–13%，整模吞吐却低了 0.74%，因此没有采用。

## C500 上，哪些改动带来了吞吐提升？

在同一张卡上逐步切换五组配置，从 BF16 下投影分块到大矩阵四投影 INT8，4K 总吞吐从 **10,672 增至 11,571 tok/s（+8.42%）**，16K 从 **9,934 增至 10,873 tok/s（+9.45%）**。相邻两组中，增幅最大的一步是对大矩阵 MLP 投影启用 INT8。

![C500 五组配置的 4K 与 16K 吞吐均值和观测范围](notes/c500.png)

两种输入长度均使用 128 个请求、并发 64、输出 1,024 tokens，关闭跨请求前缀缓存。横轴以首组为 100，数字为总吞吐量（tok/s）。每组跑四轮，点和横线分别表示后三轮均值和取值范围。[查看绘图数据](notes/figure-recompute.json)

## 从哪里读代码

| 问题 | 实现 |
| --- | --- |
| 混合批次里哪些请求能走优化路径？ | [形状检查与分流](vllm-plugin-FL/vllm_fl/ops/prefill_attention.py#L20) |
| 长 KV 如何减少重复缩放，同时保留数值回退？ | [分页 GQA 内核](vllm-plugin-FL/vllm_fl/ops/prefill_gqa_kernel.py#L213) |
| 何时启用 INT8，如何处理小矩阵？ | [MetaX 投影适配](vllm-plugin-FL/vllm_fl/dispatch/backends/vendor/metax/patches/__init__.py) · [矩阵乘法](FlagGems/src/flag_gems/runtime/backend/_metax/ops/mm.py) |
| Top-P 如何缩小排序开销？ | [采样实现](vllm-plugin-FL/vllm_fl/dispatch/backends/vendor/metax/patches/topk_topp_sampler.py) · [排序算子](FlagGems/src/flag_gems/ops/sort.py) |

## 仓库内容与研究方向

- [实验目录](experiments/README.md)收录 88 轮性能数据、注意力与量化探针记录、固定前缀数值对照、GPU 剖析摘要和量化探针代码。
- [技术笔记](notes/design.md)说明分流条件、数值回退和运行环境。[研究方向](notes/design.md#研究方向)包括同实例对照、长上下文注意力优化和量化阈值验证。
- 两个框架目录保留 9 个运行文件及各自许可证，沿用上游路径。原始服务日志、模型权重和逐题文本不随仓库发布。

## 本地核验

运行 `python verify.py`，用 Python 标准库校验 9 个源码及配置文件，复算四个吞吐倍数、五组配置的均值与范围、探针误差和内核耗时变化。无需 GPU。

本仓库按上游目录结构保留关键文件，方便对照阅读。完整服务还依赖对应厂商镜像、框架源码和模型权重。上游授权见 [FlagGems](FlagGems/LICENSE) 和 [vllm-plugin-FL](vllm-plugin-FL/LICENSE)。
