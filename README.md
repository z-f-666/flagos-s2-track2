# MiniCPM5-2B 双平台推理优化

在 **天数 BI-V150** 和 **曦云 C500** 上，用 Triton、vLLM 和 FlagGems 优化长上下文推理。项目来自 FlagOS 赛季二赛道二。

两张卡的优化重点不同。天数侧减少注意力内核重复读取 KV 和更新 softmax 的开销。曦云侧按矩阵大小选择 BF16 或 INT8，并减少采样时的全词表排序。

[技术笔记](notes/design.md) · [源码索引](notes/source-map.json) · [实验数据](notes/throughput.json) · [离线核验](verify.py)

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

## 本地核验

运行 `python verify.py`，用 Python 标准库校验 9 个源码及配置文件，重算吞吐均值和图中首尾两组的增幅。无需 GPU。

本仓库按上游目录结构保留关键文件，方便对照阅读。完整服务还依赖对应厂商镜像、框架源码和模型权重。上游授权见 [FlagGems](FlagGems/LICENSE) 和 [vllm-plugin-FL](vllm-plugin-FL/LICENSE)。
