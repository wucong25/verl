# 模型无关的专家权重导出

训练侧不再通过 `qwen3_moe`、`.mlp.experts.` 或
`gate_proj/up_proj/down_proj` 名称选择快速导出路径。
原 `_qwen3_expert_delta` 已移出 `delta_export.py`，由
`verl/workers/engine/megatron/utils/sparse_mapping.py` 提供共享布局适配器。

- 依据 Bridge 的确切 `GatedMLPMapping` / `RowParallelMapping` 类型及输出形状生成坐标描述。
- 支持没有 `permute_dims` 的 `AutoMapping` 行并行代理；拒绝自定义子类、转置、adapter 和不匹配的形状，保留通用 probe 转换。
- 单参数与批量专家导出共用坐标描述；通信、批量扫描和 Ascend 接收端内核保持不变。
- 内部参数 `fast_qwen3_experts` 改为 `fast_expert_mapping`，公开启动参数不变。

“模型无关”指训练侧按 mapping 能力选择转换，不意味着任意 mapping 都能加速。
分组快速路径仍要求连续 BF16 权重和 WORLD 聚合组。
Ascend 补丁中的 Qwen3 TP linear 接收内核仍有自己的适用限制，本次没有修改该补丁。

## 正确性验证

```bash
python -m pytest -q \
  tests/checkpoint_engine/test_sparse_mapping_on_cpu.py \
  tests/checkpoint_engine/test_vllm_weight_transfer_on_cpu.py \
  tests/checkpoint_engine/test_sharded_delta_on_cpu.py
```

实测 **65 passed**（37 项新增、28 项原有，21.31 秒）。新增测试调用 Bridge 实际转换实现，
仅在 CPU 上替换通信和 BF16 无需执行的反量化步骤，逐项比较稀疏索引、计数及权重值。
覆盖 TP1/2/4、任意 HF 权重名、EP union 槽位、空更新、参数 storage 重新绑定、PP 占位和不支持布局的回退选择。
测试依赖 Megatron-Bridge；未安装时该测试文件跳过。

## TP4 / PP2 性能复测

对照为提交 `822d881b411d39a5bbaf8a43b19eed2242ded8dd`，实验为本次重构。
同机顺序运行新版本、旧版本，两版各 6 步，均退出 0；第 3–6 步取均值。

- Qwen3-30B-A3B；MindSpeed 训练 TP4 / PP2 / EP1，占 8 张 NPU。
- 推理 TP4，两个副本，使用另外 8 张 NPU。
- 相同 Ascend 补丁、packed sparse、grouped export、保留 KV cache 和 eager 配置。
- GSM8K，seed 42，固定 256 token、ignore EOS、hash reward，确保非空权重更新。
- 两版使用独立运行目录，前一组清理后再启动后一组。

| 指标（秒） | 重构前 | 重构后 |
|---|---:|---:|
| 权重同步总耗时 | 4.1401 | 4.3005 |
| 训练侧导出 | 1.0428 | 0.8249 |
| 聚合及发送排队 | 1.9073 | 2.4521 |
| 发送剩余等待 | 0.2254 | 0.2064 |
| 整步训练 | 25.1751 | 23.9518 |

同步均值增加 **3.9%**。四个稳态样本分别为：

- 重构前：3.671 / 4.488 / 3.523 / 4.878 秒。
- 重构后：3.824 / 4.621 / 3.629 / 5.128 秒。

本轮未观察到导出路径退化，但不能用四步样本证明性能完全等价，也不能把导出和整步耗时的下降都归因于重构。
两版平均变化元素数分别为 281,657,331 和 279,647,993，实际训练更新并非逐元素相同。
新版本接收端每步每 rank 的通用回退次数仍为 48；稳态 HCCL 接收中位数约 0.14 秒，
专家写入中位数为 0.91–1.19 秒，没有出现大面积回退。
分段 CPU 与 NPU 时间存在重叠，不能简单相加。

本轮没有重新测全量 HCCL，也没有增加完整 actor/rollout 权重逐位一致性检查。
其他模型的实际训练性能仍需各自 E2E 验证；本次使用任意名称的 mapping 差分测试验证训练侧解耦。

原始数据：[新旧性能](mapping-refactor-results.json)、
[接收端分段](mapping-refactor-stage-costs.json)、
[实测源码 SHA256](mapping-refactor-source-manifest.json)。
JSON 中 `baseline` 为重构前，`direct` 为重构后。SHA256 对应 LF 换行源码。

复现时在两版分别执行 README 中的计时命令，将 `TOTAL_TRAINING_STEPS=4` 改为 `6`，
两版都使用 `CHECKPOINT_BACKEND=vllm_sparse_hccl`，比较第 3–6 步。
本次修改与验证使用了 OpenAI Codex 辅助。
