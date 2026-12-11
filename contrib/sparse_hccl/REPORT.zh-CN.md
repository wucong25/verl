# verl v0.9.0 稀疏 HCCL 迁移与性能报告

更新日期：2026-12-11。对应核心代码提交：`0afb5f0bbca85434be9583d5bc0017d52497f835`。

## 结论与验收状态

已将稀疏权重同步集成到 verl v0.9.0，保持 vLLM、vllm_ascend v0.30.0 源码不改。DeepSeek V4 top32 适配放在独立的 [model_adaptation](model_adaptation/README.md) 目录。

正式安装版本的第二轮完整 resharding 测得 **6.364 秒 vs 31.900 秒，5.012 倍加速**，四个 rollout rank 的参数均与全量 HCCL 结果逐位一致。但首轮只有 **1.662 倍**，且第二轮仅略高于 5 倍。因此目前只能确认“该版本已有一次实际更新、热缓存条件下超过 5 倍的结果”，**尚不能宣布稳定达到至少 5 倍，也不能声称冷启动达到 5 倍**。

此前候选实现的 5.436 倍是独立实验，不替代正式安装版本验收。本文不启动新的性能优化；保留当前已完成结果，供后续继续验证。

## 测试环境与实际更新

| 项目 | 配置 |
| --- | --- |
| verl | v0.9.0，`483b8a009ba3a97563edee3a19887e4862b8094a` |
| vllm_ascend | v0.30.0，`c09d3e20b9c45c80b34ae3781440d90904a44023` |
| vLLM | `ced6857afa0ea7b2e3f0846a62e1394e90f156077` |
| PyTorch / torch-npu / CANN | 2.10.0 / 2.10.0.post7 / 9.2.1 |
| 原始权重 | `/mnt/share/deepseekv4_top32` |
| 异卡拓扑 | TP8 源端：设备 0–7；TP4 rollout：设备 8–11 |
| 对照 | `HCCLCheckpointEngine` 全量权重同步 |
| 稀疏配置 | diff 默认批次 256 MiB，gather 批次 256，bucket 512 MiB，在途上限 8，设备快照 |
| 推理配置 | BF16、ND、eager、无量化；PP/EPLB/NZ/fused MC2 未纳入验证 |

训练更新来自 MindSpeed/Megatron-Core 与独立 DeepSeek 模型适配的一次真实 GSM8K 前向、反向和 AdamW 更新。使用 128 个 next-token pairs，学习率 `1e-6`，betas `(0.9, 0.999)`，eps `1e-8`，weight decay `0.01`；不是手工生成稀疏 mask，也没有冻结参数来制造稀疏率。

早期更新曾发现 TP 副本梯度归约不一致；修正 sequence-parallel 标注后生成 `real-update2`。八个 rank 各检查 856 项副本，均无不一致。实际重放使用这份修正后的更新。记录见 训练日志?`artifacts/mindspeed-llm-step2.log`?、更新汇总?`artifacts/real-update2-summary.json`? 和 逐 rank 元数据?`artifacts/real-update2/`?。

这次更新采用 CPU FP32 master 的流式单步 AdamW，逐参数优化器状态在该步后释放。它支撑真实更新重放，不等于可恢复的长期训练器。当前也未完成 DeepSeek V4 在 verl 原生 MindSpeedEngine builder 中的完整训练接入。

## 计时边界与公平性

计时包含：原生 TP8 参数导出、差异检测、重分片 gather、HCCL 发送、TP4 接收及写回，以及设备执行完成。以源端最大耗时作为结果；全量路径的导出和 gather 同样在计时内。不是单独通信算子微基准。

计时不包含：初次模型加载、快照初始化、优化器执行、从磁盘读取保存的训练更新、最终参数哈希校验，以及 PPO/Ray 管理生命周期。每次独立启动从原始权重开始，只重放一次真实更新；不是对同一快照反复发送零差异。

每轮固定先稀疏、后全量，未随机化顺序；编译缓存没有清空。首次新源码执行与后续执行应分开报告。缓存文件时间戳可以证明有新文件，但不足以把全部耗时差归因于编译。

## 完整 resharding 结果

加速比为 `全量耗时 / 稀疏耗时`。下表均为真实更新重放；列出的成功运行均完成四个 rollout rank 参数哈希一致性校验。候选版本与当前正式安装版本分开解释，不混合取平均。

| 实现与轮次 | 稀疏 / 秒 | 全量 / 秒 | 加速比 | 原始数据 |
| --- | ---: | ---: | ---: | --- |
| 正式安装版本，第 1 轮 | 19.7652 | 32.8477 | 1.6619× | installed5x-1?`artifacts/reshard-real-installed5x-1.json`? |
| 正式安装版本，第 2 轮 | 6.3642 | 31.8995 | 5.0124× | installed5x-2?`artifacts/reshard-real-installed5x-2.json`? |
| cutfirst 候选，热缓存单次 | 5.9171 | 32.1645 | 5.4358× | cutfirst?`artifacts/reshard-real-fastcheck-cutfirst-b256-k512-1.json`? |
| foreach 候选，热缓存单次 | 6.2142 | 31.9488 | 5.1412× | foreach?`artifacts/reshard-real-fastcheck-foreach-b256-k512-1.json`? |
| minimal/checkedbounds 候选首次执行 | 12.3241 | 31.7829 | 2.5789× | minimal?`artifacts/reshard-real-minimal-checkedbounds-b256-k512-1.json`? |
| fastcheck 候选首次执行 | 17.1337 | 31.9645 | 1.8656× | fastcheck?`artifacts/reshard-real-fastcheck-b256-k512-1.json`? |

正式版本两轮均改变 `5,477,213,689` 个元素，传输侧变化率约 `9.3134%`，载荷 `31,402.27 MiB`、62 个 chunk。稀疏率小不代表总时间同比缩短：还需要扫描完整参数、维护快照、处理索引、重分片和接收端写回。

正式第二轮超过阈值的余量很小，未做置信区间分析，不应把它解释为跨运行、跨模型和跨配置的性能保证。

## 瓶颈证据与已实施优化

| 项目 | 正式第 1 轮 / 秒 | 正式第 2 轮 / 秒 |
| --- | ---: | ---: |
| 完整稀疏 resharding | 19.7652 | 6.3642 |
| diff/export 主机区间 | 6.5617 | 4.0334 |
| enqueue/backpressure 主机区间 | 7.2498 | 0.1706 |
| gather 调用累计，30 次 | 2.5863 | 1.5443 |
| queue flush 累计 | 10.1187 | 1.9785 |

这些主机区间存在嵌套、异步提交和流水重叠，**不能直接相加，也不能当成纯 NPU kernel 时间**。第 2 轮的 diff/export 仍占较长主机区间；第 1 轮额外排队等待明显，但现有数据不足以精确拆分编译、接收端执行和同步等待各自的贡献。

当前核心代码采用以下改动：

1. **差异导出批处理。** 在全局字节预算内按 dtype 分组，保持原始参数顺序；位级比较保留 signed zero 等精确语义。用 `torch._foreach_copy_` 批量刷新快照，值收集改为整数视图的 `index_select`。
2. **调整同步顺序。** cutfirst 在值 gather 前取回切分边界，减少串行等待；并未消除完整参数扫描成本。
3. **减少 gather 与通信开销。** 按 dtype 保持载荷格式，使用连续缓冲的 `all_gather_into_tensor`，将索引与值打包，并以有上限的后台发送队列重叠导出和传输。
4. **优化接收端写回。** 使用整数视图 `index_put_` 写入 NaN staging buffer，复用 vLLM 0.30.0 的原生校验与加载接口。对于不支持的输入保留原生回退路径；不修改 vLLM 文件。
5. **独立 expert 适配。** DeepSeek 适配根据 TP 布局裁剪并映射索引，将校验状态和边界合并取回；保留参数存储，校验通过后才写入。

历史实验还尝试过更大 bucket、更深流水和其他 scatter 实现，并非都更快；保留其原始结果，不把它们作为当前实现性能证据。单个算子变快或某个源端 profile 变短，必须由完整 resharding 重放重新验证。

## 正确性与资源限制

- CPU 测试?`artifacts/installed5x-cpu1.log`?：29 项通过。
- NPU diff?`artifacts/installed5x-diff-npu1.log`?：通过，多 dtype、导出缓冲复用、快照及位级差异语义。
- NPU 通用写回?`artifacts/installed5x-generic-npu1.log`?：通过，包含 NaN/越界拒绝、重复名称、chunk 顺序、signed zero 和 infinity。
- 四 rank expert 测试?`artifacts/installed5x-expert-npu1.log`?：通过，包含 TP 映射、边界、重复索引、存储身份及错误前不写入。
- 两轮正式 E2E 的 `bitwise_equal=true`，四个参数哈希完全相同，详见各轮 JSON。哈希检查在计时外。
- 21 个核心文件与已测试源码的 SHA256 一致，记录见 源码清单?`artifacts/patch-5x-manifest.json`?。核心 lint/format 检查通过。

源端 rank 0 的持久快照为 `16,173,787,836` 字节，约 15.06 GiB；正式两轮峰值分配分别约 39.50 GiB、39.22 GiB。模型总权重约 117.71 GB，主模型 HF 参数条目 7,343，MTP 不在本次重放范围内。该方案以额外显存和完整差异扫描换取较少传输，不能据此推断更小显存卡也可运行。

完整测试日志中的进程退出和共享内存清理提示仍需与数值正确性分开看待；单凭退出码为零不能证明所有后台资源均已回收。

## 复现及后续验收

具体环境布局、CANN/ATB source 命令和重放命令见 [README](README.md#reproduction-layout)。测试脚本保留实测的 `/mnt/share/w0848261` 路径。模型、实际更新的 safetensors 和框架 checkout 不入 Git；JSON 元数据不能替代这些外部输入。

正式稳定验收仍需：在相同源码、权重、实际更新和计时边界下检查后续独立运行；同时报告首轮与热缓存结果，保留未达标运行，校验全部四个 rank 的哈希，并确认峰值内存和资源清理。不能只选最快一次、把候选结果算作正式结果，或用合成稀疏率代替真实训练更新。

本报告及代码使用了 AI 辅助，尚未代表人工逐行审查或上游 PR 验收。
