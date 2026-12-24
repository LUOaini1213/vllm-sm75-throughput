# sm_75 推理吞吐分析：GTX 1650 上的 fp16 GEMM 塌陷，与 Tesla T4 上的解码 CUDA graph 捕获上限

[![CI](https://github.com/LUOaini1213/vllm-sm75-throughput/actions/workflows/ci.yml/badge.svg)](https://github.com/LUOaini1213/vllm-sm75-throughput/actions/workflows/ci.yml)

- **做了什么**：在 GTX 1650（`sm_75`，无 Tensor Core）上部署 vLLM 0.28.0 做吞吐压测并逐个排除原因，再到 Colab Tesla T4 上重跑同一份 GEMM 微基准，并补了 4 轮跑前写死判据的实验（前缀复用、AWQ/GPTQ、roofline、SGLang 解码 CUDA graph）。
- **发现一**：GTX 1650 上 fp16 `[M,896]@[896,4864]` 从 M=1 的 99.5 GiB/s 掉到 M=2 的 4.3 GiB/s（0.04×），服务吞吐从并发 1 的 119.5 掉到并发 2 的 11.0 tok/s（10.9 倍）；同一脚本在 T4 上是 0.83×。主要解释是缺 Tensor Core 时 cuBLAS 的 fp16 小 M 路径，但两次运行的 torch / CUDA / 驱动 / 系统也不同，还不是只差一个变量的对照。
- **发现二**：SGLang 0.5.19 按显存档位把 T4 的解码 CUDA graph 上限写死为 8；显式 `--cuda-graph-max-bs-decode 32` 后 batch 32 的 TPOT 从 35.74 降到 10.26 ms（3.48×，旧客户端按内容片段计数的历史近似值）。
- **证据边界**：T4 侧每个数字都有 `results_t4/` 原始文件，CI 里的 `check_claims.py` 逐个回算；GTX 1650 侧（第一～五节）只有 `--enforce-eager` 那一轮的原始 JSON，其余是 2026-09-02 那次运行的 README 转录，原始日志没有留下。
- **English**: vLLM throughput on `sm_75`. On a GTX 1650 (no tensor cores) fp16 GEMM bandwidth drops from 99.5 to 4.3 GiB/s between M=1 and M=2 and serving throughput falls 10.9x at concurrency 2; the same script on a T4 gives 0.83x, but torch/CUDA/driver also differ, so tensor cores are the leading explanation, not a controlled result. SGLang 0.5.19 caps T4 decode CUDA graphs at batch 8; raising the cap cut batch-32 TPOT 3.48x (historical chunk-count client). T4 numbers are pinned to committed files by CI; GTX 1650 numbers are transcriptions.

> **2026-09-18 流式计数更正：**旧 `bench_serving.py` 与 notebook 中 `probe.py` 将每个非空 `delta.content` 计为一个 token，未保存服务端 usage/token IDs。旧表中的 TPOT、tok/s 应读作内容片段计数下的近似间隔和吞吐，不能独立证明严格 token 性能；TTFT 是首个非空内容到达时间。batch32 35.74→10.26 ms 的 3.48 倍仅属于历史近似统计量，4.42 倍旧吞吐还含未解释墙钟停顿，不应作为纯优化收益。新的压测、token ID/usage 核对与本机测试单独保存在 [`streaming_accounting_20260918/`](streaming_accounting_20260918/)，不与历史 T4 测量合并。

> **2026-10-12 客户端完整性更新：** 当前 `bench_serving.py` / `quick_bench.py`
> 共享严格 HTTP/SSE 校验，输出 schema v2。吞吐仅使用服务端最终
> `usage.completion_tokens`；失败或缺失 usage 时不生成吞吐比，退出码为 2。
> 下文表格与 notebook 是历史实验，保留原始数值和旧客户端来源，未用新客户端重测。
> 离线协议反例不能证明旧实测受到影响。详见 [指标边界与验收](docs/serving-integrity.md)。

无需模型/GPU的检查（Python 3.11+，`pip install -r requirements.txt`，Windows / Linux 均可）：
`python -B -m unittest discover -s tests -v`、`python -B verify_historical.py`、`python check_claims.py`、
`python tools_check_notebooks.py`、`python streaming_accounting_20260918/analyze_results.py --check`。
`verify_historical.py` 在浅克隆（`--depth 1`）或 ZIP 里会跳过与 `d933443` 源码的逐字节比对并提示，
哈希校验照做；完整比对需要全历史（`git fetch --unshallow`），CI 用 `--require-git-source` 强制。
当前客户端运行命令与旧输出的区别见上述说明。

> ### 验证状态（2026-11-03 更正措辞）
>
> 第四节把吞吐塌陷归因于「`sm_75` 缺少 Tensor Core 时 cuBLAS 的 fp16 GEMM 小 M 路径病态」。
> 在 **Tesla T4** 上重跑同一份 `gemm_cliff.py`，塌陷没有出现。这支持该归因，
> **但不是只差一个变量的受控对照**：T4 保留了 Tensor Core、GTX 16 系移除了它，
> 同时两次运行的 torch（2.13.0+cu130 对 2.11.0+cu128）、CUDA（13.0 对 12.8）、驱动、
> 系统（WSL2 对 Colab）和 SM 数（14 对 40）也都不同。版本差异表与补成受控对照所需的重跑见
> [`results_t4/corrections_2026-11-03.txt`](results_t4/corrections_2026-11-03.txt)。
>
> | fp16 `[M,896]@[896,4864]` | M=1 | M=2 | 相对 M=1 |
> |---|---|---|---|
> | GTX 1650（**无** Tensor Core） | 99.5 GiB/s | **4.3 GiB/s** | **0.04×** |
> | Tesla T4（**有** Tensor Core） | 106.7 GiB/s | **88.1 GiB/s** | **0.83×** |
>
> GTX 1650 一行是 2026-09-02 运行的转录，原始输出没有留存；T4 一行有原始文件。
> T4 上塌陷消失，三组形状一致（0.83× / 0.85× / 0.86×），两卡 M=1→2 的比值相差约 **20 倍**。
> Tensor Core 的有无是最可能的解释；cuBLAS 版本不同带来的启发式差异尚未排除，
> 要等版本对齐的重跑（需要 GPU，尚未做）。
>
> 反向佐证：T4 上 fp32 在大 M 时衰减**快于** fp16（M=64 时 0.39× vs 0.74×），
> 即「有 Tensor Core 时 fp16 更耐受大 M」，与 GTX 1650 上的表现完全相反。
>
> 复现：`cloud_vllm_verify.ipynb` / `gemm_cliff.py`，Colab T4 一键运行。
> T4 侧三组形状的完整数据：[`results_t4/t4_gemm_control.txt`](results_t4/t4_gemm_control.txt)
>
> **已上报上游：**
> - PyTorch（根因所在）：https://github.com/pytorch/pytorch/issues/195716
> - vLLM（部署陷阱与告警建议）：https://github.com/vllm-project/vllm/issues/54950

## 本仓两条主线

**一、fp16 GEMM 小 M 塌陷（GTX 1650 → Tesla T4 对照）。** 一张移除了 Tensor Core 的
sm_75 卡上，fp16 `[M,896]@[896,4864]` 从 M=1 的 99.5 GiB/s 塌到 M=2 的 4.3 GiB/s（0.04×）；
同为 sm_75、带 Tensor Core 的 T4 上跑同一份 `gemm_cliff.py`，同一比值是 0.83×
（两次运行的 torch / CUDA / 驱动版本也不同，见上）。
vLLM 的 batch 悬崖是这一底层现象的放大。已上报 PyTorch 与 vLLM 上游（链接见上）。
→ 第一～五节

**二、解码 CUDA graph 的捕获上限被框架按显存档位硬编码成 8（Tesla T4，SGLang 0.5.19）。**
显式加一个 `--cuda-graph-max-bs-decode 32`，batch 32 的 TPOT 从 35.74 降到 10.26 ms —— **3.48×**。
同一对照的吞吐口径是 608.0 → 2690.2 tok/s（4.42×），但该分母含一段约 7.8 s 的未解释墙钟停顿，
扣掉后约 857 → 2690.2 tok/s（3.14×）；**对外以 TPOT 口径 3.48× 为准**，两个口径的差与依据见
[`results_t4/corrections_2026-09-13.txt`](results_t4/corrections_2026-09-13.txt)。
**按顶部 2026-09-18 更正，3.48×、4.42×、3.14× 都来自旧客户端的内容片段计数，只是历史近似统计量，不是纯优化收益。**
→ 第 D 节的「（2026-09-08）干预实验做完了，根因坐实」

两条线的关系：第一条是 GTX 1650 上「为什么 batch 一大就崩」，第二条是把同一个问句
搬到有 Tensor Core 的 T4 上之后，剩下的那个台阶来自哪里。

根目录的 `check_claims.py` 是一把纯 CPU 的尺子：它从结果文件与 notebook 的真实输出里
把上面每一个数字重新算一遍，对不上就退出非 0。CI 每次 push 都跑它。

---

在一张 **GTX 1650（4 GiB，Turing sm_75，无 Tensor Core）** 上把 vLLM 0.28.0 跑起来，
压测并发吞吐，过程中发现并定位了一个 **fp16 批量推理吞吐塌陷** 的问题：
服务吞吐在并发 1→2 时掉 **10.9 倍**，底层 fp16 GEMM 的权重带宽掉约 **23 倍**（99.5 → 4.3 GiB/s）。

环境：Windows 11 + WSL2 Ubuntu 24.04.4（内核 6.18.33）· vLLM 0.28.0 ·
模型 Qwen2.5-0.5B-Instruct（hidden 896 / intermediate 4864）。

> **第一～五节的数字是 2026-09-02 那次本地运行的转录。** 除第三节 `--enforce-eager` 那一行
> （[`results_local/gtx1650_sweep_enforce_eager_2026-09-02.json`](results_local/gtx1650_sweep_enforce_eager_2026-09-02.json)）外，
> 原始日志没有留存，表格是当时从终端抄进来的；`check_claims.py` 只能核它们彼此自洽，
> 核不了它们与原始输出一致。缺口清单见 [`results_local/README.md`](results_local/README.md)。

---

## 一、部署：四个真实的坑

vLLM 没有 Windows 轮子，只能走 WSL2。服务起了四次才成功，每次的原因都不一样：

| # | 报错 | 原因 | 处理 |
|---|---|---|---|
| 1 | `Free memory (3.22/4.0 GiB) < desired utilization (0.85, 3.4 GiB)` | Windows 桌面合成器占了 0.78 GiB，4 GiB 卡实际只有 3.22 GiB 可用 | `--gpu-memory-utilization 0.75` |
| 2 | `RuntimeError: UVA is not available` | vLLM 在 WSL 下**默认关闭锁页内存**，而 v0.28 的 `UvaBuffer` 硬依赖它 | 本机内核 6.18.33 ≫ vLLM 要求的 4.19.121，加 `VLLM_WSL2_ENABLE_PIN_MEMORY=1` |
| 3 | `Failed to find C compiler` | Triton 要现场编译内核，WSL 的 Ubuntu 精简镜像没带编译器 | `apt install build-essential` |
| 4 | `Python.h: No such file` | 同上，缺 CPython 开发头文件 | `apt install python3.12-dev` |

启动成功后的关键日志：

```
Using TRITON_ATTN attention backend out of potential backends:
    ['TRITON_ATTN', 'FLEX_ATTENTION']
Available KV cache memory: 1.7 GiB
GPU KV cache size: 148,576 tokens
Maximum concurrency for 2,048 tokens per request: 72.55x
init engine (profile, create kv cache, warmup model) took 102.93 s
```

**`FlashAttention` 连候选列表都没进** —— 它要 sm_80+，这张卡是 sm_75，
vLLM 直接回落 `TRITON_ATTN`。这是「同一份 vLLM，换张卡就是另一套性能」最直接的证据。

---

## 二、异常：并发从 1 变成 2，吞吐掉 10.9 倍

首轮并发扫描（fp16）：

| 并发 | 墙钟 s | 吞吐 tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| 1 | 17.08 | 119.5 | 147.4 ms | **7.20 ms** |
| 2 | **185.53** | **11.0** | 234.2 ms | **180.44 ms** |
| 4 | 93.13 | 22.0 | 317.4 ms | 180.97 ms |
| 8 | 93.27 | 43.9 | 322.6 ms | 181.06 ms |
| 16 | 95.65 | 85.6 | 652.1 ms | 183.89 ms |
| 32 | 98.49 | 165.7 | 751.2 ms | 184.94 ms |

并发 2 跑同样 16 条请求，墙钟是并发 1 的 **10.9 倍**。
服务端自己的日志给出同样的数（`Running: 2 reqs, generation throughput: 11.0 tokens/s`，
`GPU KV cache usage: 0.3%`，`Waiting: 0 reqs`），所以不是客户端的问题。

TPOT 在并发 2→32 之间恒定在 180~185 ms —— **每步耗时与实际 batch 无关**，
这是「有个固定开销在主导」的典型特征。

这一轮本身的 JSON 没有留下来：旧版 `bench_serving.py` 把结果固定写到同名的 `sweep_results.json`
（冻结副本 [`historical/d933443/bench_serving.py.txt`](historical/d933443/bench_serving.py.txt) 第 82 行，
文件名写死、不带时间戳），后跑的 `--enforce-eager` 对照轮把它覆盖了。
2026-10-12 修订后的客户端改写 `sweep_results_v2.json`，不再覆盖这个旧文件名。
留下来的是那个对照轮，已原样收进仓里：
[`results_local/gtx1650_sweep_enforce_eager_2026-09-02.json`](results_local/gtx1650_sweep_enforce_eager_2026-09-02.json)
—— 它并发 1 的 TPOT 19.13 ms 就是下一节表里 `--enforce-eager` 那一行的来源。
来龙去脉与本地这半边还缺哪些产物，写在 [`results_local/README.md`](results_local/README.md)。

---

## 三、定位：逐个排除

| 假设 | 实验 | 结果 |
|---|---|---|
| 压测客户端有 bug | 读服务端自身 metrics | ❌ 服务端报同样的数 |
| KV cache 不够 / 请求排队 | 看 `GPU KV cache usage` / `Waiting` | ❌ 用量 0.3~1.0%，无排队 |
| GPU 降频、过热、功耗墙 | 负载中采样 `nvidia-smi` | ❌ SM 1785 MHz 满血，所有 throttle 标志 Not Active |
| 显存带宽打满 | 同上 | ❌ 显存控制器仅 4% 占用（但 SM 100%）→ 纯算力侧问题 |
| CUDA Graph / torch.compile 只对 batch=1 生效 | `--enforce-eager` 对照 | ❌ batch≥2 两者都是 ~183 ms（CUDA Graph 只在 batch=1 有用，7.20 vs 19.13 ms） |
| 按 `--max-num-seqs` padding | 32 → 4 | ❌ 仍是 180.99 ms |
| 按 KV cache 全表扫描 | 150,288 → 59,856 tokens | ❌ 仍是 180.16 ms |
| 新请求 prefill 插队拖累解码 | 一次性发 N 条、期间无新到达 | ❌ 仍塌陷 |

**纯稳态突发测试**（无新请求到达，稳态就是 batch=N）：

| 一次性并发 | 墙钟 | 吞吐 tok/s | TPOT p50 |
|---|---|---|---|
| 1 | **0.58 s** | 109.5 | 6.98 ms |
| 2 | **7.77 s** | 13.3 | 151.76 ms |
| 3 | 7.79 s | 17.4 | 182.88 ms |
| 4 | 7.81 s | 22.2 | 183.17 ms |
| 8 | 7.81 s | 41.6 | 183.43 ms |
| 16 | **7.81 s** | 80.5 | 183.47 ms |

**墙钟从 N=2 到 N=16 精确锁死在 7.8 秒。** 吞吐线性上升纯粹因为同样时间产出更多 token。

换算成权重读取带宽（0.5B 模型每 step 约读 1 GiB 权重，按 1 GiB ≈ 1 GB 粗算）：

- batch=1：墙钟 0.58 s ÷ 64 token ≈ 9.1 ms/step → **约 110 GB/s**，接近该卡带宽上限
- batch≥2：每步耗时落在 122 ms（墙钟 7.81 s ÷ 64，假设 64 个 token 全部产出）与 183 ms
  （同表 TPOT p50 的上沿 183.47 ms，旧客户端按内容片段计时）之间 → **约 5.5–8.2 GB/s**，
  只有 batch=1 时的 5–7%（与观察到的「显存控制器 4% 占用」同量级）。
  两种算法给出不同的每步耗时，是因为旧客户端数的是内容片段、不是 token（见顶部 2026-09-18 更正），
  所以这里只给区间。

batch=1 是 **GEMV**（矩阵×向量），batch≥2 变成 **GEMM**（矩阵×矩阵）。假设指向 GEMM 内核选择。

---

## 四、定位到 GEMM：无 Tensor Core 的 sm_75 卡上 fp16 GEMM 的小 M 塌陷

脱离 vLLM，直接测裸 PyTorch 矩阵乘（`gemm_cliff.py`，形状取自模型实际层）：

**fp16 · `[M,896] @ [896,4864]`（MLP gate/up）**

| M | 耗时 ms | 权重带宽 GiB/s | 相对 M=1 |
|---|---|---|---|
| **1** | 0.0816 | **99.5** | 1.00× |
| **2** | 1.8708 | **4.3** | **0.04×** |
| 4 | 1.7943 | 4.5 | 0.05× |
| 16 | 1.8349 | 4.4 | 0.04× |
| 64 | 1.7943 | 4.5 | 0.05× |

**fp32 · 同样形状 —— 没有塌陷**

| M | 耗时 ms | 权重带宽 GiB/s | 相对 M=1 |
|---|---|---|---|
| 1 | 0.1411 | 115.0 | 1.00× |
| **2** | 0.1381 | **117.6** | **1.02×** |
| 8 | 0.2159 | 75.2 | 0.65× |
| 16 | 0.3816 | 42.5 | 0.37× |

另两组形状（MLP down、QKV proj）呈现完全一致的模式。

**结论：GTX 16 系是 Turing 架构但移除了 Tensor Core。**
在这张卡上（torch 2.13.0+cu130 自带的 cuBLAS），**fp16 GEMM 的小 M 路径塌陷**（M≥2 即塌到 4~5 GiB/s），
而 fp16 GEMV（M=1）和 fp32 没有这种塌陷。vLLM 的 batch 悬崖是这一底层现象的放大。
同为 sm_75、带 Tensor Core 的 T4 上不塌（见顶部「验证状态」），所以缺 Tensor Core 是最可能的解释；
两次运行的 cuBLAS 版本也不同，这一点要等版本对齐的重跑才能排除。

---

## 五、验证：反直觉的预测

如果这个解释成立，那么**在这张卡上批量推理用 fp32 应该比 fp16 快**。用 `--dtype float32` 重跑：

| 一次性并发 | fp16 吞吐 | **fp32 吞吐** | 提升 | fp32 TPOT |
|---|---|---|---|---|
| 1 | 109.5 | 82.5 | 0.75× | 11.66 ms |
| 2 | 13.3 | **85.2** | **6.4×** | 12.11 ms |
| 3 | 17.4 | **155.9** | **9.0×** | 14.43 ms |
| 4 | 22.2 | **203.1** | **9.1×** | 13.89 ms |
| 8 | 41.6 | **274.5** | **6.6×** | 21.57 ms |
| 16 | 80.5 | **295.4** | **3.7×** | 43.81 ms |

**预测成立，最高 9.1 倍。** 而且 fp32 呈现出教科书式的 continuous batching 曲线：
吞吐 82.5 → 295.4（3.6×），TPOT 11.66 → 43.81 ms 平滑上升 —— 这才是正常的吞吐-延迟取舍。
fp16 只在 batch=1 时有优势。

**代价**：fp32 权重占 2 GiB，KV cache 从 148,576 tokens 缩到 **5,824 tokens**（`--max-model-len 1024`）。
在这张卡上，「批量吞吐」和「上下文容量」之间必须二选一。

---

## 六、复现

本节只覆盖本地 GTX 1650 那一轮（第一～五节）。云端 Tesla T4 的全部实验在文末的
notebook 表里，Colab 一键跑，不需要本地环境。

环境准备没有脚本：在 WSL2 Ubuntu 24.04 里建 `~/vllmbench/.venv` 并装 vLLM 0.28.0
（`serve.sh` / `serve_eager.sh` 会 `cd "$HOME/vllmbench"` 并激活这个 venv，路径要对上），
再加上第一节那张表「处理」列的四条（`--gpu-memory-utilization 0.75`、
`VLLM_WSL2_ENABLE_PIN_MEMORY=1`、`apt install build-essential`、`apt install python3.12-dev`）。

```bash
# 起服务（fp16，四个坑的处理都写在脚本注释里）
bash serve.sh
# 对照组：--enforce-eager，其余参数与 serve.sh 完全一致
bash serve_eager.sh

# 并发扫描。当前是 2026-10-12 修订后的 schema v2 客户端，产出 sweep_results_v2.json，
# 吞吐取服务端 usage，与第二节旧客户端的口径不同（见 docs/serving-integrity.md）
python bench_serving.py
# 前缀复用对照
python bench_serving.py --prefix-test

# 稳态突发测试（一次性发 N 条，期间无新请求到达）。2026-11-03 起同样走 serving_metrics：
# token 取服务端 usage、校验 HTTP/SSE，任一请求失败则退出 2，产出 isolate_results_v2.json。
# 第三、五节那两张突发表是旧版测的，旧版字节冻结在 historical/d933443/isolate.py.txt
python isolate.py

# 裸 GEMM 微基准 —— 根因所在，不需要起服务
python gemm_cliff.py
```

| 文件 | 说明 |
|---|---|
| `serve.sh` / `serve_eager.sh` | 服务启动（含四个坑的处理）/ 关 CUDA Graph 对照组 |
| `bench_serving.py` | 并发扫描，测 TTFT / TPOT / 吞吐，兼前缀复用对照 |
| `quick_bench.py` | 单档定点测 TPOT，用于快速对比两个服务端配置 |
| `isolate.py` | 稳态突发测试，隔离 prefill 插队的影响（旧版：`historical/d933443/isolate.py.txt`） |
| `gemm_cliff.py` | 裸 GEMM 微基准，定位根因 |
| `check_claims.py` | 纯 CPU 校验：把本 README 里的数字从结果文件与 notebook 输出回算一遍 |
| `tools_check_notebooks.py` | notebook 静态检查，六条规则（见文末） |

`--dtype float32` 那一轮（第五节）没有单独的脚本：在 `serve.sh` 的命令行上把
`--dtype half` 换成 `--dtype float32`、`--max-model-len 2048` 换成 `1024`（第五节末尾那条
「KV cache 从 148,576 缩到 5,824 tokens」就是这么来的），再跑同一个 `python isolate.py`。

---

## 附：前缀复用（已在 T4 上完成受控对照）

本地 GTX 1650 那组数据因处于 fp16 GEMM 塌陷状态而**判定无效** —— 解码侧瓶颈把
prefill 的差异完全淹没了。已在 Colab T4（fp16 正常）重做，除 `--enable-prefix-caching`
外两次配置完全一致：

| 场景 | 开 prefix-caching | 关 prefix-caching |
|---|---|---|
| 无共享前缀（对照） | 1225.4 tok/s ・ 57.9 ms | 1009.5 tok/s ・ 60.8 ms |
| **共享前缀 2380 字符** | 989.5 tok/s ・ **79.4 ms** | 967.5 tok/s ・ **122.5 ms** |

- **TTFT 降低 43.1 ms（−35%）**，吞吐仅 +2.3%（噪声量级）。
- 收益出现在 TTFT 而非吞吐，与原理一致：命中 KV cache 省掉的是重复 **prefill**，
  decode 阶段的工作量并未减少。
- 「无共享前缀」两组相差 <3 ms，说明上面 43 ms 的差值来自该特性本身而非运行间噪声。
- 幅度受限于本配置（0.5B 模型 prefill 本就便宜、前缀仅 2380 字符）；
  前缀更长或模型更大时收益应更显著，**但本轮未测，不作外推**。

原始数据：[`results_t4/t4_serving_and_prefix.txt`](results_t4/t4_serving_and_prefix.txt)

---

# 2026-09-05 追加：四轮受控实验

前面的内容到 09-02 为止。这一节是 09-05 补的四轮，每轮的**判据都在跑之前写死**，
结果不管好看不好看都照原样记。全部在同一张 Colab T4 上，压测脚本
当时的 `bench_serving.py` 逐字节未改（历史记录的 `sha256` 前 16 位
`ef5bf10717ecdacf`），这是该轮横向比较的旧客户端口径。当前客户端已修订；
[旧脚本冻结副本](historical/d933443/bench_serving.py.txt) 与
[来源清单](historical/d933443/manifest.json) 保留 `d933443` 的原始字节，
仅供历史审计，不能作为新客户端的性能证明。

## A. SGLang vs vLLM：前缀复用「开 vs 关」同口径对照

之前 vLLM 只有「同一服务内有无共享前缀」的差（TTFT −35%），
而 SGLang 有「特性开 vs 关」的差 —— **两个口径不同，并列比大小是错的**。
于是给 vLLM 补跑了关闭 `--enable-prefix-caching` 的那一组。

同口径（共享前缀场景，开 ÷ 关）：

| | 吞吐 | TTFT p50 |
|---|---|---|
| vLLM | 861.9 → 1016.8 = **1.18×** | 169.2 → 65.5 ms = **−61.3%** |
| SGLang | 540.3 → 832.7 = **1.54×** | 464.9 → 123.6 ms = **−73.4%** |

**但只报收益比会误导**：关闭时 vLLM 的绝对表现明显更好（861.9 vs 540.3 tok/s）。
SGLang 收益比更大，部分原因是它的关闭态基线更差。**两组绝对值必须一起给。**

另一条更清楚的差别 —— **没有**共享前缀可复用时：
vLLM 几乎不收费（TTFT 49.2 → 48.3 ms），**SGLang 要付 45% 的 TTFT 代价**（69.4 → 100.9 ms）。

→ [`results_t4/prefix_control_vllm_vs_sglang_2026-09-05.txt`](results_t4/prefix_control_vllm_vs_sglang_2026-09-05.txt)

## B. 量化：一个被数据推翻的预测

跑之前写下：「T4 是 sm_75，vLLM 的 GPTQ 快速路径 Marlin 要 sm_80 以上，
所以 **GPTQ-Int4 的吞吐可能不如 fp16**。」

**预测错了。** Qwen2.5-1.5B 上，两种 PTQ 在全并发区间都快于 fp16：

| 并发 | fp16 | AWQ | GPTQ-Int4 |
|---|---|---|---|
| 1 | 66.3 | 124.9 (1.88×) | 126.2 (**1.90×**) |
| 8 | 419.6 | 787.2 (1.88×) | 761.2 (1.81×) |
| 32 | 1163.3 | 1703.9 (1.46×) | 1706.8 (1.47×) |

原始预测原文保留在结果文件里，没有事后修改。

**（2026-09-07 追加更正）连前提都是错的。** 当时复盘写的是「前提对、推论错」，查上游后发现前提也不成立：
vLLM **PR #29901「add marlin kernel support for turing (sm75)」2025-12-16 已合并**
（Turing 无 `cp.async` 改同步加载、`m16n8k8` 叠两次模拟 `m16n8k16`、改用 FP16 累加器），
v0.28.0 `marlin_utils.py` 的门槛是 `if device_capability < 75: return []` —— **sm_75 在支持范围内**。

但不过度更正：**「源码支持」不等于「那次运行真的选了 Marlin」**，那次的启动日志没留存，无法回查。
待跑的 notebook 会把启动日志里含 marlin / kernel 的行原样打出来，届时才有结论。
这也意味着 roofline 那轮「残差指向反量化开销」的推断要保留不确定性：走 Marlin（融合反量化）
与走 Exllama（反量化 + cuBLAS）时，残差的含义完全不同。

值得单独讲的取舍：**TPOT 腰斩**（14.89 → 7.7 ms）、**KV cache +13%**，
**但 TTFT 反而变差**（55.2 → 65~69 ms）—— 量化省的是权重读取，prefill 计算量没变、
反量化还要额外开销。

**边界**：量化权重用的是 Qwen 官方已量化版本，**量化过程不是本仓做的**；**QAT 未做**；
精度只有代理指标（与 fp16 的贪心输出一致率），**PPL 与 LongBench 均未跑**。

→ [`results_t4/quant_fp16_awq_gptq_2026-09-05.txt`](results_t4/quant_fp16_awq_gptq_2026-09-05.txt)

## C. 那 GPTQ 为什么反而更快？—— roofline 检验

B 里给的解释「解码受权重读取带宽限制」当时**只是假说、无证据**。这一轮补证据。

不用标称的 320 GB/s，实测可达带宽：copy 241.4 / **read 275.9** / triad 238.9 GB/s。
解码读权重是纯读，用 read 当屋顶。

| 变体 | 权重 | 理论下界 | 实测 TPOT | 实测/下界 |
|---|---|---|---|---|
| fp16 | 2.98 GiB | 11.60 ms | 14.58 ms | **1.26** |
| AWQ | 1.10 GiB | 4.28 ms | 7.20 ms | **1.68** |
| GPTQ-Int4 | 1.10 GiB | 4.28 ms | 7.25 ms | **1.69** |

离散度 1.35 ≤ 跑前写死的阈值 1.6 → **假说成立**。屋顶只算权重、没算 KV cache 与激活，
还能贴到 1.26–1.69 倍，说明 batch=1 解码确由权重读取主导。

**比「成立」更有信息的一条**：权重之比 2.71×，实测 TPOT 之比只有 2.03×，
**只吃到理论访存收益的 75%**；且 fp16 离屋顶更近（1.26×）、量化版更远（1.68×）。
差额方向指向反量化开销 —— **这是从残差反推，不是直接测量**，要坐实需 ncu 级剖析。

顺带测到「带宽受限 → 算力受限」的拐点：并发 1→8 时 TPOT 几乎持平、量化优势稳定约 2×；
并发 16 起 TPOT 抬头、优势收窄到 1.5×。**拐点在并发 8 与 16 之间。**

→ [`results_t4/roofline_decode_2026-09-05.txt`](results_t4/roofline_decode_2026-09-05.txt)

## D. SGLang 一个「凹陷」的根因 —— 以及一次自我更正

先前记录 SGLang 在并发 16 处吞吐塌到并发 8 的 42%，三轮重复 3/3 复现，
当时写成「并发 16 是真实凹陷」。**这个归因是错的。**

**真正的根因：解码 CUDA graph 只捕获到 batch size 8。** 启动日志原文：

```
Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1,
bs=[1, 2, 4, 8], avail mem=1.91 GB
```

batch > 8 没有图可用、回落 eager，**每 token 解码延迟一步跳约 4.8 倍后保持平坦**：

| batch | 8 | 10 | 12 | 14 | 16 | 18 | 32 |
|---|---|---|---|---|---|---|---|
| TPOT p50 (ms) | **6.23** | **29.76** | 29.76 | 28.51 | 31.01 | 31.52 | 31.74 |

台阶在 **8 → 10 之间**，不在 16。之所以表现为「并发 16 凹陷」，是因为吞吐 ≈ batch / TPOT：
8→16 batch 翻倍而 TPOT 涨 4.7 倍 → 吞吐掉一半；16→32 batch 再翻倍而 TPOT 不变 → 吞吐回升。
**「凹陷」是台阶与扫描列表 batch 倍数相除的产物，不是 16 这个数字本身有问题。**

同一轮里排除掉的两条：

- **调度/排队**：并发 8 与 16 的 `#queue-req` 全为 0、`#running-req` 恰等于请求并发、
  `preempt` 0 次 → 排除。
- **chunked prefill**：`--chunked-prefill-size` 取 512 / 2048 / 8192，16/8 比值
  0.46 / 0.48 / 0.58，**凹陷纹丝不动** → 排除。

**未完成**：默认 flashinfer 后端那组服务 420s 内没起来，**不能声称结论适用于默认路径**。

**（2026-09-07 追加更正）上限为什么是 8：不是显存不够，是档位表。**
结果文件里原先写的是「捕获范围被显存卡死：`avail mem=1.91 GB`」，**这个归因是错的**。
SGLang v0.5.19 `python/sglang/srt/arg_groups/memory_hook.py` 按 **GPU 总显存**分档硬编码：

```python
if gpu_mem < 20 * 1024:
    # T4, 4080
    # (chunked_prefill_size 2k, max_bs 8)
    ...
    if decode_cuda_graph_config.max_bs is None:
        decode_cuda_graph_config.max_bs = 8
elif gpu_mem < 35 * 1024:   # A10, 4090, 5090  → 24
elif gpu_mem < 60 * 1024:   # A100(40GB), L40  → 32
elif gpu_mem < 90 * 1024:   # H100, A100       → 256
```

T4 是 15360 MiB，落在第一档，源码注释直接写着 `# T4, 4080`。该文件里**没有**任何按运行时可用显存
下调 `max_bs` 的逻辑，`avail mem=1.91 GB` 只是捕获前的快照。候选桶表
（`cuda_graph_hook.py::generate_decode_cuda_graph_batch_sizes`，`[1,2,4,8,12]+range(16,257,8)+...`）
再按 `bs <= max_bs` 过滤，于是得到 `[1,2,4,8]`。

### （2026-09-08）干预实验做完了，根因坐实

三组配置只差一个参数，判据跑前写死。**三条预测全中，无一需要事后改口径。**

| TPOT p50 (ms) | 4 | 8 | 12 | 16 | 24 | 32 | 捕获的 bs |
|---|---|---|---|---|---|---|---|
| A 默认 | 5.70 | 6.29 | **34.27** | 35.00 | 32.80 | 35.74 | `[1,2,4,8]` |
| B 关解码图 | 34.17 | 32.32 | 33.77 | 33.91 | 34.15 | 36.31 | 无 |
| C 上限抬到 32 | 5.85 | 7.88 | **7.52** | 7.74 | 9.71 | 10.26 | `[1,2,4,8,12,16,24,32]` |

**B 组是决定性的那一条**，因为关图代价按「原本有没有图」精确分裂：

| batch | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| B ÷ A | **6.00×** | **5.14×** | 0.99× | 0.97× | 1.04× | 1.02× |
| A 组有图吗 | 有 | 有 | 没有 | 没有 | 没有 | 没有 |

原本有图的档关掉后慢 5 到 6 倍，原本就没图的档纹丝不动。
关掉一个机制，只有依赖它的部分受影响。**这是因果，不是相关。**

**顺带实测证伪了「显存卡死」**（比读源码更硬）：

| 组 | avail mem | 捕获桶数 |
|---|---|---|
| A 默认 | 2.36 GB | 4 |
| C 抬上限 | **2.36 GB（与 A 相同）** | **8** |
| D 默认后端 | 1.91 GB | 4 |

同显存不同桶数，不同显存同桶数。显存既非充分也非必要条件。

**「未测」也关闭了**：默认 flashinfer 后端这次 **248s 就绪**（上轮 420s 超时是时间不够，不是不兼容），
台阶在同一位置（6.33 → 29.92 ms）。所以结论**不是 Triton + PyTorch 次优配置的产物**。

**一个可直接用的优化**：T4 上只要并发可能超过 8，就该显式设 `--cuda-graph-max-bs-decode`。
框架档位表按「T4 是小卡」给了 8，实测显存完全够捕到 32。

| batch | 12 | 16 | 24 | 32 |
|---|---|---|---|---|
| 吞吐比 C ÷ A | 4.05× | 4.12× | 3.18× | 4.42× |
| TPOT 比 A ÷ C | **4.56×** | **4.52×** | **3.38×** | **3.48×** |

**batch 32 以 TPOT 口径 3.48× 为准，吞吐口径 4.42× 的分母不干净。**
压测每请求输出 128 token、每档跑满 4 轮（`n_req = max(4×并发, 16)`），
所以墙钟应约等于 `4 × (TTFT + 127 × TPOT)`。A_default@batch32 的自洽值是 19.12 s，
实测 26.92 s（+40.8%）—— 多出的 7.8 s 不在解码里（TPOT 35.74 ms 与同组 12/16/24 档同量级）。
按自洽值折算，A 的吞吐是 856.8 而不是 608.0 tok/s，C ÷ A ≈ **3.14×**；
这与同轮 B_nograph@32 实测的 856.6 tok/s 吻合。
另外三个直接看表就能看出的矛盾（不用任何反推）：A 组吞吐 batch 24 的 670.0 > batch 32 的 608.0；
B32 ÷ A32 的吞吐比 1.41× 与同表 TPOT 比 1.02× 打架；默认后端 D32 的 945.6 tok/s 同样远高于 608.0。
逐格偏差表与全部依据：[`results_t4/corrections_2026-09-13.txt`](results_t4/corrections_2026-09-13.txt)。
**按顶部 2026-09-18 更正，这张表的吞吐与 TPOT 都由旧客户端按非空内容片段计数得出，
表里所有比值（含 3.48× 与 4.42×）只是历史近似统计量，不能当作纯优化收益引用。**

**仍未做**：vLLM 侧反向复现（把捕获桶砍到 `[1,2,4,8]`）。在跑出来之前只能说
「这是 SGLang 上的因果实证」，**不能说「这是图捕获分桶的通用机制」**。
另有一处未解释：C 组 batch 8 反而比 A 慢（7.88 vs 6.29 ms），单次测量，未复现，不下结论。

顺带更正参数名：v0.5.19 里 `--disable-cuda-graph` / `--cuda-graph-max-bs` 已是弃用别名，
正式名为 `--cuda-graph-backend-decode {full,breakable,tc_piecewise,disabled}` 与 `--cuda-graph-max-bs-decode`。
旧的 `--disable-cuda-graph` 会**同时关掉 prefill 图**，作为对照组会引入混杂变量。

→ [`results_t4/dip_rootcause_2026-09-05.txt`](results_t4/dip_rootcause_2026-09-05.txt)
→ 因果实证原始数据：[`results_t4/dip_causal_2026-09-08.txt`](results_t4/dip_causal_2026-09-08.txt)
→ 09-07 两条更正的完整依据：[`results_t4/corrections_2026-09-07.txt`](results_t4/corrections_2026-09-07.txt)
→ 09-13 对 batch 32 吞吐分母的更正：[`results_t4/corrections_2026-09-13.txt`](results_t4/corrections_2026-09-13.txt)
（旧结果文件里的测量数据一律不改，更正另立新文件；文字只加过指向更正的提示、改过个别措辞，受哈希约束的文件每次改动都记在 [`docs/serving-integrity.md`](docs/serving-integrity.md)）

## 复现

仓内共 11 份 notebook，可直接在 Colab（T4）打开跑，每份第 1 节都列了该框架的环境阻塞与修法。
下表逐份说明，**并注明哪几份没有跑出数据**：

| notebook | 做什么 |
|---|---|
| `cloud_vllm_verify.ipynb` | fp16 GEMM 塌陷的 T4 对照验证（第一屏那张表的来源） |
| `cloud_sglang_v2.ipynb` | SGLang vs vLLM 受控对照（含 SGLang 在 Colab 的四个依赖阻塞修法） |
| `cloud_sglang_vs_vllm.ipynb` | 上一份的 v1，**未跑出数据**：卡在 CUDA Toolkit 版本，五个环境坑的记录见 [`results_t4/sglang_attempt_notes.md`](results_t4/sglang_attempt_notes.md) |
| `cloud_vllm_prefix_control.ipynb` | vLLM 前缀复用开/关，补齐口径 |
| `cloud_quant_matrix.ipynb` | fp16 / AWQ / GPTQ-Int4 |
| `cloud_roofline_decode.ipynb` | 带宽屋顶检验 |
| `cloud_sglang_repeat.ipynb` | 离群值重复 3 轮 |
| `cloud_dip_rootcause.ipynb` | 凹陷根因四实验 |
| `cloud_dip_confirm.ipynb` | CUDA graph 根因的**因果实证**（默认 / 关解码图 / 上限抬到 32）+ 补跑默认后端 |
| `cloud_dip_confirm_executed.ipynb` | 同上，**带 2026-09-08 那次的真实输出**（四组启动日志、捕获的 bs 列表、逐档 TPOT） |
| `cloud_cross_vllm_graph.ipynb` | 在 vLLM 上反向复现同一机制 + 核对 Marlin 前提，已自检，**尚未跑出结果** |

## 下一步

2026-09-07 做了一轮上游调研，产出 36 条候选并分四层排序，见
[`docs/下一步_优化方向调研_2026-09-07.md`](docs/%E4%B8%8B%E4%B8%80%E6%AD%A5_%E4%BC%98%E5%8C%96%E6%96%B9%E5%90%91%E8%B0%83%E7%A0%94_2026-09-07.md)。
这轮调研的直接产物就是上面那两条更正 —— **不是新实验查出来的，是去读上游源码查出来的**。

报告里也写明了在 sm_75 上**做不了**的方向及其依据（KV cache fp8、FlashAttention、
SGLang 投机解码的 sm_75 内核缺失等），以及哪些结论我打开源码核过、哪些只是检索报告。
检索原始输出**未经逐条核验**，已移出当前版本（见提交 d933443），结论以报告为准。

---

## 两把在 CI 里跑的尺子

都是纯 CPU、纯标准库，不需要 GPU —— 这仓的数据全是 T4 云端产物，GPU 那部分本来就进不了 CI，
能进的是「日志解析 + 数字回算」。

**`check_claims.py`** 把 README 里的数字重新算一遍：从 `cloud_dip_confirm_executed.ipynb`
的真实 cell 输出和 `results_t4/*.txt` 里各解析一次四组数据，先断言两个来源逐格一致
（防转写抄错），再断言每格 `墙钟 × 吞吐 ÷ 请求数 = 128 token/请求`，
再用 `4 × (TTFT + 127 × TPOT)` 反推墙钟并给出逐格偏差 —— A_default@4、A_default@32、
D_default_backend@4 三格超阈值，它们在脚本里是**具名白名单**，每一条都要写明理由，
而且白名单里的格子如果哪天不再离群，脚本同样会红（防止白名单变成挡箭牌）。
最后把 README 与结果文件里的每个比值、以及第一屏那张 GEMM 对照表逐个回算。
把 README 里的 `4.42×` 改成 `4.50×`，`python check_claims.py` 立刻退出 1。
2026-11-03 起它还核三件事：第一屏一览里的 99.5 / 4.3 / 0.04× / 119.5 / 11.0 / 10.9 / 0.83× / 35.74 / 10.26 / 3.48×
都能从结果文件或 README 正文的表回算；第三节由突发表换算出的 122 / 183 ms 与 5.5–8.2 GB/s；
以及超出证据的「只差 Tensor Core 一个变量」类措辞（禁用词表见脚本里的 `OVERCLAIMS`）不再出现，版本差异与「转录」说明必须在场。

另有两道门：`streaming_accounting_20260918/analyze_results.py --check` 从原始证据重建
`streaming_accounting_20260918/evidence/summary.json` 与 `streaming_accounting_20260918/RESULTS.md` 并逐字节比对；CI 还 grep 所有受版本控制的文本文件，
出现本机用户目录路径（`/mnt/c/Users/…`、`C:\Users\…`）就失败。

**`tools_check_notebooks.py`** 是 notebook 静态检查，六条规则各对应一次真实踩坑
（嵌套引号吞掉字符串、非法 `%` 格式符、正则缺捕获组配 `group(1)`、循环里的宽 `except` 等）。
不带参数时默认量仓内**全部** `*.ipynb`。它抓出过的一个真实 bug：
`cloud_sglang_vs_vllm.ipynb` 的 `print("\n".join(errs[-12:]))` 里，
那个 `\n` 被展开成了真换行，字符串断成两行 —— 正是它第 1 条规则针对的那种坑。
这个 bug 从 2026-09-02 提交（commit 3ac55fb）躺到 09-13 才被发现，因为脚本的默认文件表当时硬编码成两个文件名，
11 份 notebook 只量了 2 份。

2026-10-12 合进来的另一条工作流 [`.github/workflows/offline-integrity.yml`](.github/workflows/offline-integrity.yml)
还跑两样：`tests/` 下的离线协议单测，以及 `verify_historical.py` 对历史文件与旧客户端冻结副本的字节校验，
详见 [`docs/serving-integrity.md`](docs/serving-integrity.md)。
