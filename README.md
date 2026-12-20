# Qwen4-Omni

> **English Summary**
>
> **Qwen4-Omni** grafts the native streaming audio encoder (`AuT`, 648M, 12.5 Hz) and audio decoder (`Talker` 3.32B MoE + causal `Code2Wav` 216M) extracted from `Qwen/Qwen3-Omni-30B-A3B-Instruct` onto a **100% frozen** `Qwen/Qwen4-35B-A3B-FP8` backbone using ~200 MB of newly trained cross-generation alignment weights (`leezhuuu/Qwen4-Omni-35B-A3B-Bridge`).
> - **Zero-degradation multimodal alignment**: Includes both a zero-LoRA projection-only variant (`17.31M` parameters, 0 bytes modified on the base model) and a switchable `0.02%–0.04%` BF16 audio LoRA (`100%` base IQ/vision retention when disabled).
> - **Layer-20 hidden-state speech bridge**: Aligns Qwen4 Layer-20 4-stream residual hidden states (`8192-d`) to Qwen3-Omni Layer-24 space (`2048-d`, `88.08%` val cosine), cutting unseen closed-loop Whisper-large-v3-turbo back-transcription error from `6.47%` (text-only) to `0.65%` and transferring real prosody (`14.05 Hz` F0 shift / `1.37 dB` energy shift).
> - **Sub-second streaming kernel**: Custom zero-overhead dual-autoregressive decoding loop delivers cloud `TTFT 86–170 ms`, first audio packet `TTFA 440 ms`, and `RTF 0.881` at 24 kHz.
> - **Hardware footprint**: Full stack (`Qwen/Qwen4-35B-A3B-FP8` + 4 extracted speech shards ~8.5 GB + KV cache) takes `~68–70 GB` VRAM (`~62 GB` for audio understanding only); verified on single **RTX PRO 6000 (96GB)** and single **H100 (80GB)**.

---

**Qwen4-Omni** 是一项面向开源社区的跨代权重移植与流式对齐实验：在 **100% 冻结** `Qwen/Qwen4-35B-A3B-FP8` 原厂权重的前提下，从 `Qwen/Qwen3-Omni-30B-A3B-Instruct` 仅按需剥离 4 个分片中的原生语音编码器（`AuT`）与语音解码器（`Talker + Code2Wav`），通过约 **200 MB** 的轻量级新训桥接权重（[`leezhuuu/Qwen4-Omni-35B-A3B-Bridge`](https://huggingface.co/leezhuuu/Qwen4-Omni-35B-A3B-Bridge)），为 `Qwen4-35B-A3B-FP8` 补齐原生「听、看、实时流式说」能力。

## 目录

- [核心特性](#核心特性)
- [整体架构与权重来源](#整体架构与权重来源)
- [实测显存开销](#实测显存开销)
- [对齐方案与客观评测](#对齐方案与客观评测)
  - [输入端对齐：零 LoRA 纯投影与可开关音频 LoRA](#输入端对齐零-lora-纯投影与可开关音频-lora)
  - [输出端对齐：第 20 层隐状态蒸馏桥与纯文本发声对比](#输出端对齐第-20-层隐状态蒸馏桥与纯文本发声对比)
  - [流式语音推理性能](#流式语音推理性能)
  - [私有真麦盲测补充说明](#私有真麦盲测补充说明)
- [快速开始](#快速开始)
- [可复现训练与评测脚本](#可复现训练与评测脚本)
- [已知技术边界](#已知技术边界)
- [开源协议](#开源协议)

---

## 核心特性

1. **原生连续特征直通，非外挂 ASR/TTS 拼接**：`AuT` 编码输出的 12.5 Hz 连续声学特征（2048 维）直接经投影桥注入 `Qwen4` 预留音频槽位（`<|audio_start|>` / `<|audio_pad|>` / `<|audio_end|>`）；发声端直接读取 `Qwen4` 第 20 层推理隐状态驱动语音合成，避免纯文本重编码带来的语境与韵律丢失。
2. **原生级维度的精确咬合与免全量下载**：`AuT` 输出维、`Qwen4` 隐藏维与 `Talker` 隐状态输入维同为 `2048` 维；`Qwen4` 词表（248,320）出厂即预留音频特殊 token 槽位。仅从 `Qwen/Qwen3-Omni-30B-A3B-Instruct` 15 个分片中按需拉取第 `1, 13, 14, 15` 四个分片（约 `8.5 GB`，节省约 `54 GB` 下载量），即可完成全套组件提取。
3. **基座智商 100% 零退化**：同时提供 **零 LoRA 纯投影版本**（1 字节不改动 `Qwen4` 原厂参数）与 **可开关音频 LoRA 版本**（仅挂载 `0.02%–0.04%` BF16 适配器且不触碰 FP8 MoE 专家；纯图文对话时自动关闭适配器，完全恢复原厂能力）。
4. **手写零开销流式发声内核**：绕过 HuggingFace `GenerationMixin.generate()` 逐帧重复调度开销，直接驱动 20 层 `Talker` KV Cache 与 5 层 16 码本 `CodePredictor`，结合因果声码器 `Code2Wav`（首块 5 帧即出声），将云端首包音频延迟压至 `440 ms`（`RTF = 0.881`）。
5. **极简工程交付**：仓库专注于核心库、CLI 推理/基准脚本、轻量 HTTP/NDJSON 流式服务与可复现训练评测脚本，不包含 Web UI 与 OpenAI 兼容层。

---

## 整体架构与权重来源

推理数据流如下：

```text
16 kHz 音频 ──▶ AuT (648M, 12.5Hz, 冻结) ──▶ AuTToQwen4Projector (17.31M, 新训) ──┐
                                                                                  ├──▶ Qwen4-35B-A3B-FP8 (冻结 + 可开关 0.02% 音频 LoRA)
静态图像 ──────▶ Qwen4 ViT (32×32 px/Token, 冻结) ────────────────────────────────┘          │
                                                                                             ├──▶ 文本流式输出 (TTFT 86–170 ms)
                                                                                             └──▶ 第 20 层 4 路残差隐状态 (8192-d)
                                                                                                        │
                                                                                                        ▼
24 kHz 人声 ◀── 因果 Code2Wav (216M, 冻结) ◀── Talker MoE (3.32B, 冻结) ◀── Qwen4ToTalkerHiddenBridge (2048-d, 新训)
```

全套权重由三部分组成，来源与对齐路径严格对应如下：

| 权重组件 | 体积 / 参数量 | 来源模型 / 仓库 | 精确路径 / 分片 | 训练状态 |
| :--- | :---: | :--- | :--- | :---: |
| 语言与视觉底座（含 20.5B PLE 表） | `~59.8 GB` | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 完整模型仓库 | **100% 冻结** |
| `AuT` 音频编码器（32 层, 12.5 Hz） | `648M` | [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | 仅拉取 Shards `1, 13, 14, 15`（共 `~8.5 GB`）→ `qwen3_omni_aut_encoder.safetensors` | **100% 冻结** |
| Qwen3 旧词嵌入表（文本桥接） | `0.62 GB` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | 同上 4 分片 → `qwen3_omni_embed_tokens.safetensors` | **100% 冻结** |
| `Talker`（3.32B MoE + 5 层 16 码本） | `3.32B` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | 同上 4 分片 → `qwen3_omni_talker.safetensors` | **100% 冻结** |
| `Code2Wav`（8 层因果声码器, 24 kHz） | `216M` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | 同上 4 分片 → `qwen3_omni_code2wav.safetensors` | **100% 冻结** |
| 输入投影桥（含声学门控，配音频 LoRA） | `17.31M` | [`leezhuuu/Qwen4-Omni-35B-A3B-Bridge`](https://huggingface.co/leezhuuu/Qwen4-Omni-35B-A3B-Bridge) | `cp1_aut_qwen4/cp1_aut_qwen4_projector.pt` | **本实验新训** |
| 可开关 BF16 音频 LoRA 适配器 | `0.02%–0.04%` | `leezhuuu/Qwen4-Omni-35B-A3B-Bridge` | `cp1_aut_qwen4/cp1_switchable_audio_lora/` | **本实验新训** |
| 零 LoRA 纯投影对照版投影桥 | `17.31M` | `leezhuuu/Qwen4-Omni-35B-A3B-Bridge` | `cp1_aut_qwen4/stage1a_proj_only/cp1_aut_qwen4_projector.pt` | **本实验新训** |
| 第 20 层多模态隐状态蒸馏桥 | `16.79M`（`64.05 MB`） | `leezhuuu/Qwen4-Omni-35B-A3B-Bridge` | `cp2_talker_bridge/cp2_l20_talker_bridge.pt` | **本实验新训** |

> [!NOTE]
> 上述 4 份新训轻量级桥接权重总计约 `239 MB`（含零 LoRA 对照版），本代码库通过 `Qwen4OmniPipeline.from_pretrained("leezhuuu/Qwen4-Omni-35B-A3B-Bridge")` 与 `scripts/download_weights.py` 直接消费该目录结构。

---

## 实测显存开销

以下显存数据均按真实 GPU 进程占用校准：

- **底座占用**：`Qwen/Qwen4-35B-A3B-FP8`（含 20.5B 逐层词嵌入 PLE 表）占约 **`59.8 GB`**。
- **语音组件**：从 `Qwen/Qwen3-Omni-30B-A3B-Instruct` 剥离的 4 个冻结语音组件合计约 **`8.5 GB`**。
- **全栈运行时总显存**：叠加 4 个语音组件、桥接权重与 KV Cache 后，全栈（听 + 看 + 流式说）约占 **`68–70 GB`**；仅加载听觉理解链路（`load_talker=False`）约占 **`62 GB`**。
- **已验证硬件平台**：**单张 RTX PRO 6000（96GB）** 与 **单张 H100（80GB）** 均已实测验证可完整运行训练与流式推理（不对未实测的消费级显卡做兼容性承诺）。

---

## 对齐方案与客观评测

所有训练与评测数据均通过 `train/eval_vault.py` 中的 `LeakageGuard`（SHA-256 归一化文本黑名单与音频 ID 黑名单）执行严格物理隔离（`Train ∩ Eval = ∅`）。

### 输入端对齐：零 LoRA 纯投影与可开关音频 LoRA

训练语料来自开源真实口语集（约 `169` 小时，涵盖 WenetSpeech-S、ASCEND、LibriSpeech、FLEURS 与真实底噪负样本），并混入由冻结 `Qwen4` 基于训练集转写自蒸馏生成的 `2,314` 条语音问答与 `60` 条看屏问答以抑制复读过拟合（语音问答复读率由 `100%` 压至 `0.0%`）。

在独立切分的同源验证集上，**零 LoRA 纯投影对照版** 与 **可开关音频 LoRA 终版** 对比如下：

| 模型配置 | 对底座权重改动 | 中文验证集 (`dev_wenet`) | 中英混说验证集 (`dev_ascend`) | 英文验证集 (`dev_libri`) | 语音问答复读率 | 纯图文基座能力保留 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **零 LoRA 纯投影对照版**（`zero_lora=True`） | `0` 字节（100% 冻结） | `2.70%` | `11.87%` | `3.59%` | — | `100%` |
| 纯 ASR 阶段音频 LoRA（抗复读前中间版） | `0.03%` 可插拔 BF16 LoRA | `1.71%` | `9.60%` | `2.07%` | `100%` | `100%` |
| **推荐发布版：多任务抗复读音频 LoRA**（`zero_lora=False`） | `0.03%` 可插拔 BF16 LoRA | `2.84%` | `10.73%` | `3.25%` | **`0.0%`**（问答 `6/6`） | **`100%`**（纯图文自动关闭） |

#### 公开零泄露测试集主表

| 公开零泄露测试集 / 评测维度 | 指标类型 | 最终成绩 | 说明 |
| :--- | :---: | :---: | :--- |
| **`WenetSpeech test_net`** | `CER` ↓ | **`9.49%`** | 中文真实网络口语 |
| **`WenetSpeech test_meeting`** | `CER` ↓ | **`12.73%`** | 远场会议口语 |
| **`AISHELL-1 test`** | `CER` ↓ | **`7.44%`** | 标准普通话朗读 |
| **`ASCEND test`** | `MER` ↓ | **`19.56%`** | 自然中英夹杂口语 |
| **`LibriSpeech test-other`** | `WER` ↓ | **`8.44%`** | 嘈杂环境英文语音 |
| **基座智商与视觉保留审计** | 保留率 ↑ | **`100%`** | 数学 / 代码 / 逻辑 / OCR 零退化 |

### 输出端对齐：第 20 层隐状态蒸馏桥与纯文本发声对比

`Qwen4`（40 层）每层输出 4 路并行残差流（`4 × 2048 = 8192` 维），而 `Qwen3-Omni`（48 层）发声端原生接收第 24 层（`2048` 维）。按 **50% 网络相对深度** 选取 `Qwen4` 第 20 层，在 `3,600` 对公开口语与多情绪跨代教师特征上完成蒸馏训练（4 路残差流权重收敛为 `[0.2825, 0.2138, 0.2261, 0.2776]`，验证集余弦相似度达 **`88.08%`**），并进一步使用多情绪 16 码本自蒸馏微调。

| 评测维度 | 纯文本发声基线 (`use_hidden_bridge=False`) | 第 20 层隐状态桥 (`use_hidden_bridge=True`) | 对比结论 |
| :--- | :---: | :---: | :--- |
| **12 条未见语音闭环回译**（`Whisper-large-v3-turbo`） | `6.47%`（1 例乱码） | **`0.65%`**（0 乱码） | 端到端语音闭环错误率显著下降且消除乱码 |
| **6 组同文异情最小对比对（基频偏移 F0）** | `0.00 Hz` | **`14.05 Hz`** | 语境情绪真实穿透到输出语音基频 |
| **6 组同文异情最小对比对（能量偏移）** | `0.00 dB` | **`1.37 dB`** | 语气轻重起伏显著增强 |
| **3 种音色（`Chelsie / Ethan / Aiden`）24 项全检** | — | **`3.63%`**（零乱码、零爆音） | 三音色合成稳定自然 |

### 流式语音推理性能

通过手写双层自回归解码环直驱 `Talker`（20 层）与 `CodePredictor`（5 层），配合 `Code2Wav` 零右前瞻因果波形合成（首块 `5` 帧 / `400 ms` 即出声）与常驻第 20 层轻量 Hook：

| 指标 | 实测数值 | 说明 |
| :--- | :---: | :--- |
| **云端首字延迟 (`TTFT`)** | **`86–170 ms`** | Prefill 至输出首个文本 token |
| **云端首包音频延迟 (`TTFA`)** | **`440 ms`** | 首段 24 kHz 音频块出声时间 |
| **实时率 (`RTF`)** | **`0.881`** | 小于 `1.0`，生成快于播放且全程无断流 |

### 私有真麦盲测补充说明

除上述公开零泄露基准外，在作者自录的 **20 条私有真麦盲测集**（私有基准，未公开原始音频）上补充实测结果如下：

- **中英 App 混说识别**：混合错误率 **`3.16%`**
- **语音直接问答**：**`5/5`** 正确响应且复读率为 `0.0%`
- **端到端语音输出闭环回译**：错误率 **`4.42%`**（纯文本发声基线为 `7.26%`）

---

## 快速开始

### 1. 安装环境

需要 Python `>= 3.10`。核心依赖可通过 `pyproject.toml` 安装：

```bash
git clone https://github.com/leezhuuuuu/Qwen4-Omni.git
cd Qwen4-Omni

# 基础推理与音频 I/O 依赖
pip install -e ".[ml,audio]"

# 可选：Triton / Flash-Linear-Attention 加速（GPU 环境推荐）
pip install -e ".[fast]"

# 可选：离线单元测试与训练依赖
pip install -e ".[dev,train]"
```

### 2. 下载桥接权重并按需提取 Qwen3-Omni 语音组件

运行一键下载脚本，仅从 `Qwen/Qwen3-Omni-30B-A3B-Instruct` 拉取所需的 4 个分片（约 `8.5 GB`）并提取至 `./weights/qwen3_omni_components`，同时拉取 `leezhuuu/Qwen4-Omni-35B-A3B-Bridge`（约 `200 MB`）：

```bash
python scripts/download_weights.py --cache-dir ./weights
```

如需同时预拉取 `Qwen/Qwen4-35B-A3B-FP8`（否则首次推理时自动拉取），可附加 `--download-base-model`。

### 3. Python 高层接口

```python
from qwen4_omni.pipeline import Qwen4OmniPipeline

pipe = Qwen4OmniPipeline.from_pretrained(
    "leezhuuu/Qwen4-Omni-35B-A3B-Bridge",
    base_model="Qwen/Qwen4-35B-A3B-FP8",
    cache_dir="./weights",
    zero_lora=False,          # 设为 True 可切换为零 LoRA 纯投影对照版
    use_hidden_bridge=True,   # 设为 False 可切换为纯文本发声基线
)

out = pipe.generate(
    audio="sample_question.wav",
    image="screen.png",
    speaker="Chelsie",        # 可选: Chelsie / Ethan / Aiden
)
print(f"回复: {out.text}")
print(f"TTFT={out.ttft_ms:.1f}ms, TTFA={out.ttfa_ms:.1f}ms, RTF={out.rtf:.3f}")
if out.audio is not None:
    pipe.save_wav("reply.wav", out.audio, sample_rate=out.sample_rate)
```

### 4. 单命令推理与消融基准测试

```bash
# 单条音/图/文推理并保存 24 kHz 语音回复
python scripts/infer.py \
  --audio sample_question.wav \
  --image screen.png \
  --speaker Chelsie \
  --out-wav output.wav

# 可选开关：使用零 LoRA 纯投影版或关闭第 20 层隐状态桥
python scripts/infer.py --audio sample_question.wav --zero-lora --no-hidden-bridge

# 运行纯文本发声 vs 第 20 层隐状态桥对比自测（输出 bench_text_only.wav 与 bench_hidden_bridge.wav）
python scripts/bench.py --out-dir ./bench_outputs

# 无 GPU / 无权重离线快速自测（验证 CLI、WAV 写出与指标汇总链路）
python scripts/bench.py --mock --out-dir /tmp/qwen4_omni_bench_mock
```

### 5. 启动流式服务端与实时客户端

服务端基于轻量级 HTTP + NDJSON 流式协议（提供 `/health`、`/chat_stream`、`/chat_audio`、`/chat_text`、`/transcribe` 接口，不包含 Web UI 与 OpenAI 兼容层）：

```bash
# 服务端（GPU 节点）
python scripts/serve.py --host 0.0.0.0 --port 8767 --speaker Chelsie

# 实时语音 + 屏幕交互客户端（支持免按键连续对话、看屏提问与实时切换隐状态桥）
python scripts/client_mac_live.py --url http://127.0.0.1:8767 --live

# 听觉理解与零 LoRA / 有 LoRA 对比客户端
python scripts/client_listen_cp1.py --url http://127.0.0.1:8767
```

### 6. 离线 CPU 单元测试

仓库内 `tests/` 全部为无 GPU、无模型权重的离线 CPU 单元测试，可在项目根目录直接运行：

```bash
pytest
```

---

## 可复现训练与评测脚本

所有训练、蒸馏与零泄露评测脚本均位于 `train/` 目录（均已去除外部云盘硬依赖，使用本地路径参数）：

| 脚本文件 | 用途说明 |
| :--- | :--- |
| `train/eval_vault.py` | 零泄露评测金库管理与 `LeakageGuard`（SHA-256 文本/音频 ID 黑名单校验） |
| `train/build_train_speech_vault.py` | 构建约 169 小时多语真实口语与负样本 `AuT` 训练特征分片 |
| `train/train_cp1_aut_qwen4.py` | 训练 `AuTToQwen4Projector`（支持零 LoRA 纯投影阶段与可开关音频 LoRA 阶段） |
| `train/train_cp1_iter2_spoken_qa.py` | 混入自蒸馏语音问答（2,314 条）与看屏问答（60 条）进行抗复读联合训练 |
| `train/extract_q3o_teacher_l24.py` | 从离线教师提取第 24 层 2048 维目标隐状态序列（3,600 条跨代蒸馏对） |
| `train/train_cp2_hidden_bridge.py` | 训练第 20 层 4 路残差融合隐状态桥 `Qwen4ToTalkerHiddenBridge` 与码本微调 |
| `train/eval_speech_suite.py` | 公开零泄露语音测试集（WenetSpeech / AISHELL-1 / ASCEND / LibriSpeech）全量评测 |
| `train/eval_cp1_multimodal_and_iq_guard.py` | 看屏语音问答与基座数学/代码/逻辑/OCR 智商零退化守卫评测 |
| `train/eval_cp2_omni.py` | 端到端语音闭环回译与 3 音色 24 项清晰度综合评测 |
| `train/eval_cp2_prosody_sensitivity.py` | 同文异情最小对比对的基频（F0）偏移与能量起伏评测 |

常用命令行示例（可通过 `--help` 查看全部参数）：

```bash
# 1. 构建训练特征库
python train/build_train_speech_vault.py --out-dir ./data/train_speech_100h_plus

# 2. 训练输入投影桥与可开关音频 LoRA
python train/train_cp1_aut_qwen4.py \
  --train-vault ./data/train_speech_100h_plus \
  --out-dir ./checkpoints/cp1_aut_qwen4

# 3. 抗复读语音问答联合训练
python train/train_cp1_iter2_spoken_qa.py \
  --train-vault ./data/train_speech_100h_plus \
  --resume-dir ./checkpoints/cp1_aut_qwen4/best \
  --out-dir ./checkpoints/cp1_aut_qwen4_iter2

# 4. 提取跨代教师特征并训练第 20 层隐状态桥
python train/extract_q3o_teacher_l24.py \
  --cp1-dir ./checkpoints/cp1_aut_qwen4_iter2/best \
  --train-vault ./data/train_speech_100h_plus \
  --out-dir ./data/train_omni_talker_distill/teacher_q3o_l24

python train/train_cp2_hidden_bridge.py \
  --mode teacher_hidden_distill \
  --cp1-dir ./checkpoints/cp1_aut_qwen4_iter2/best \
  --train-vault ./data/train_speech_100h_plus \
  --teacher-dir ./data/train_omni_talker_distill/teacher_q3o_l24 \
  --out-dir ./checkpoints/cp2_talker_bridge

# 5. 运行零泄露全套评测
python train/eval_speech_suite.py \
  --proj-ckpt ./checkpoints/cp1_aut_qwen4_iter2/best/cp1_aut_qwen4_projector.pt \
  --lora-dir ./checkpoints/cp1_aut_qwen4_iter2/best/cp1_switchable_audio_lora

python train/eval_cp1_multimodal_and_iq_guard.py \
  --ckpt-dir ./checkpoints/cp1_aut_qwen4_iter2/best

python train/eval_cp2_omni.py \
  --cp1-dir ./checkpoints/cp1_aut_qwen4_iter2/best \
  --bridge-ckpt ./checkpoints/cp2_talker_bridge/best/cp2_l20_talker_bridge.pt

python train/eval_cp2_prosody_sensitivity.py \
  --cp1-dir ./checkpoints/cp1_aut_qwen4_iter2/best \
  --final-bridge-ckpt ./checkpoints/cp2_talker_bridge/best/cp2_l20_talker_bridge.pt
```

---

## 已知技术边界

1. **语料与通用声音覆盖边界**：听觉对齐主要在约 169 小时中英口语、中英混说及看屏问答语料上完成，面对纯音乐、复杂环境音效及未覆盖小语种时，泛化能力弱于百万小时级原生联合预训练模型。
2. **隐状态桥的耦合阶段限制**：第 20 层隐状态桥目前在 Prefill 阶段注入用户输入理解隐状态，回复端按短句文本分段送入发声模块，尚未在自回归生成阶段实现逐 token 隐状态的实时耦合。
3. **单图单轮流式交互限制**：当前流式接口与评测聚焦「单张静态截图 + 语音」的单轮实时交互，连续视频帧的时间轴交错与跨多轮长期多模态 KV 记忆尚未接入。
4. **全双工桌面操控微调不在本次发布范围**：本仓库专注于 `Qwen4-Omni` 原生视听理解与流式语音合成底座本身；面向具体客户端的连续动作微调仍在独立探索中，不包含在本次开源代码与权重内。

---

## 开源协议

本仓库代码基于 [Apache-2.0](LICENSE) 协议开源。底座模型 `Qwen/Qwen4-35B-A3B-FP8` 与提取组件来源模型 `Qwen/Qwen3-Omni-30B-A3B-Instruct` 各自遵循其原始发布协议。
