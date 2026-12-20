"""Native Qwen3-Omni Audio Decoder (Talker + Code2Wav + Qwen4 Layer-20 Hidden Bridge).

Uses standalone extracted Qwen3-Omni speech generation components:
  - ``qwen3_omni_talker.safetensors`` (3.3B-A0.3B 20L MoE + 5L 16-codebook CodePredictor)
  - ``qwen3_omni_code2wav.safetensors`` (8L causal streaming 24 kHz vocoder)
  - ``qwen3_omni_embed_tokens.safetensors`` (152,064 x 2048 text embeddings)
  - ``tokenizer_and_configs/`` (tokenizer & model config)

Supports two synthesis modes:
  1. Text-only synthesis (``qwen4_mm_hidden=None``): aligned streaming synthesis supporting
     ``Chelsie``, ``Ethan``, and ``Aiden`` speakers.
  2. Layer-20 hidden-bridge synthesis (``Qwen4ToTalkerHiddenBridge``): injects Qwen4-35B
     Layer-20 multimodal hidden states through a trained ``2048 -> 2048`` residual bridge
     into ``talker.hidden_projection`` for prosody and multimodal context transfer.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from qwen4_omni.aut_frontend import RMSNorm


class Qwen4ToTalkerHiddenBridge(nn.Module):
    """Maps Qwen4-35B Layer-20 multimodal hidden states (2048-d) to Qwen3-Omni Layer-24 space (2048-d)."""

    def __init__(
        self,
        dim: int = 2048,
        hidden_dim: int = 4096,
        init_scale: float = 1.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.mhc_stream_logits = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.in_norm = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.out_norm = RMSNorm(dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1e-3)), dtype=torch.float32))
        self.res_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.token_gain = nn.Linear(dim, 1)

        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.token_gain.weight)
        nn.init.zeros_(self.token_gain.bias)

    def forward(self, q4_hidden: torch.Tensor) -> torch.Tensor:
        inp = q4_hidden.float()
        if inp.shape[-1] == 4 * self.dim:
            w = torch.softmax(self.mhc_stream_logits, dim=0)
            inp = (inp.view(*inp.shape[:-1], 4, self.dim) * w.view(*([1] * (inp.ndim - 1)), 4, 1)).sum(dim=-2)
        x = self.in_norm(inp)
        h = self.res_alpha * x + self.fc2(self.drop(self.act(self.fc1(x))))
        h = self.out_norm(h) * torch.exp(self.log_scale.clamp(-5.0, 6.0))
        h = h * (1.0 + 0.5 * torch.tanh(self.token_gain(x)))
        return h.to(q4_hidden.dtype)

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra_meta:
            payload.update(extra_meta)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple["Qwen4ToTalkerHiddenBridge", dict[str, Any]]:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        mod = cls(dim=int(ck.get("dim", 2048)), hidden_dim=int(ck.get("hidden_dim", 4096)))
        sd = ck["state_dict"]
        if any(k.startswith("token_gain.") for k in sd):
            mod.load_state_dict(sd, strict=True)
        else:
            missing, unexpected = mod.load_state_dict(sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("token_gain.")]
            if bad_missing or unexpected:
                raise RuntimeError(
                    f"Qwen4ToTalkerHiddenBridge checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}"
                )
        mod = mod.to(device=device, dtype=dtype)
        meta = {k: v for k, v in ck.items() if k != "state_dict"}
        return mod, meta


class Qwen3OmniTalkerDecoder:
    """Standalone Qwen3-Omni Talker + Code2Wav streaming speech synthesizer for Qwen4."""

    SAMPLE_RATE: int = 24000

    def __init__(
        self,
        components_dir: str | Path = "./weights/qwen3_omni_components",
        *,
        bridge_ckpt: str | Path | None = None,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from safetensors.torch import load_file
        from transformers import AutoTokenizer
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeCode2Wav,
            Qwen3OmniMoeTalkerForConditionalGeneration,
        )

        self.components_dir = Path(components_dir)
        self.device = torch.device(device)
        self.dtype = dtype

        cfg_dir = self.components_dir / "tokenizer_and_configs"
        self.config = Qwen3OmniMoeConfig.from_json_file(str(cfg_dir / "config.json"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(cfg_dir))

        emb_w = load_file(str(self.components_dir / "qwen3_omni_embed_tokens.safetensors"))["weight"]
        self.embed_tokens = nn.Embedding.from_pretrained(emb_w.to(device=self.device, dtype=self.dtype), freeze=True)

        self.talker = Qwen3OmniMoeTalkerForConditionalGeneration(self.config.talker_config).to(dtype=self.dtype)
        talker_sd = load_file(str(self.components_dir / "qwen3_omni_talker.safetensors"))
        self.talker.load_state_dict(talker_sd, strict=True)
        self.talker = self.talker.to(device=self.device, dtype=self.dtype).eval()
        for p in self.talker.parameters():
            p.requires_grad_(False)

        self.code2wav = Qwen3OmniMoeCode2Wav(self.config.code2wav_config).to(dtype=self.dtype)
        c2w_sd = load_file(str(self.components_dir / "qwen3_omni_code2wav.safetensors"))
        self.code2wav.load_state_dict(c2w_sd, strict=True)
        self.code2wav = self.code2wav.to(device=self.device, dtype=self.dtype).eval()
        for p in self.code2wav.parameters():
            p.requires_grad_(False)

        self.hidden_bridge: Qwen4ToTalkerHiddenBridge | None = None
        self.bridge_meta: dict[str, Any] = {}
        if bridge_ckpt and Path(bridge_ckpt).exists():
            self.hidden_bridge, self.bridge_meta = Qwen4ToTalkerHiddenBridge.load_checkpoint(
                bridge_ckpt, device=self.device, dtype=torch.float32
            )
            self.hidden_bridge.eval()

        tcfg = self.config.talker_config
        vsize = int(tcfg.text_config.vocab_size)
        self.suppressed_tokens: list[int] = [
            i for i in range(vsize - 1024, vsize) if i != int(tcfg.codec_eos_token_id)
        ]
        supp_mask = torch.zeros(vsize, dtype=torch.bool, device=self.device)
        if self.suppressed_tokens:
            supp_mask[self.suppressed_tokens] = True
        self._supp_mask: torch.Tensor = supp_mask
        with torch.inference_mode():
            sp_ids = torch.tensor(
                [[self.config.tts_bos_token_id, self.config.tts_eos_token_id, self.config.tts_pad_token_id]],
                device=self.device,
                dtype=torch.long,
            )
            bos_e, eos_e, pad_e = self.talker.text_projection(self.embed_tokens(sp_ids)).chunk(3, dim=1)
            self.tts_bos_embed = bos_e.contiguous()
            self.tts_eos_embed = eos_e.contiguous()
            self.tts_pad_embed = pad_e.contiguous()
            self._u_hdr_ids = self.tokenizer("<|im_start|>user\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
            self._u_end_ids = self.tokenizer("<|im_end|>\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
            self._a_hdr_ids = self.tokenizer("<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
            self._u_hdr_e = self.talker.text_projection(self.embed_tokens(self._u_hdr_ids)).contiguous()
            self._u_end_e = self.talker.text_projection(self.embed_tokens(self._u_end_ids)).contiguous()
            self._a_hdr_h = self.talker.text_projection(self.embed_tokens(self._a_hdr_ids)).contiguous()

    def build_talker_inputs(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Ethan",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct Talker ``(inputs_embeds, input_ids, attention_mask, trailing_text_hidden)``."""
        tcfg = self.config.talker_config
        speaker_id = tcfg.speaker_id.get(speaker.lower())
        if speaker_id is None:
            raise ValueError(f"Unknown speaker {speaker!r}; available={list(tcfg.speaker_id.keys())}")

        u_hdr_ids = getattr(self, "_u_hdr_ids", None)
        if u_hdr_ids is None:
            u_hdr_ids = self.tokenizer("<|im_start|>user\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
        u_end_ids = getattr(self, "_u_end_ids", None)
        if u_end_ids is None:
            u_end_ids = self.tokenizer("<|im_end|>\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
        u_hdr_e = getattr(self, "_u_hdr_e", None)
        if u_hdr_e is None:
            u_hdr_e = self.talker.text_projection(self.embed_tokens(u_hdr_ids))
        u_end_e = getattr(self, "_u_end_e", None)
        if u_end_e is None:
            u_end_e = self.talker.text_projection(self.embed_tokens(u_end_ids))
        u_text_clean = (user_text or "").strip()

        if qwen4_mm_hidden is not None and qwen4_mm_hidden.numel() > 0:
            if self.hidden_bridge is None:
                raise ValueError(
                    "Refusing to inject raw unbridged Qwen4 hidden states into Talker without a loaded Qwen4ToTalkerHiddenBridge!"
                )
            mm_h = qwen4_mm_hidden.to(device=self.device, dtype=self.dtype)
            if mm_h.ndim == 2:
                mm_h = mm_h.unsqueeze(0)
            mm_h = self.hidden_bridge(mm_h)
            mm_proj = self.talker.hidden_projection(mm_h)
            mm_ids = torch.full(
                (1, mm_proj.shape[1]),
                fill_value=int(self.config.tts_pad_token_id),
                device=self.device,
                dtype=torch.long,
            )
            if u_text_clean:
                u_body_ids = self.tokenizer(u_text_clean, add_special_tokens=False, return_tensors="pt")[
                    "input_ids"
                ].to(self.device)
                u_body_e = self.talker.text_projection(self.embed_tokens(u_body_ids))
                talker_user_embeds = torch.cat([u_hdr_e, mm_proj, u_body_e, u_end_e], dim=1)
                talker_user_ids = torch.cat([u_hdr_ids, mm_ids, u_body_ids, u_end_ids], dim=1)
            else:
                talker_user_embeds = torch.cat([u_hdr_e, mm_proj, u_end_e], dim=1)
                talker_user_ids = torch.cat([u_hdr_ids, mm_ids, u_end_ids], dim=1)
        else:
            u_body = u_text_clean or "请用自然清晰的中文或英文回复。"
            u_body_ids = self.tokenizer(u_body, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                self.device
            )
            u_body_e = self.talker.text_projection(self.embed_tokens(u_body_ids))
            talker_user_embeds = torch.cat([u_hdr_e, u_body_e, u_end_e], dim=1)
            talker_user_ids = torch.cat([u_hdr_ids, u_body_ids, u_end_ids], dim=1)

        import re as _re

        clean_asst = _re.sub(r"<think>.*?</think>", "", assistant_text or "", flags=_re.DOTALL)
        clean_asst = _re.sub(r"[`*_#]+", "", clean_asst).strip() or "好的。"
        a_hdr_ids = getattr(self, "_a_hdr_ids", None)
        if a_hdr_ids is None:
            a_hdr_ids = self.tokenizer("<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ].to(self.device)
        a_txt_ids = self.tokenizer(clean_asst, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
            self.device
        )
        a_hdr_h = getattr(self, "_a_hdr_h", None)
        if a_hdr_h is None:
            a_hdr_h = self.talker.text_projection(self.embed_tokens(a_hdr_ids))
        a_txt_h = self.talker.text_projection(self.embed_tokens(a_txt_ids))
        if a_txt_h.shape[1] == 0:
            a_txt_h = self.tts_pad_embed

        assistant_text_hidden = torch.cat(
            (
                a_hdr_h,
                self.tts_pad_embed.expand(1, 4, -1),
                self.tts_bos_embed,
                a_txt_h[:, :1, :],
            ),
            dim=1,
        )
        codec_special_tokens = torch.tensor(
            [[
                tcfg.codec_nothink_id,
                tcfg.codec_think_bos_id,
                tcfg.codec_think_eos_id,
                speaker_id,
                tcfg.codec_pad_id,
                tcfg.codec_bos_id,
            ]],
            device=self.device,
            dtype=torch.long,
        )
        assistant_codec_hidden = torch.cat(
            (
                torch.zeros((1, a_hdr_h.shape[1], int(tcfg.text_config.hidden_size)), device=self.device, dtype=self.dtype),
                self.talker.get_input_embeddings()(codec_special_tokens),
            ),
            dim=1,
        )
        assistant_embeds = assistant_text_hidden + assistant_codec_hidden
        assistant_input_ids = torch.full(
            (1, assistant_embeds.shape[1]),
            fill_value=int(self.config.tts_pad_token_id),
            device=self.device,
            dtype=torch.long,
        )
        trailing_text_hidden = torch.cat((a_txt_h[:, 1:, :], self.tts_eos_embed), dim=1)

        talker_input_embed = torch.cat((talker_user_embeds, assistant_embeds), dim=1)
        talker_input_id = torch.cat((talker_user_ids, assistant_input_ids), dim=1)
        talker_attn_mask = torch.ones((1, talker_input_embed.shape[1]), device=self.device, dtype=torch.long)
        return talker_input_embed, talker_input_id, talker_attn_mask, trailing_text_hidden

    @torch.inference_mode()
    def synthesize(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Ethan",
        max_new_tokens: int = 1024,
        do_sample: bool = True,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Generate 24 kHz float32 waveform and latency/codec metrics."""
        t0 = time.perf_counter()
        inp_emb, inp_ids, attn_mask, trailing = self.build_talker_inputs(
            assistant_text=assistant_text,
            user_text=user_text,
            qwen4_mm_hidden=qwen4_mm_hidden,
            speaker=speaker,
        )
        tcfg = self.config.talker_config
        if hasattr(self.talker, "rope_deltas"):
            self.talker.rope_deltas = None
        res = self.talker.generate(
            inputs_embeds=inp_emb,
            trailing_text_hidden=trailing,
            tts_pad_embed=self.tts_pad_embed,
            talker_input_ids=inp_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            eos_token_id=int(tcfg.codec_eos_token_id),
            repetition_penalty=repetition_penalty,
            suppress_tokens=self.suppressed_tokens,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        t_talker = time.perf_counter()

        eos_c = int(tcfg.codec_eos_token_id)
        cb_sz = int(getattr(self.config.code2wav_config, "codebook_size", 2048))
        codes_list = [
            hid[-1]
            for hid in res.hidden_states
            if hid[-1] is not None
            and int(hid[-1][0, 0].item()) != eos_c
            and 0 <= int(hid[-1][0, 0].item()) < cb_sz
        ]
        if not codes_list:
            return np.zeros(0, dtype=np.float32), {"num_codes": 0, "talker_ms": 0.0, "vocoder_ms": 0.0, "duration_s": 0.0}
        talker_codes = torch.stack(codes_list, dim=1).transpose(1, 2).to(self.device)

        wav_t = self.code2wav.chunked_decode(talker_codes, chunk_size=300, left_context_size=25)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()

        wav = wav_t.reshape(-1).float().cpu().numpy()
        dur_s = len(wav) / float(self.SAMPLE_RATE)
        talker_ms = (t_talker - t0) * 1000.0
        vocoder_ms = (t_end - t_talker) * 1000.0
        n_codes = int(talker_codes.shape[-1])
        est_ttfa_ms = (talker_ms / max(1, n_codes)) * min(4, n_codes) + (vocoder_ms / max(1, n_codes)) * min(4, n_codes)
        stats = {
            "speaker": speaker,
            "used_hidden_bridge": bool(qwen4_mm_hidden is not None and self.hidden_bridge is not None),
            "num_codes": n_codes,
            "duration_s": round(dur_s, 3),
            "talker_ms": round(talker_ms, 2),
            "vocoder_ms": round(vocoder_ms, 2),
            "total_ms": round((t_end - t0) * 1000.0, 2),
            "rtf": round(((t_end - t0) / max(dur_s, 1e-3)), 3),
            "est_streaming_ttfa_ms": round(est_ttfa_ms, 1),
        }
        return wav, stats

    @staticmethod
    def _fast_top_kp_sample(
        logits_2d: torch.Tensor,
        *,
        do_sample: bool = True,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        """Top-k/top-p sampler bypassing HF LogitsProcessorList deepcopy."""
        if not do_sample or temperature <= 1e-5:
            return logits_2d.argmax(dim=-1, keepdim=True)
        scaled = logits_2d / temperature if temperature != 1.0 else logits_2d
        k = min(max(1, int(top_k)), int(scaled.shape[-1]))
        vals, idx = torch.topk(scaled, k=k, dim=-1)
        probs = torch.softmax(vals.float(), dim=-1)
        if 0.0 < top_p < 1.0:
            csum = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((csum - probs) > top_p, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(probs, num_samples=1)
        return idx.gather(-1, pick)

    @torch.inference_mode()
    def synthesize_stream(
        self,
        assistant_text: str,
        *,
        user_text: str = "",
        qwen4_mm_hidden: torch.Tensor | None = None,
        speaker: str = "Chelsie",
        first_chunk_codes: int = 5,
        next_chunk_codes: int = 14,
        left_context_codes: int = 25,
        max_new_tokens: int = 512,
        do_sample: bool = True,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ):
        """Low-latency causal streaming 24 kHz audio generator yielding ``(pcm_float32_1d, chunk_stats_dict)``."""
        from transformers.cache_utils import DynamicCache

        t0 = time.perf_counter()
        inp_emb, inp_ids, attn_mask, trailing = self.build_talker_inputs(
            assistant_text=assistant_text,
            user_text=user_text,
            qwen4_mm_hidden=qwen4_mm_hidden,
            speaker=speaker,
        )
        tcfg = self.config.talker_config
        eos_c = int(tcfg.codec_eos_token_id)
        cb_sz = int(getattr(self.config.code2wav_config, "codebook_size", 2048))
        upsample = int(getattr(self.code2wav, "total_upsample", 1920))
        used_bridge = bool(
            qwen4_mm_hidden is not None and qwen4_mm_hidden.numel() > 0 and self.hidden_bridge is not None
        )

        if hasattr(self.talker, "rope_deltas"):
            self.talker.rope_deltas = None
        t_cache = DynamicCache(config=tcfg.text_config)
        pos_ids = self.talker.compute_3d_position_ids(
            inp_emb,
            talker_input_ids=inp_ids,
            attention_mask=attn_mask,
            cache=t_cache,
        )
        cur_pos = int(pos_ids.max().item()) + 1
        out = self.talker.model(
            input_ids=None,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache=t_cache,
            inputs_embeds=inp_emb,
            use_cache=True,
        )
        past_hidden = out.last_hidden_state[:, -1:, :]
        logits = self.talker.codec_head(past_hidden)[:, 0, :].masked_fill(
            self._supp_mask.unsqueeze(0), float("-inf")
        )

        cp = self.talker.code_predictor
        cp_embs = cp.model.get_input_embeddings()
        n_res = int(tcfg.num_code_groups) - 1
        seen_ids: list[int] = []
        seen_set: set[int] = set()
        codes_buf: list[torch.Tensor] = []
        emitted = 0
        chunk_idx = 0
        ttfa_ms: float | None = None

        for step in range(max_new_tokens):
            if repetition_penalty != 1.0 and seen_ids:
                s_idx = torch.tensor(seen_ids, device=self.device, dtype=torch.long)
                s_val = logits[0, s_idx]
                logits[0, s_idx] = torch.where(
                    s_val > 0, s_val / repetition_penalty, s_val * repetition_penalty
                )

            c0 = self._fast_top_kp_sample(
                logits, do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p
            )
            c0_id = int(c0.item())
            if c0_id == eos_c or not (0 <= c0_id < cb_sz):
                break
            if c0_id not in seen_set:
                seen_set.add(c0_id)
                seen_ids.append(c0_id)

            last_id_hidden = self.talker.get_input_embeddings()(c0)
            cp_cache = DynamicCache(config=cp.config)
            cp_in = torch.cat((past_hidden, last_id_hidden), dim=1)
            res_toks = [c0]
            sum_h = last_id_hidden
            for g in range(n_res):
                cp_out = cp.model(
                    input_ids=None,
                    inputs_embeds=cp_in,
                    cache=cp_cache,
                    use_cache=True,
                )
                cp_logits = cp.lm_head[g](cp_out.last_hidden_state[:, -1, :])
                cg = self._fast_top_kp_sample(
                    cp_logits, do_sample=do_sample, temperature=1.0, top_k=50, top_p=0.80
                )
                res_toks.append(cg)
                cp_in = cp_embs[g](cg)
                sum_h = sum_h + cp_in

            codes_buf.append(torch.cat(res_toks, dim=-1))
            target_n = first_chunk_codes if chunk_idx == 0 else next_chunk_codes
            if len(codes_buf) - emitted >= target_n:
                all_c = torch.stack(codes_buf, dim=-1)
                ctx = min(emitted, left_context_codes)
                wav_c = self.code2wav(all_c[..., emitted - ctx : len(codes_buf)])[..., ctx * upsample :]
                pcm = wav_c.reshape(-1).float().cpu().numpy()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                now_ms = (time.perf_counter() - t0) * 1000.0
                if ttfa_ms is None:
                    ttfa_ms = now_ms
                n_new = len(codes_buf) - emitted
                chunk_codes_2d = [c.reshape(-1).tolist() for c in codes_buf[emitted : len(codes_buf)]]
                emitted = len(codes_buf)
                yield pcm, {
                    "chunk_idx": chunk_idx,
                    "num_codes": n_new,
                    "total_codes": emitted,
                    "num_codec_tokens": n_new * int(tcfg.num_code_groups),
                    "total_codec_tokens": emitted * int(tcfg.num_code_groups),
                    "talker_prefill_tokens": int(inp_emb.shape[1]),
                    "mm_bridge_tokens": (
                        int(qwen4_mm_hidden.shape[1]) if used_bridge and qwen4_mm_hidden is not None else 0
                    ),
                    "codec_frames_16rvq": chunk_codes_2d,
                    "duration_s": round(len(pcm) / float(self.SAMPLE_RATE), 3),
                    "elapsed_ms": round(now_ms, 1),
                    "ttfa_ms": round(ttfa_ms, 1),
                    "used_hidden_bridge": used_bridge,
                    "is_final": False,
                }
                chunk_idx += 1

            next_emb = sum_h + (
                trailing[:, step : step + 1, :]
                if step < trailing.shape[1]
                else self.tts_pad_embed
            )
            step_pos = torch.full((3, 1, 1), cur_pos, device=self.device, dtype=torch.long)
            cur_pos += 1
            out = self.talker.model(
                input_ids=None,
                position_ids=step_pos,
                cache=t_cache,
                inputs_embeds=next_emb,
                use_cache=True,
            )
            past_hidden = out.last_hidden_state
            logits = self.talker.codec_head(past_hidden)[:, 0, :].masked_fill(
                self._supp_mask.unsqueeze(0), float("-inf")
            )

        if len(codes_buf) > emitted:
            all_c = torch.stack(codes_buf, dim=-1)
            ctx = min(emitted, left_context_codes)
            wav_c = self.code2wav(all_c[..., emitted - ctx : len(codes_buf)])[..., ctx * upsample :]
            pcm = wav_c.reshape(-1).float().cpu().numpy()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            now_ms = (time.perf_counter() - t0) * 1000.0
            if ttfa_ms is None:
                ttfa_ms = now_ms
            n_new = len(codes_buf) - emitted
            chunk_codes_2d = [c.reshape(-1).tolist() for c in codes_buf[emitted : len(codes_buf)]]
            emitted = len(codes_buf)
            yield pcm, {
                "chunk_idx": chunk_idx,
                "num_codes": n_new,
                "total_codes": emitted,
                "num_codec_tokens": n_new * int(tcfg.num_code_groups),
                "total_codec_tokens": emitted * int(tcfg.num_code_groups),
                "talker_prefill_tokens": int(inp_emb.shape[1]),
                "mm_bridge_tokens": (
                    int(qwen4_mm_hidden.shape[1]) if used_bridge and qwen4_mm_hidden is not None else 0
                ),
                "codec_frames_16rvq": chunk_codes_2d,
                "duration_s": round(len(pcm) / float(self.SAMPLE_RATE), 3),
                "elapsed_ms": round(now_ms, 1),
                "ttfa_ms": round(ttfa_ms, 1),
                "used_hidden_bridge": used_bridge,
                "is_final": True,
            }
        else:
            now_ms = (time.perf_counter() - t0) * 1000.0
            yield np.zeros(0, dtype=np.float32), {
                "chunk_idx": chunk_idx,
                "num_codes": 0,
                "total_codes": emitted,
                "num_codec_tokens": 0,
                "total_codec_tokens": emitted * int(tcfg.num_code_groups),
                "talker_prefill_tokens": int(inp_emb.shape[1]),
                "mm_bridge_tokens": (
                    int(qwen4_mm_hidden.shape[1]) if used_bridge and qwen4_mm_hidden is not None else 0
                ),
                "codec_frames_16rvq": [],
                "duration_s": 0.0,
                "elapsed_ms": round(now_ms, 1),
                "ttfa_ms": round(ttfa_ms or now_ms, 1),
                "used_hidden_bridge": used_bridge,
                "is_final": True,
            }

    @torch.inference_mode()
    def warmup(self, speaker: str = "Chelsie") -> None:
        """Warm up Talker + Code2Wav kernels so the first user turn has zero cold latency."""
        for _ in self.synthesize_stream("你好！", speaker=speaker, first_chunk_codes=4, max_new_tokens=8):
            pass
