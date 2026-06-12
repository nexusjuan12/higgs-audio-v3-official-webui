#!/usr/bin/env python3
"""Standalone pipeline for bosonai/higgs-audio-v3-tts-4b.

Pure transformers/PyTorch implementation — no SGLang serving stack. Ported
from sglang-omni's higgs_tts model code (Apache-2.0):

- Backbone: stock transformers Qwen3Model (36 layers, 2560 hidden), weights
  remapped from the Higgs checkpoint ("body.*" / "tied.embedding.*").
- Audio side: one fused multi-codebook embedding [8*1026, 2560], tied as the
  output head. Each AR step samples 8 codebook tokens (delay pattern,
  BOC=1024 / EOC=1025) and feeds back the summed codebook embeddings.
- Codec: Higgs Audio v2 tokenizer (vendored in higgs_audio_v2_tokenizer_hf.py),
  weights bundled inside the TTS checkpoint under
  tied.embedding.modality_embeddings.0.model.* — 24 kHz, 25 fps.

Prompt layout (flat, NOT the chat template):
  <|tts|> [<|ref_text|> ref-transcript] [<|ref_audio|> -100 x L] <|text|> text <|audio|>
"""

import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from higgs_audio_v2_tokenizer_hf import (
    HiggsAudioV2TokenizerConfig,
    HiggsAudioV2TokenizerModel,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODEC_CONFIG_PATH = os.path.join(SCRIPT_DIR, "higgs_audio_v2_tokenizer_config.json")

SAMPLE_RATE = 24_000
NUM_CODEBOOKS = 8
CODEBOOK_VOCAB = 1026
BOC_ID = 1024  # begin-of-codebook padding (delay pattern)
EOC_ID = 1025  # end-of-codebook
AUDIO_PLACEHOLDER_ID = -100
STOP_CODE = -1

# Codec weights live under this prefix inside the TTS checkpoint.
_CODEC_PREFIX = "tied.embedding.modality_embeddings.0.model."
_AUDIO_EMBED_KEY = "tied.embedding.modality_embeddings.0.embedding.weight"
_TEXT_EMBED_KEY = "tied.embedding.text_embedding.weight"


# ---------------------------------------------------------------------------
# Delay pattern
# ---------------------------------------------------------------------------

def apply_delay_pattern(codes_TN: torch.Tensor) -> torch.Tensor:
    """[T, N] raw codes -> [T + N - 1, N] delayed, BOC/EOC padded."""
    T, N = codes_TN.shape
    out = torch.full((T + N - 1, N), EOC_ID, device=codes_TN.device, dtype=codes_TN.dtype)
    t_idx = torch.arange(T + N - 1, device=codes_TN.device)
    for c in range(N):
        out[t_idx < c, c] = BOC_ID
        out[c : c + T, c] = codes_TN[:, c]
    return out


def reverse_delay_pattern(delayed_LN: torch.Tensor) -> torch.Tensor:
    """[L, N] delayed (L >= N) -> [L - (N - 1), N] raw codes."""
    L, N = delayed_LN.shape
    T = L - (N - 1)
    if T <= 0:
        raise ValueError(f"delayed_LN has L={L}, N={N}; need L >= N")
    out = torch.empty((T, N), device=delayed_LN.device, dtype=delayed_LN.dtype)
    for c in range(N):
        out[:, c] = delayed_LN[c : c + T, c]
    return out


# ---------------------------------------------------------------------------
# Multi-codebook sampler (delay/EOC state machine)
# ---------------------------------------------------------------------------

@dataclass
class HiggsSamplerState:
    num_codebooks: int
    delay_count: int = 0
    eoc_countdown: int | None = None
    generation_done: bool = False
    last_codes: torch.Tensor | None = None


_GREEDY_TEMP_THRESHOLD = 1e-5


def _sample_independent(logits_NV, *, temperature, top_p, top_k):
    if temperature <= _GREEDY_TEMP_THRESHOLD:
        return logits_NV.argmax(dim=-1)

    logits = logits_NV / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = logits.topk(k, dim=-1).values[:, -1:]
        logits = torch.where(logits < kth, float("-inf"), logits)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cum_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        scatter = torch.zeros_like(remove)
        scatter.scatter_(-1, sorted_indices, remove)
        logits = torch.where(scatter, float("-inf"), logits)

    probs = logits.softmax(dim=-1)
    return probs.multinomial(num_samples=1).squeeze(-1)


def sampler_step(logits_NV, state, *, temperature=1.0, top_p=None, top_k=None):
    """One AR step of the multi-codebook sampler. Mutates state in place."""
    N = state.num_codebooks
    if state.generation_done:
        return torch.full((N,), STOP_CODE, dtype=torch.long, device=logits_NV.device)

    codes_N = _sample_independent(
        logits_NV, temperature=temperature, top_p=top_p, top_k=top_k
    ).to(torch.long)

    if state.delay_count < N:
        next_cb = state.delay_count + 1
        if next_cb < N:
            codes_N[next_cb:] = BOC_ID
        state.delay_count += 1
    elif state.eoc_countdown is not None:
        state.eoc_countdown -= 1
        if state.eoc_countdown <= 0:
            state.generation_done = True
    elif int(codes_N[0].item()) == EOC_ID:
        if N <= 2:
            state.generation_done = True
        else:
            state.eoc_countdown = N - 2

    if not state.generation_done:
        state.last_codes = codes_N.clone()

    return codes_N


# ---------------------------------------------------------------------------
# Fused multi-codebook embedding (also the tied output head)
# ---------------------------------------------------------------------------

class FusedCodebookEmbedding(torch.nn.Module):
    """One [N*V, D] weight; embed = sum over codebooks, head = single linear."""

    def __init__(self, num_codebooks, vocab_size, hidden_size):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(num_codebooks * vocab_size, hidden_size)
        )
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size

    def embed(self, codes_LN: torch.Tensor) -> torch.Tensor:
        offsets = (
            torch.arange(self.num_codebooks, device=codes_LN.device, dtype=codes_LN.dtype)
            * self.vocab_size
        )
        return F.embedding(codes_LN + offsets, self.weight).sum(dim=-2)

    def head(self, hidden_LD: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_LD, self.weight)
        return logits.reshape(hidden_LD.shape[0], self.num_codebooks, self.vocab_size)


# ---------------------------------------------------------------------------
# Codec wrapper (encode ref audio / decode generated codes)
# ---------------------------------------------------------------------------

class HiggsAudioCodec:
    def __init__(self, model: HiggsAudioV2TokenizerModel, device: torch.device):
        self.model = model
        self.device = device

    @classmethod
    def load(cls, ckpt_dir: str, device, dtype=torch.float32) -> "HiggsAudioCodec":
        """Codec weights are extracted from the TTS checkpoint itself.

        fp32 by default: the decode ConvTranspose stack is unstable in bf16.
        """
        with open(CODEC_CONFIG_PATH) as f:
            cfg_dict = json.load(f)
        for k in ("architectures", "torch_dtype", "transformers_version"):
            cfg_dict.pop(k, None)
        config = HiggsAudioV2TokenizerConfig(**cfg_dict)
        model = HiggsAudioV2TokenizerModel(config).to(dtype=dtype).eval()

        state = {}
        from safetensors import safe_open

        for shard in _checkpoint_shards(ckpt_dir):
            with safe_open(os.path.join(ckpt_dir, shard), framework="pt") as f:
                for key in f.keys():
                    if key.startswith(_CODEC_PREFIX):
                        state[key[len(_CODEC_PREFIX):]] = f.get_tensor(key)
        if not state:
            raise FileNotFoundError(
                f"No codec weights under {_CODEC_PREFIX!r} in {ckpt_dir}"
            )
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > len(state) // 2:
            raise RuntimeError(
                f"Codec load too sparse: {len(missing)} missing / {len(state)} loaded"
            )
        model = model.to(device=device)
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model, torch.device(device))

    @torch.inference_mode()
    def encode_reference(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Mono float32 waveform -> [T, num_codebooks] int64 codes (CPU)."""
        import torchaudio.functional as AF

        wav = waveform.reshape(1, 1, -1).to(torch.float32)
        if sample_rate != SAMPLE_RATE:
            wav = AF.resample(wav, sample_rate, SAMPLE_RATE)
        if wav.shape[-1] < SAMPLE_RATE:  # encoder errors on clips < 1 s
            wav = F.pad(wav, (0, SAMPLE_RATE - wav.shape[-1]))
        dtype = next(self.model.parameters()).dtype
        wav = wav.to(device=self.device, dtype=dtype)
        codes_BNT = self.model.encode(wav).audio_codes
        return codes_BNT.squeeze(0).transpose(0, 1).to(torch.long).cpu()

    @torch.inference_mode()
    def decode(self, codes_TN: torch.Tensor) -> torch.Tensor:
        """[T, num_codebooks] -> mono float32 waveform [L] (CPU)."""
        codes_BNT = codes_TN.transpose(0, 1).unsqueeze(0).to(self.device, torch.long)
        return self.model.decode(codes_BNT).audio_values.squeeze(0).squeeze(0).float().cpu()


def _checkpoint_shards(ckpt_dir: str) -> list[str]:
    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    return ["model.safetensors"]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

class HiggsTTS:
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16, progress_cb=None):
        self.device = torch.device(device)
        self.dtype = dtype
        self.progress_cb = progress_cb

        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        text_cfg = dict(cfg["text_config"])
        text_cfg.pop("architectures", None)
        config = Qwen3Config(**text_cfg)
        # rope_theta=1e6 must survive config translation (rope_parameters in
        # transformers >= 5; flat rope_theta before).
        rope = getattr(config, "rope_parameters", None) or {}
        theta = rope.get("rope_theta", getattr(config, "rope_theta", None))
        if int(theta or 0) != int(text_cfg["rope_parameters"]["rope_theta"]):
            raise RuntimeError(f"rope_theta lost in config translation: {theta}")

        # Build on meta, then assign real tensors from the checkpoint (no
        # init cost, no double memory).
        with torch.device("meta"):
            backbone = Qwen3Model(config)

        from safetensors import safe_open

        backbone_sd = {}
        audio_embed_weight = None
        for shard in _checkpoint_shards(model_dir):
            with safe_open(os.path.join(model_dir, shard), framework="pt") as f:
                for key in f.keys():
                    if key.startswith("body.layers."):
                        backbone_sd[key[len("body."):]] = f.get_tensor(key)
                    elif key == "body.norm.weight":
                        backbone_sd["norm.weight"] = f.get_tensor(key)
                    elif key == _TEXT_EMBED_KEY:
                        backbone_sd["embed_tokens.weight"] = f.get_tensor(key)
                    elif key == _AUDIO_EMBED_KEY:
                        audio_embed_weight = f.get_tensor(key)
        if audio_embed_weight is None:
            raise FileNotFoundError(f"{_AUDIO_EMBED_KEY} not found in checkpoint")

        missing, unexpected = backbone.load_state_dict(
            backbone_sd, strict=False, assign=True
        )
        missing = [m for m in missing if not m.endswith("inv_freq")]
        if missing or unexpected:
            raise RuntimeError(f"backbone load mismatch: {missing=} {unexpected=}")
        # rotary_emb.inv_freq is a non-persistent buffer left on meta — rebuild.
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        backbone.rotary_emb = Qwen3RotaryEmbedding(config=config, device="cpu")
        self.backbone = backbone.to(device=self.device, dtype=dtype).eval()

        # Fused codebook embedding tied as output head; bf16 to match the
        # backbone (fp32 fused embed accumulates ~1 ULP per AR step).
        self.audio_embed = FusedCodebookEmbedding(
            NUM_CODEBOOKS, CODEBOOK_VOCAB, config.hidden_size
        )
        self.audio_embed.weight = torch.nn.Parameter(
            audio_embed_weight.to(device=self.device, dtype=dtype),
            requires_grad=False,
        )

        self.codec = HiggsAudioCodec.load(model_dir, device=self.device)

        raw = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw)
        vocab = dict(self.tokenizer.get_added_vocab())
        for tok in ("<|tts|>", "<|ref_audio|>", "<|text|>", "<|audio|>"):
            if tok not in vocab:
                raise ValueError(f"Tokenizer is missing Higgs TTS special: {tok}")
        self.tts_id = vocab["<|tts|>"]
        self.ref_audio_id = vocab["<|ref_audio|>"]
        self.text_id = vocab["<|text|>"]
        self.audio_id = vocab["<|audio|>"]
        self.ref_text_id = vocab.get("<|ref_text|>")

    def build_prompt(self, text, *, num_ref_tokens=0, reference_text=None) -> list[int]:
        ids = [self.tts_id]
        if reference_text and num_ref_tokens > 0 and self.ref_text_id is not None:
            ids.append(self.ref_text_id)
            ids.extend(self.tokenizer.encode(reference_text, add_special_tokens=False))
        if num_ref_tokens > 0:
            ids.append(self.ref_audio_id)
            ids.extend([AUDIO_PLACEHOLDER_ID] * num_ref_tokens)
        ids.append(self.text_id)
        ids.extend(self.tokenizer.encode(text, add_special_tokens=False))
        ids.append(self.audio_id)
        return ids

    @torch.inference_mode()
    def synthesize(
        self,
        text,
        *,
        ref_codes_TN=None,
        ref_text=None,
        temperature=0.8,
        top_k=50,
        top_p=None,
        max_new_tokens=2048,
        seed=None,
    ):
        """Synthesize text -> (waveform [L] fp32 CPU, codes [T, N], num AR steps)."""
        if seed is not None:
            torch.manual_seed(seed)

        ref_delayed = None
        num_ref = 0
        if ref_codes_TN is not None:
            ref_delayed = apply_delay_pattern(ref_codes_TN.to(torch.long))
            num_ref = ref_delayed.shape[0]

        ids = self.build_prompt(text, num_ref_tokens=num_ref, reference_text=ref_text)
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)

        placeholder = ids_t == AUDIO_PLACEHOLDER_ID
        safe_ids = torch.where(placeholder, torch.zeros_like(ids_t), ids_t)
        embeds = self.backbone.embed_tokens(safe_ids)
        if num_ref:
            embeds[placeholder] = self.audio_embed.embed(
                ref_delayed.to(self.device)
            ).to(embeds.dtype)

        from transformers import DynamicCache

        cache = DynamicCache()
        out = self.backbone(
            inputs_embeds=embeds.unsqueeze(0), past_key_values=cache, use_cache=True
        )
        hidden = out.last_hidden_state[0, -1]

        state = HiggsSamplerState(num_codebooks=NUM_CODEBOOKS)
        delayed_rows = []
        for step_i in range(max_new_tokens):
            logits = self.audio_embed.head(hidden.unsqueeze(0)).float()[0]  # [N, V]
            codes = sampler_step(
                logits, state, temperature=temperature, top_p=top_p, top_k=top_k
            )
            if int(codes[0].item()) == STOP_CODE:
                break
            delayed_rows.append(codes)
            if state.generation_done:
                break
            if self.progress_cb and (step_i + 1) % 100 == 0:
                self.progress_cb(step_i + 1)
            emb = self.audio_embed.embed(codes.to(self.device).unsqueeze(0))
            out = self.backbone(
                inputs_embeds=emb.unsqueeze(0).to(self.dtype),
                past_key_values=cache,
                use_cache=True,
            )
            hidden = out.last_hidden_state[0, -1]

        if len(delayed_rows) < NUM_CODEBOOKS:
            raise RuntimeError(
                f"Generation produced only {len(delayed_rows)} steps; no audio."
            )
        delayed_LN = torch.stack(delayed_rows).cpu()
        codes_TN = reverse_delay_pattern(delayed_LN)
        # Any stray BOC/EOC inside the data region -> code 0 before codec decode.
        codes_TN = torch.where(codes_TN >= 1024, torch.zeros_like(codes_TN), codes_TN)
        waveform = self.codec.decode(codes_TN)
        return waveform, codes_TN, len(delayed_rows)
