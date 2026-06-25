#!/usr/bin/env python3
"""Gradio UI for the official Boson Higgs Audio v3 TTS checkpoint."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gradio as gr
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from higgs_tts_pipeline import SAMPLE_RATE, HiggsTTS


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = str(APP_DIR / "higgs-audio-v3-tts-4b")
DEFAULT_ASR_MODEL_PATH = str(Path.home() / "models" / "whisper-base")
DEFAULT_OUTPUT_DIR = str(APP_DIR / "outputs")
DEFAULT_VOICE_DIR = str(APP_DIR / "voice_prompts")

TTS: HiggsTTS | None = None
ASR_MODEL = None
ASR_PROCESSOR = None
ASR_DEVICE = None
ASR_SAMPLE_RATE = 16000


def discover_voice_prompts(voice_dir: Path) -> dict[str, tuple[str, str | None]]:
    prompts: dict[str, tuple[str, str | None]] = {"None": ("", None)}
    if not voice_dir.exists():
        return prompts

    for wav in sorted(voice_dir.glob("*.wav")):
        label = wav.stem.replace("_", " ").title()
        text_path = wav.with_suffix(".txt")
        transcript = text_path.read_text(encoding="utf-8").strip() if text_path.exists() else None
        prompts[label] = (str(wav), transcript)
    return prompts


def voice_prompt_choices(prompts: dict[str, tuple[str, str | None]]) -> list[str]:
    return list(prompts.keys())


def safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "", name.strip())
    stem = re.sub(r"\s+", "_", stem).strip("._- ")
    if not stem:
        raise gr.Error("Enter a voice prompt save name.")
    return stem


def save_voice_prompt(
    prompt_audio: str | None,
    prompt_text: str,
    save_name: str,
    voice_dir: str,
    prompts: dict[str, tuple[str, str | None]],
) -> str | None:
    save_name = (save_name or "").strip()
    if not save_name:
        return None
    if not prompt_audio:
        raise gr.Error("Choose reference audio before saving a voice prompt.")

    stem = safe_stem(save_name)
    out_dir = Path(voice_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = out_dir / f"{stem}.wav"
    text_path = out_dir / f"{stem}.txt"

    if Path(prompt_audio).resolve() != audio_path.resolve():
        shutil.copy2(prompt_audio, audio_path)
    text_path.write_text((prompt_text or "").strip() + "\n", encoding="utf-8")

    label = audio_path.stem.replace("_", " ").title()
    prompts[label] = (str(audio_path), (prompt_text or "").strip())
    return label


def output_history_choices(output_dir: str, limit: int = 100) -> list[tuple[str, str]]:
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return []

    files = sorted(out_dir.glob("*.wav"), key=lambda path: path.stat().st_mtime, reverse=True)
    return [
        (f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime))}  {path.name}", str(path))
        for path in files[:limit]
    ]


def selected_history_audio(path: str | None) -> str | None:
    return path or None


def selected_voice(
    voice_label: str,
    prompts: dict[str, tuple[str, str | None]],
) -> tuple[str | None, str]:
    audio_path, transcript = prompts.get(voice_label, ("", None))
    return audio_path or None, transcript or ""


def load_model(model_path: str, device: str, dtype_name: str) -> None:
    global TTS

    if TTS is not None:
        return

    if dtype_name == "auto":
        dtype = torch.bfloat16 if device != "cpu" and torch.cuda.is_bf16_supported() else torch.float16
    elif dtype_name == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_name == "float16":
        dtype = torch.float16
    elif dtype_name == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    if device == "cpu":
        dtype = torch.float32

    TTS = HiggsTTS(model_path, device=device, dtype=dtype)


def select_asr_dtype(name: str, device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def load_asr_model(model_path: str, device: str, dtype_name: str) -> None:
    global ASR_MODEL, ASR_PROCESSOR, ASR_DEVICE

    if ASR_MODEL is not None and ASR_PROCESSOR is not None and ASR_DEVICE == device:
        return

    ASR_DEVICE = device
    dtype = select_asr_dtype(dtype_name, device)
    ASR_PROCESSOR = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    ASR_MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
    ).to(device).eval()


def transcribe_reference_audio(
    prompt_audio: str | None,
    asr_model_path: str,
    asr_device: str,
    asr_dtype: str,
) -> tuple[str, str]:
    if not prompt_audio:
        return "", "Reference audio cleared."

    try:
        load_asr_model(asr_model_path, asr_device, asr_dtype)
        waveform, sample_rate = torchaudio.load(prompt_audio)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != ASR_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sample_rate, ASR_SAMPLE_RATE)

        inputs = ASR_PROCESSOR(
            waveform.squeeze(0).float().cpu().numpy(),
            sampling_rate=ASR_SAMPLE_RATE,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(asr_device)
        if asr_device != "cpu":
            input_features = input_features.to(next(ASR_MODEL.parameters()).dtype)

        start = time.time()
        with torch.inference_mode():
            predicted_ids = ASR_MODEL.generate(input_features, max_new_tokens=128)
        transcript = ASR_PROCESSOR.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    except Exception as exc:
        raise gr.Error(f"Reference transcription failed: {exc}") from exc

    if not transcript:
        raise gr.Error("Reference transcription returned empty text.")

    return transcript, f"Transcribed reference audio | {time.time() - start:.2f}s"


def load_reference(tts: HiggsTTS, audio_path: str, ref_text: str | None) -> tuple[torch.Tensor, str | None]:
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    wav_t = torch.from_numpy(wav.mean(axis=1))
    codes = tts.codec.encode_reference(wav_t, sample_rate=sr)
    return codes, (ref_text or "").strip() or None


def generate_audio(
    text: str,
    voice_label: str,
    prompt_audio: str | None,
    prompt_text: str,
    save_voice_name: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
    split_paragraphs: bool,
    output_dir: str,
    voice_dir: str,
    prompts: dict[str, tuple[str, str | None]],
) -> tuple[str, str, gr.Dropdown, gr.Dropdown, str, str]:
    if TTS is None:
        raise gr.Error("Model is not loaded.")

    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter text to synthesize.")

    ref = None
    prompt_audio = prompt_audio or None
    if prompt_audio:
        ref = load_reference(TTS, prompt_audio, prompt_text)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"official-higgs-v3-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.wav"

    top_p_value = None if float(top_p) <= 0 else float(top_p)
    top_k_value = None if int(top_k) <= 0 else int(top_k)
    seed_value = None if int(seed) < 0 else int(seed)

    start = time.time()
    if split_paragraphs and "\n\n" in text:
        audio, steps = synthesize_paragraphs(
            TTS,
            text,
            ref=ref,
            temperature=float(temperature),
            top_k=top_k_value,
            top_p=top_p_value,
            max_tokens=int(max_tokens),
            seed=seed_value,
        )
    else:
        ref_codes, ref_text = ref if ref else (None, None)
        audio, _, steps = TTS.synthesize(
            text,
            ref_codes_TN=ref_codes,
            ref_text=ref_text,
            temperature=float(temperature),
            top_k=top_k_value,
            top_p=top_p_value,
            max_new_tokens=int(max_tokens),
            seed=seed_value,
        )

    sf.write(str(out_path), audio.numpy(), SAMPLE_RATE, subtype="PCM_16")
    elapsed = time.time() - start
    duration = audio.shape[0] / SAMPLE_RATE
    mode = "Voice clone" if prompt_audio else "TTS"
    if voice_label and voice_label != "None":
        mode = f"{mode} ({voice_label})"

    saved_label = save_voice_prompt(prompt_audio, prompt_text, save_voice_name, voice_dir, prompts)
    status = f"{mode} | {steps} steps | {duration:.2f}s audio | {elapsed:.2f}s generation | {out_path}"
    if saved_label:
        status = f"{status} | saved voice prompt: {saved_label}"

    return (
        str(out_path),
        status,
        gr.Dropdown(choices=voice_prompt_choices(prompts), value=saved_label or voice_label),
        gr.Dropdown(choices=output_history_choices(output_dir), value=str(out_path)),
        str(out_path),
        "",
    )


def synthesize_paragraphs(
    tts: HiggsTTS,
    text: str,
    *,
    ref: tuple[torch.Tensor, str | None] | None,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    max_tokens: int,
    seed: int | None,
) -> tuple[torch.Tensor, int]:
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    ref_codes, ref_text = ref if ref else (None, None)
    pieces = []
    total_steps = 0
    for index, chunk in enumerate(chunks):
        waveform, codes, steps = tts.synthesize(
            chunk,
            ref_codes_TN=ref_codes,
            ref_text=ref_text,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_tokens,
            seed=seed if index == 0 else None,
        )
        pieces.append(waveform)
        total_steps += steps
        if ref is None and index == 0:
            ref_codes = codes[: 15 * 25]
            ref_text = chunk

    if len(pieces) == 1:
        return pieces[0], total_steps

    gap = torch.zeros(int(0.4 * SAMPLE_RATE), dtype=pieces[0].dtype)
    joined = []
    for index, piece in enumerate(pieces):
        if index:
            joined.append(gap)
        joined.append(piece)
    return torch.cat(joined), total_steps


def build_ui(
    prompts: dict[str, tuple[str, str | None]],
    voice_dir: str,
    output_dir: str,
    asr_model_path: str,
    asr_device: str,
    asr_dtype: str,
) -> gr.Blocks:
    with gr.Blocks(title="Official Higgs Audio v3", fill_height=True) as demo:
        gr.Markdown("# Official Higgs Audio v3")

        with gr.Row(equal_height=False):
            with gr.Column(scale=6, min_width=420):
                text = gr.Textbox(
                    label="Text",
                    lines=7,
                    value="This is a local official Higgs Audio v3 test.",
                )
                with gr.Row():
                    generate = gr.Button("Generate", variant="primary")
                    clear = gr.Button("Clear")

                output_audio = gr.Audio(label="Output", type="filepath", autoplay=True)
                status = gr.Textbox(label="Status", lines=2, interactive=False)

                with gr.Accordion("Output history", open=True):
                    output_history = gr.Dropdown(
                        choices=output_history_choices(output_dir),
                        value=None,
                        label="Generated files",
                    )
                    refresh_history = gr.Button("Refresh History")
                    history_audio = gr.Audio(label="Selected output", type="filepath", buttons=["download"])

            with gr.Column(scale=4, min_width=360):
                voice = gr.Dropdown(
                    choices=list(prompts.keys()),
                    value="None",
                    label="Voice prompt",
                )
                prompt_audio = gr.Audio(label="Reference audio", type="filepath", sources=["upload"])
                prompt_text = gr.Textbox(label="Reference transcript", lines=4)
                save_voice_name = gr.Textbox(
                    label="Save voice prompt as",
                    placeholder="Optional; saved when Generate succeeds",
                )
                transcribe = gr.Button("Transcribe Reference")

                with gr.Accordion("Generation", open=True):
                    max_tokens = gr.Slider(128, 4096, value=2048, step=64, label="Max tokens")
                    temperature = gr.Slider(0, 1.5, value=0.8, step=0.05, label="Temperature")
                    top_k = gr.Slider(0, 200, value=50, step=1, label="Top k")
                    top_p = gr.Slider(0, 1, value=0, step=0.01, label="Top p")
                    seed = gr.Number(value=-1, precision=0, label="Seed")
                    split_paragraphs = gr.Checkbox(value=False, label="Split paragraphs")

        generate.click(
            fn=lambda *args: generate_audio(*args, output_dir, voice_dir, prompts),
            inputs=[
                text,
                voice,
                prompt_audio,
                prompt_text,
                save_voice_name,
                max_tokens,
                temperature,
                top_k,
                top_p,
                seed,
                split_paragraphs,
            ],
            outputs=[output_audio, status, voice, output_history, history_audio, save_voice_name],
        )
        voice.change(
            fn=lambda voice_label: selected_voice(voice_label, prompts),
            inputs=[voice],
            outputs=[prompt_audio, prompt_text],
        )
        prompt_audio.change(
            fn=lambda audio: transcribe_reference_audio(audio, asr_model_path, asr_device, asr_dtype),
            inputs=[prompt_audio],
            outputs=[prompt_text, status],
        )
        transcribe.click(
            fn=lambda audio: transcribe_reference_audio(audio, asr_model_path, asr_device, asr_dtype),
            inputs=[prompt_audio],
            outputs=[prompt_text, status],
        )
        clear.click(
            fn=lambda: ("", "None", None, "", "", None, "", gr.Dropdown(value=None), None),
            outputs=[text, voice, prompt_audio, prompt_text, save_voice_name, output_audio, status, output_history, history_audio],
        )
        refresh_history.click(
            fn=lambda: gr.Dropdown(choices=output_history_choices(output_dir)),
            outputs=[output_history],
        )
        output_history.change(fn=selected_history_audio, inputs=[output_history], outputs=[history_audio])

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--asr-model-path", default=DEFAULT_ASR_MODEL_PATH)
    parser.add_argument("--voice-dir", default=DEFAULT_VOICE_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--server-name", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7862)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--asr-device", default="cpu")
    parser.add_argument("--asr-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_model(args.model_path, args.device, args.dtype)
    prompts = discover_voice_prompts(Path(args.voice_dir))
    demo = build_ui(prompts, args.voice_dir, args.output_dir, args.asr_model_path, args.asr_device, args.asr_dtype)
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
