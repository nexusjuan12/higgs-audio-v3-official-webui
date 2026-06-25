---
license: apache-2.0
base_model: bosonai/higgs-audio-v3-tts-4b
tags:
- text-to-speech
- tts
- higgs-audio
- gradio
- voice-cloning
language:
- en
- zh
- de
- es
- fr
pipeline_tag: text-to-speech
---

# Higgs Audio v3 Official Web UI

Gradio web UI and standalone CLI for the official Boson AI Higgs Audio v3 checkpoint:

- `bosonai/higgs-audio-v3-tts-4b`
- bundled Higgs Audio v2 tokenizer weights from the official checkpoint
- optional local `openai/whisper-base` transcription for reference prompts

Higgs Audio v3 is a text-to-speech model for expressive speech generation and zero-shot voice cloning. This repo uses the official Boson checkpoint through a standalone PyTorch/Transformers inference port derived from SGLang-Omni, without running the SGLang serving stack.

The model weights are not committed to this repo. Download them locally with `download_higgs_tts.py`.

## Install

```bash
git clone https://github.com/nexusjuan12/higgs-audio-v3-official-webui.git
cd higgs-audio-v3-official-webui

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install torch torchaudio transformers tokenizers safetensors soundfile gradio
.venv/bin/python download_higgs_tts.py
```

For this workstation, the known-good P100 environment used:

```bash
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.4.1+cu121" "torchaudio==2.4.1+cu121"
.venv/bin/python -m pip install \
  "transformers==5.6.0" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "soundfile==0.13.1" "huggingface-hub==1.19.0" "gradio==6.18.0"
```

## Web UI

Start:

```bash
./start_official_webui.sh
```

Default local URL:

```text
http://0.0.0.0:7862/
```

Stop:

```bash
./stop_official_webui.sh
```

The web UI supports:

- plain TTS
- zero-shot voice cloning from reference audio plus transcript
- CPU Whisper auto-transcription for uploaded reference audio
- saved voice prompt library in `voice_prompts/`
- generated output history in `outputs/`
- paragraph splitting for longer text

Use `Save voice prompt as` to save the current reference audio and transcript as paired `.wav` and `.txt` files for reuse.

## CLI

Plain TTS:

```bash
.venv/bin/python chat_higgs_tts.py -p "Hello, this is a test." -o outputs/out.wav
```

Voice cloning:

```bash
.venv/bin/python chat_higgs_tts.py \
  -p "Have a nice day." \
  --ref-audio ref.wav \
  --ref-text "Reference transcript." \
  -o outputs/clone.wav
```

Long-form:

```bash
.venv/bin/python chat_higgs_tts.py -p story.txt --split-paragraphs -o outputs/story.wav
```

## How It Works

The official weights do not have native `transformers` model support. This repo ports the SGLang-Omni inference path into a standalone pipeline:

- stock `transformers.Qwen3Model` backbone with remapped official checkpoint weights
- fused multi-codebook audio embedding/output head
- 8-codebook autoregressive sampling with Higgs delay pattern
- Higgs Audio v2 tokenizer architecture vendored locally
- codec weights extracted from the official TTS checkpoint

The prompt format is:

```text
<|tts|> [<|ref_text|> transcript] [<|ref_audio|> ...] <|text|> text <|audio|>
```

## Environment Overrides

```bash
HIGGS_OFFICIAL_VENV=/path/to/.venv
HIGGS_OFFICIAL_MODEL_DIR=/path/to/higgs-audio-v3-tts-4b
HIGGS_OFFICIAL_ASR_MODEL_DIR=/path/to/whisper-base
HIGGS_OFFICIAL_VOICE_DIR=/path/to/voice_prompts
HIGGS_OFFICIAL_OUTPUT_DIR=/path/to/outputs
HIGGS_OFFICIAL_HOST=0.0.0.0
HIGGS_OFFICIAL_PORT=7862
HIGGS_OFFICIAL_DTYPE=auto
HIGGS_OFFICIAL_ASR_DEVICE=cpu
HIGGS_OFFICIAL_ASR_DTYPE=auto
```

## Licensing

- Code in this repo: Apache-2.0, including portions derived from SGLang-Omni.
- Model weights: distributed by Boson AI under the Boson Higgs Audio v3 Research and Non-Commercial License. Commercial use of the official weights requires a license from Boson AI.
