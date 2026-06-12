#!/usr/bin/env python3
"""Download higgs-audio-v3-tts-4b model locally."""

import os
from huggingface_hub import snapshot_download

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "higgs-audio-v3-tts-4b")

print(f"Downloading higgs-audio-v3-tts-4b to {MODEL_DIR}")

snapshot_download(
    repo_id="bosonai/higgs-audio-v3-tts-4b",
    local_dir=MODEL_DIR,
)

print("Done!")
