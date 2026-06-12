#!/usr/bin/env python3
"""
Interactive TTS with bosonai/higgs-audio-v3-tts-4b — pure command line, no
SGLang serving stack (see higgs_tts_pipeline.py for the implementation).

Each input is synthesized to a 24 kHz wav under ./outputs/. Supports
zero-shot synthesis, voice cloning from a reference clip (+ transcript),
and inline control tags in the text, e.g.:

    <|emotion:amusement|><|sfx:laughter|>Haha, I was not ready for that!
    Hello there <|prosody:pause|> and welcome to the show.

See PROMPTING.md in the model repo for the full 43-tag catalog.
"""

import argparse
import os
import re
import subprocess
import sys
import time
import warnings

# Disable HuggingFace Hub network requests
os.environ["HF_HUB_OFFLINE"] = "1"

# Check for quiet mode early, before imports
_quiet_mode = "-q" in sys.argv or "--quiet" in sys.argv
if _quiet_mode:
    warnings.filterwarnings("ignore")
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    import logging
    logging.disable(logging.WARNING)

import soundfile as sf
import torch

from higgs_tts_pipeline import SAMPLE_RATE, HiggsTTS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "higgs-audio-v3-tts-4b")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")


def load_model(quiet=False):
    """Load the TTS pipeline once."""
    if not quiet:
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("WARNING: CUDA not available, using CPU (very slow)!")
        print(f"Loading model from: {MODEL_PATH}")

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    progress = None if quiet else lambda n: print(f"  [{n} steps...]", file=sys.stderr)
    tts = HiggsTTS(MODEL_PATH, device=device, progress_cb=progress)
    if not quiet:
        print(f"Model loaded in {time.time() - t0:.1f}s")
    return tts


def load_reference(tts, audio_path, ref_text=None, quiet=False):
    """Encode a reference clip for voice cloning -> ([T, 8] codes, transcript)."""
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))  # downmix to mono
    codes = tts.codec.encode_reference(wav, sample_rate=sr)
    if not quiet:
        print(f"  [Reference: {audio_path}, {wav.shape[0]/sr:.1f}s -> {codes.shape[0]} frames]")
    return codes, ref_text


def synthesize_to_file(tts, text, out_path, *, ref=None, temperature=0.8,
                       top_k=50, max_tokens=2048, seed=None, quiet=False):
    """Synthesize text and write a wav. Returns (path, duration_s, gen_time)."""
    ref_codes, ref_text = ref if ref else (None, None)
    t0 = time.time()
    waveform, _, steps = tts.synthesize(
        text,
        ref_codes_TN=ref_codes,
        ref_text=ref_text,
        temperature=temperature,
        top_k=top_k,
        max_new_tokens=max_tokens,
        seed=seed,
    )
    gen_time = time.time() - t0
    duration = waveform.shape[0] / SAMPLE_RATE

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sf.write(out_path, waveform.numpy(), SAMPLE_RATE, subtype="PCM_16")

    if not quiet:
        print(f"  [{steps} steps -> {duration:.1f}s audio in {gen_time:.1f}s, "
              f"{steps/gen_time:.1f} steps/s]", file=sys.stderr)
    return out_path, duration, gen_time


# Voice-chaining reference cap: ~15 s at 25 fps keeps later prompts short.
_CHAIN_REF_MAX_FRAMES = 15 * 25
_TAG_RE = re.compile(r"<\|[^|>]+\|>")


def synthesize_long(tts, text, out_path, *, ref=None, temperature=0.8,
                    top_k=50, max_tokens=2048, seed=None, gap_s=0.4, quiet=False):
    """Paragraph-chunked long-form synthesis.

    The model ends generation at natural utterance length (~20-30 s), so long
    texts are synthesized one paragraph at a time. Voice consistency: the
    first chunk's generated codes become the cloning reference for the rest
    (unless the caller already supplied a reference).
    """
    import numpy as np

    chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(chunks) <= 1:
        return synthesize_to_file(
            tts, text, out_path, ref=ref, temperature=temperature,
            top_k=top_k, max_tokens=max_tokens, seed=seed, quiet=quiet,
        )

    ref_codes, ref_text = ref if ref else (None, None)
    pieces = []
    total_steps = 0
    t0 = time.time()
    for i, chunk in enumerate(chunks):
        waveform, codes, steps = tts.synthesize(
            chunk,
            ref_codes_TN=ref_codes,
            ref_text=ref_text,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_tokens,
            seed=seed if i == 0 else None,
        )
        total_steps += steps
        pieces.append(waveform.numpy())
        if not quiet:
            print(f"  [chunk {i+1}/{len(chunks)}: {steps} steps -> "
                  f"{waveform.shape[0]/SAMPLE_RATE:.1f}s]", file=sys.stderr)
        if ref_codes is None:
            ref_codes = codes[:_CHAIN_REF_MAX_FRAMES]
            ref_text = _TAG_RE.sub("", chunk).strip()

    gen_time = time.time() - t0
    gap = np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.float32)
    full = np.concatenate([p for pair in zip(pieces, [gap] * len(pieces)) for p in pair][:-1])
    duration = full.shape[0] / SAMPLE_RATE

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sf.write(out_path, full, SAMPLE_RATE, subtype="PCM_16")

    if not quiet:
        print(f"  [{len(chunks)} chunks, {total_steps} steps -> {duration:.1f}s "
              f"audio in {gen_time:.1f}s]", file=sys.stderr)
    return out_path, duration, gen_time


def play_audio(path):
    """Play a wav with aplay if available; silently skip otherwise."""
    try:
        subprocess.run(["aplay", "-q", path], check=False)
    except FileNotFoundError:
        print("  [aplay not found; skipping playback]", file=sys.stderr)


def next_output_path():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(OUTPUT_DIR, f"higgs_{stamp}.wav")
    n = 1
    while os.path.exists(path):
        path = os.path.join(OUTPUT_DIR, f"higgs_{stamp}_{n}.wav")
        n += 1
    return path


def interactive_chat(tts, max_tokens, temperature, top_k, ref, autoplay, quiet=False):
    """Run an interactive TTS session."""
    if not quiet:
        print("\n" + "=" * 50)
        print("Interactive TTS (higgs-audio-v3-tts-4b)")
        print("Type text to synthesize it to ./outputs/.")
        print("Commands: /voice <wav> [transcript], /novoice, /play on|off,")
        print("          /tokens <n>, /temp <t>, /topk <k>, /last, /quit")
        print("Inline tags work, e.g. <|emotion:elation|>, <|sfx:laughter|>Haha")
        print("=" * 50 + "\n")
        if ref:
            print(f"Voice cloning active.")

    current_max_tokens = max_tokens
    current_temp = temperature
    current_top_k = top_k
    last_path = None

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["/quit", "/exit", "/q"]:
                if not quiet:
                    print("Goodbye!")
                break
            elif user_input.lower().startswith("/voice "):
                rest = user_input[7:].strip()
                parts = rest.split(None, 1)
                audio_path = parts[0]
                transcript = parts[1] if len(parts) > 1 else None
                if not os.path.isfile(audio_path):
                    print(f"File not found: {audio_path}", file=sys.stderr)
                    continue
                try:
                    ref = load_reference(tts, audio_path, transcript, quiet=quiet)
                    print("Voice reference set." +
                          ("" if transcript else " (Tip: add the transcript after the path for better cloning.)"))
                except Exception as e:
                    print(f"Failed to encode reference: {e}", file=sys.stderr)
                continue
            elif user_input.lower() == "/novoice":
                ref = None
                print("Voice reference cleared (zero-shot).")
                continue
            elif user_input.lower().startswith("/play"):
                arg = user_input[5:].strip().lower()
                if arg in ("on", "off"):
                    autoplay = arg == "on"
                    print(f"Autoplay {'on' if autoplay else 'off'}.")
                elif last_path:
                    play_audio(last_path)
                else:
                    print("Nothing to play yet.", file=sys.stderr)
                continue
            elif user_input.lower() == "/last":
                print(last_path if last_path else "Nothing synthesized yet.")
                continue
            elif user_input.lower().startswith("/tokens "):
                try:
                    current_max_tokens = int(user_input[8:].strip())
                    if not quiet:
                        print(f"Max tokens set to {current_max_tokens}")
                except ValueError:
                    print("Invalid number", file=sys.stderr)
                continue
            elif user_input.lower().startswith("/temp "):
                try:
                    current_temp = float(user_input[6:].strip())
                    if not quiet:
                        print(f"Temperature set to {current_temp}")
                except ValueError:
                    print("Invalid number", file=sys.stderr)
                continue
            elif user_input.lower().startswith("/topk "):
                try:
                    current_top_k = int(user_input[6:].strip())
                    if not quiet:
                        print(f"Top-k set to {current_top_k}")
                except ValueError:
                    print("Invalid number", file=sys.stderr)
                continue
            elif user_input.lower() == "/help":
                print("Commands:")
                print("  /voice <wav> [transcript] - Clone voice from a reference clip")
                print("  /novoice                  - Back to zero-shot voice")
                print("  /play [on|off]            - Replay last / toggle autoplay")
                print("  /last                     - Print last output path")
                print("  /tokens <n>               - Max AR steps (current: {}, 25/s of audio)".format(current_max_tokens))
                print("  /temp <t>                 - Temperature (current: {})".format(current_temp))
                print("  /topk <k>                 - Top-k (current: {})".format(current_top_k))
                print("  /quit                     - Exit")
                continue

            out_path = next_output_path()
            try:
                path, duration, gen_time = synthesize_to_file(
                    tts, user_input, out_path,
                    ref=ref, temperature=current_temp, top_k=current_top_k,
                    max_tokens=current_max_tokens, quiet=quiet,
                )
            except Exception as e:
                print(f"Synthesis failed: {e}", file=sys.stderr)
                continue

            last_path = path
            print(f"\nAudio: {path} ({duration:.1f}s)\n")
            if autoplay:
                play_audio(path)

        except KeyboardInterrupt:
            if not quiet:
                print("\nGoodbye!")
            break
        except EOFError:
            if not quiet:
                print("\nGoodbye!")
            break


def main():
    parser = argparse.ArgumentParser(
        description="Interactive TTS with higgs-audio-v3-tts-4b (no serving stack)"
    )
    parser.add_argument("--prompt", "-p", help="Single text to synthesize (non-interactive), or '-' for stdin")
    parser.add_argument("--output", "-o", help="Output wav path (single prompt mode; default: ./outputs/higgs_<ts>.wav)")
    parser.add_argument("--ref-audio", help="Reference wav for voice cloning")
    parser.add_argument("--ref-text", help="Transcript of the reference audio (improves cloning)")
    parser.add_argument("--max-tokens", "-m", type=int, default=2048,
                        help="Max AR steps; 25 steps per second of audio (default: 2048 = ~80s)")
    parser.add_argument("--temperature", "-t", type=float, default=0.8, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--split-paragraphs", action="store_true",
                        help="Long-form mode: synthesize per paragraph (blank-line separated), "
                             "chaining the first chunk's voice, and concatenate")
    parser.add_argument("--play", action="store_true", help="Play audio after synthesis (aplay)")
    parser.add_argument("--quiet", "-q", action="store_true", help="Minimal output, no status messages")
    args = parser.parse_args()

    tts = load_model(quiet=args.quiet)

    ref = None
    if args.ref_audio:
        ref = load_reference(tts, args.ref_audio, args.ref_text, quiet=args.quiet)

    if args.prompt:
        if args.prompt == "-":
            text = sys.stdin.read().strip()
        elif os.path.isfile(args.prompt):
            with open(args.prompt, "r") as f:
                text = f.read().strip()
        else:
            text = args.prompt

        out_path = args.output or next_output_path()
        synth = synthesize_long if args.split_paragraphs else synthesize_to_file
        path, duration, _ = synth(
            tts, text, out_path,
            ref=ref, temperature=args.temperature, top_k=args.top_k,
            max_tokens=args.max_tokens, seed=args.seed, quiet=args.quiet,
        )
        print(path)
        if args.play:
            play_audio(path)
    else:
        interactive_chat(
            tts, args.max_tokens, args.temperature, args.top_k,
            ref, args.play, quiet=args.quiet,
        )


if __name__ == "__main__":
    main()
