#!/usr/bin/env python3
"""Continuous GPT-style interactive chat with image input and generated image display."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import OUT_DIR, get_brain

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
from aiecosystem.types import image_to_data_url


def _maybe_open_image(path: Path, auto_open: bool) -> None:
    if not auto_open:
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    parser = argparse.ArgumentParser(description="Continuous AIEcosystem chat with image support")
    parser.add_argument("--model", default="primary", help="Model ID to chat with (default: primary)")
    parser.add_argument("--system", default=None, help="Optional system prompt")
    parser.add_argument("--open", action="store_true", help="Open generated images with xdg-open")
    args = parser.parse_args()

    brain = get_brain()
    model_id = args.model
    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    pending_images: list[Path] = []
    active_loras: list[str] = []
    last_saved_image: Path | None = None
    image_counter = 0

    print("=== AIEcosystem Continuous Chat ===")
    print(f"Model: {model_id}")
    print("Commands: /img <path>  /gen <prompt>  /lora <id|clear>  /model <id>  /show  /clear  /quit")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_text:
            continue

        if user_text in ("/quit", "/exit"):
            print("Bye.")
            break

        if user_text == "/clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            pending_images.clear()
            print("[cleared conversation history]")
            continue

        if user_text.startswith("/model "):
            model_id = user_text.split(None, 1)[1].strip() or "primary"
            print(f"[switched model -> {model_id}]")
            continue

        if user_text.startswith("/img ") or user_text.startswith("/image "):
            raw_path = user_text.split(None, 1)[1].strip()
            img_path = Path(raw_path).expanduser()
            if not img_path.is_file():
                print(f"[error] image not found: {img_path}")
            else:
                pending_images.append(img_path)
                print(f"[attached image: {img_path}]")
            continue

        if user_text == "/show":
            if last_saved_image and last_saved_image.is_file():
                print(f"[last image: {last_saved_image}]")
                _maybe_open_image(last_saved_image, auto_open=True)
            else:
                print("[no generated image yet]")
            continue

        if user_text.startswith("/lora "):
            lora_arg = user_text.split(None, 1)[1].strip()
            if lora_arg in ("clear", "none", "off"):
                active_loras.clear()
                print("[cleared active LoRAs]")
            elif lora_arg:
                active_loras.append(lora_arg)
                print(f"[active LoRAs: {', '.join(active_loras)}]")
            continue

        if user_text.startswith("/gen "):
            gen_prompt = user_text.split(None, 1)[1].strip()
            if not gen_prompt:
                print("[usage: /gen <prompt>]")
                continue
            try:
                gen_img = brain.generate_image(
                    gen_prompt,
                    loras=active_loras or None,
                    enhance_prompt=False,
                )
            except Exception as exc:
                print(f"[error] {exc}")
                continue
            image_counter += 1
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = OUT_DIR / f"chat_{image_counter:03d}.png"
            gen_img.save(out_path)
            last_saved_image = out_path
            print(f"[image saved: {out_path} ({len(gen_img.to_bytes())} bytes)]")
            _maybe_open_image(out_path, auto_open=args.open)
            continue

        if pending_images:
            parts: list[dict] = [{"type": "text", "text": user_text}]
            for img_path in pending_images:
                parts.append({"type": "image_url", "image_url": {"url": image_to_data_url(img_path)}})
            history.append({"role": "user", "content": parts})
            pending_images.clear()
        else:
            history.append({"role": "user", "content": user_text})

        try:
            res = brain.chat(history, model=model_id, max_tokens=2048)
        except Exception as exc:
            history.pop()
            print(f"[error] {exc}")
            continue

        if res.thinking:
            print(f"\n[thinking] {res.thinking.strip()}")

        reply = res.text.strip()
        print(f"\nAssistant> {reply}")
        history.append({"role": "assistant", "content": reply})

        if res.delegation_chain:
            print(f"[chain: {' -> '.join(res.delegation_chain)}]")

        gen_images = res.to_images()
        for gen_img in gen_images:
            image_counter += 1
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = OUT_DIR / f"chat_{image_counter:03d}.png"
            gen_img.save(out_path)
            last_saved_image = out_path
            print(f"[image saved: {out_path} ({len(gen_img.to_bytes())} bytes)]")
            _maybe_open_image(out_path, auto_open=args.open)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
