#!/usr/bin/env python

import threading
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
)

# PUBLIC, WORKING MODEL (No auth needed)
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

SYSTEM_PROMPT = (
    "You are a helpful, precise, friendly assistant. "
    "You answer clearly and concisely and provide useful explanations."
)

# Colors for better readability
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init()
    USER = Fore.GREEN
    BOT = Fore.CYAN
    SYS = Fore.MAGENTA
    ERR = Fore.RED
    RESET = Style.RESET_ALL
except:
    USER = BOT = SYS = ERR = RESET = ""


def banner():
    print(f"{SYS}=== Local ChatGPT (Phi-3 Mini 4k Instruct) ==={RESET}")
    print("Type 'quit' to exit.\n")


def load_model():
    print(f"{SYS}Loading model: {MODEL_NAME}...{RESET}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Try 8-bit quantization first (big VRAM savings)
    try:
        from transformers import BitsAndBytesConfig

        qconf = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            torch_dtype=dtype,
            quantization_config=qconf,
        )
        print(f"{SYS}Loaded in 8-bit mode (VRAM optimized).{RESET}")

    except Exception as e:
        print(f"{ERR}8-bit load failed: {e}{RESET}")
        print(f"{SYS}Falling back to normal loading...{RESET}")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto" if device == "cuda" else None,
            torch_dtype=dtype,
        )

    print(f"{SYS}Model ready on {device}.{RESET}")
    return model, tokenizer


def main():
    banner()
    model, tokenizer = load_model()

    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            text = input(f"{USER}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue

        history.append({"role": "user", "content": text})

        # Apply Phi-3 chat template
        inputs = tokenizer.apply_chat_template(
            history,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(model.device)

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_settings = dict(
            input_ids=inputs,
            max_new_tokens=512,
            temperature=0.8,
            top_p=0.95,
            streamer=streamer,
        )

        # Run model.generate in background to enable streaming
        thread = threading.Thread(
            target=model.generate, kwargs=generation_settings
        )
        thread.start()

        print(f"{BOT}Assistant:{RESET} ", end="", flush=True)
        reply = ""

        try:
            for token in streamer:
                print(token, end="", flush=True)
                reply += token
        except KeyboardInterrupt:
            print(f"\n{ERR}[Interrupted]{RESET}")
        finally:
            print()

        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()

