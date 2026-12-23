"""Interactive streaming terminal chat for STACK_A2 (and B0 / A2 / C0 / STACK_C0) on Apple Silicon MLX."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

from local_fast_eval import load_arm_mlx
from run_eval import Head, encode, template, tok
from stage2_eval import RAW as S2_RAW

STOP_IDS = {1, 106, 50}
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"


def strip_thought(text: str) -> str:
    return re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.S).strip()


def load_choice(name: str):
    root = Path(__file__).resolve().parent.parent
    stack_a2_path = S2_RAW / "STACK_A2.safetensors"
    if not stack_a2_path.exists():
        stack_a2_path = root / "weights/STACK_A2.safetensors"
    specs = {
        "STACK_A2": ("A2", True, stack_a2_path),
        "STACK_C0": ("C0", True, S2_RAW / "STACK_C0.safetensors"),
        "A2": ("A2", False, S2_RAW / "A2.safetensors"),
        "A1": ("A1", False, S2_RAW / "A1.safetensors"),
        "C0": ("C0", False, S2_RAW / "C0.safetensors"),
        "L14_27": ("B0", True, None),
        "B0": ("B0", False, None),
    }
    arm, bolt, adp = specs[name]
    return load_arm_mlx(arm, adp, bolt_l14_27=bolt)


def stream_reply(head: Head, messages: list[dict], thinking: bool, max_tokens: int, temp: float, top_p: float, show_thought: bool) -> str:
    rendered = template.render(
        messages=messages,
        tools=[],
        bos_token="<bos>",
        enable_thinking=thinking,
        conversational_mode=False,
        add_generation_prompt=True,
    )
    prompt_ids = encode(rendered)
    sampler = make_sampler(temp=temp, top_p=top_p)

    t0 = time.monotonic()
    gen_ids: list[int] = []
    prev_text = ""
    in_thought = False
    started_answer = False

    for token, _ in generate_step(mx.array(prompt_ids), head, max_tokens=max_tokens, sampler=sampler):
        if token in STOP_IDS:
            break
        gen_ids.append(token)
        full = tok.decode(gen_ids, skip_special_tokens=False)
        delta = full[len(prev_text):]
        prev_text = full
        if not delta:
            continue

        # Handle Gemma 4 thought-channel markers cleanly for display
        if "<|channel>thought" in full and not in_thought and "<channel|>" not in full:
            in_thought = True
            if show_thought:
                sys.stdout.write(f"{DIM}[thinking]\n")
                after = full.split("<|channel>thought", 1)[1].lstrip("\n")
                if after:
                    sys.stdout.write(after)
                sys.stdout.flush()
            continue

        if in_thought and "<channel|>" in full:
            in_thought = False
            if show_thought:
                sys.stdout.write(f"\n[/thinking]{RESET}\n\n")
            after = full.split("<channel|>", 1)[1].lstrip("\n")
            if after:
                sys.stdout.write(after)
                started_answer = True
            sys.stdout.flush()
            continue

        if in_thought:
            if show_thought:
                sys.stdout.write(delta)
                sys.stdout.flush()
        else:
            if not started_answer and delta.strip() == "":
                continue
            started_answer = True
            # Avoid printing partial special markers
            if "<|channel" in delta or "channel|>" in delta:
                continue
            sys.stdout.write(delta)
            sys.stdout.flush()

    elapsed = max(time.monotonic() - t0, 1e-6)
    sys.stdout.write(f"\n{DIM}({len(gen_ids)} tok | {len(gen_ids)/elapsed:.1f} tok/s | {elapsed:.1f}s){RESET}\n\n")
    sys.stdout.flush()
    return strip_thought(prev_text)


def main():
    p = argparse.ArgumentParser(description="Interactive terminal chat with MEGAZORD models.")
    p.add_argument("--model", default="STACK_A2", choices=["STACK_A2", "STACK_C0", "A2", "A1", "C0", "L14_27", "B0"])
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy (default), e.g. 0.6 for sampling")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--no-thinking", action="store_true", help="Start with thinking mode disabled")
    p.add_argument("--hide-thought", action="store_true", help="Hide thinking scratchpad in terminal output")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--prompt", default=None, help="Single-shot prompt (non-interactive) and exit")
    args = p.parse_args()

    print(f"{CYAN}Loading {args.model} (BF16 MLX)...{RESET}", flush=True)
    t0 = time.monotonic()
    m = load_choice(args.model)
    head = Head(m)
    print(f"{GREEN}Ready in {time.monotonic()-t0:.1f}s!{RESET}", flush=True)

    thinking = not args.no_thinking
    show_thought = not args.hide_thought
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    if args.prompt is not None:
        messages.append({"role": "user", "content": args.prompt})
        stream_reply(head, messages, thinking, args.max_tokens, args.temp, args.top_p, show_thought)
        return

    print(
        f"{YELLOW}Commands:{RESET} /clear (reset chat) | /think (toggle thinking) | /show (toggle thought display) | /exit\n"
        f"{DIM}Model: {args.model} | thinking={'ON' if thinking else 'OFF'} | max_tokens={args.max_tokens} | temp={args.temp}{RESET}\n"
    )

    while True:
        try:
            user_in = input(f"{GREEN}You > {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue
        if user_in in ("/exit", "/quit"):
            break
        if user_in == "/clear":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            print(f"{YELLOW}Conversation cleared.{RESET}\n")
            continue
        if user_in == "/think":
            thinking = not thinking
            print(f"{YELLOW}Thinking mode: {'ON' if thinking else 'OFF'}{RESET}\n")
            continue
        if user_in == "/show":
            show_thought = not show_thought
            print(f"{YELLOW}Show thought trace: {'ON' if show_thought else 'OFF'}{RESET}\n")
            continue

        messages.append({"role": "user", "content": user_in})
        sys.stdout.write(f"{CYAN}{args.model} > {RESET}")
        sys.stdout.flush()
        try:
            ans = stream_reply(head, messages, thinking, args.max_tokens, args.temp, args.top_p, show_thought)
            messages.append({"role": "assistant", "content": ans})
        except KeyboardInterrupt:
            sys.stdout.write(f"{RESET}\n{YELLOW}[interrupted]{RESET}\n\n")
            messages.pop()


if __name__ == "__main__":
    main()
