"""Quick chat inference against a Tinker-hosted model (default: Qwen3.8-27B).

Usage:
    uv run python infer.py "你好，介绍一下你自己"
    uv run python infer.py "9.11和9.8哪个大" --effort low
    uv run python infer.py "写一首诗" --model Qwen/Qwen3.8-27B --effort disable --max-tokens 512
"""

from __future__ import annotations

import argparse
import asyncio

import tinker
from tinker_cookbook.renderers import Message, get_renderer, get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer

# Qwen3.8 renderer names expose reasoning effort directly (see tinker_cookbook.renderers.get_renderer).
EFFORT_TO_RENDERER = {
    "xhigh": "qwen3_8_xhigh_reasoning",
    "medium": "qwen3_8_medium_reasoning",
    "low": "qwen3_8_low_reasoning",
    "disable": "qwen3_8_disable_thinking",
}


async def run(prompt: str, model: str, effort: str, max_tokens: int, temperature: float) -> None:
    tokenizer = get_tokenizer(model)
    renderer = get_renderer(EFFORT_TO_RENDERER[effort], tokenizer)

    service_client = tinker.ServiceClient()
    sampling_client = await service_client.create_sampling_client(base_model=model)

    messages: list[Message] = [{"role": "user", "content": prompt}]
    model_input = renderer.build_generation_prompt(messages)

    response = await sampling_client.sample(
        prompt=model_input,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=renderer.get_stop_sequences(),
        ),
    )

    sequence = response.sequences[0]
    message, termination = renderer.parse_response(sequence.tokens)

    print(f"[model={model} effort={effort} tokens={len(sequence.tokens)} termination={termination.value}]\n")
    print(get_text_content(message))


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick Tinker inference")
    parser.add_argument("prompt", nargs="?", default=None, help="用户输入的问题/指令")
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Read the prompt from this file instead of the positional arg -- "
        "use this for large prompts: the Linux kernel caps a single exec() "
        "argument at MAX_ARG_STRLEN (128KiB), well below what a real "
        "execution-transcript synthesis prompt can reach, and passing one "
        "over that limit fails with 'OSError: Argument list too long' "
        "before Python even starts.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B", help="Tinker 上的 base model 名称")
    parser.add_argument(
        "--effort", choices=list(EFFORT_TO_RENDERER), default="xhigh", help="推理/思考强度"
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    if (args.prompt is None) == (args.prompt_file is None):
        parser.error("pass exactly one of the positional prompt or --prompt-file")
    prompt = args.prompt if args.prompt is not None else open(args.prompt_file, encoding="utf-8").read()

    asyncio.run(run(prompt, args.model, args.effort, args.max_tokens, args.temperature))


if __name__ == "__main__":
    main()
