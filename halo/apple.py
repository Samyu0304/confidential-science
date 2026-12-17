"""Optional in-process MLX inference on Apple silicon. No local model HTTP service."""

from threading import Lock
from .runner import Stopped

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


def load_model(name):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(name)
    lock = Lock()

    def infer(prompt, limit, check):
        with lock:
            check()
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            output = []
            for part in stream_generate(
                model,
                tokenizer,
                prompt=tokens,
                max_tokens=limit,
                sampler=make_sampler(temp=0),
            ):
                check()
                output.append(part.text)
                if part.finish_reason == "length":
                    raise Stopped(
                        "The local model ran out of room. Try a shorter task."
                    )
            return "".join(output).split("</think>")[-1].strip()

    return infer
