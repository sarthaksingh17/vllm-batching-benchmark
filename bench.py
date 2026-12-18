import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BATCH_SIZES = [1, 8, 32, 128]
NEW_TOKENS = 200
TOPICS = ["gravity", "the internet", "vaccines", "black holes",
          "inflation", "photosynthesis", "batteries", "the ocean"]


def make_prompts(n, run):
    return [f"Request {run}-{i}: explain {TOPICS[i % len(TOPICS)]} in simple words."
            for i in range(n)]


def main():
    llm = LLM(
        model=MODEL,
        dtype="half",                  # the T4 has no bfloat16
        max_model_len=2048,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,   # so no run reuses another run's KV cache
    )
    # ignore_eos: every request writes exactly NEW_TOKENS, so runs are comparable
    params = SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)

    llm.generate(make_prompts(8, "warmup"), params, use_tqdm=False)

    rows = []
    for n in BATCH_SIZES:
        prompts = make_prompts(n, n)
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        seconds = time.perf_counter() - start
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        rows.append((n, seconds, tokens / seconds, tokens / seconds / n))

    print()
    print(f"{'requests':>8} {'seconds':>8} {'total tok/s':>12} {'per user tok/s':>15}")
    for n, seconds, total, per_user in rows:
        print(f"{n:>8} {seconds:>8.2f} {total:>12.0f} {per_user:>15.1f}")

    sizes = [str(r[0]) for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.bar(sizes, [r[2] for r in rows])
    left.set_title("Throughput: total tokens/s")
    right.bar(sizes, [r[3] for r in rows])
    right.set_title("Speed each user sees: tokens/s")
    for ax in (left, right):
        ax.set_xlabel("requests at once")
    fig.tight_layout()
    fig.savefig("batching.png", dpi=150)


if __name__ == "__main__":
    main()
