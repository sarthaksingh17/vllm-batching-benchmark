# vLLM batching benchmark on a Colab T4

**Question:** if many requests arrive at once, does the GPU get more work done, or does it just slow down?

## Setup

| | |
|---|---|
| GPU | NVIDIA Tesla T4, 15 GB (free Google Colab) |
| Driver | 580.82.07 (CUDA 13.0) |
| Engine | vLLM 0.32.0, CUDA 12.9 build |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, float16 |
| Requests | 1, 8, 32 and 128, all sent together |
| Output | exactly 200 tokens per request, temperature 0 |
| Prefix caching | off |

## Results

| Requests | Seconds | Total tokens/s | Tokens/s per request |
|---:|---:|---:|---:|
| 1 | 1.13 | 178 | 177.6 |
| 8 | 1.25 | 1282 | 160.3 |
| 32 | 1.75 | 3659 | 114.3 |
| 128 | 2.99 | 8561 | 66.9 |


## What I learned

- Total throughput rose 48x from 1 to 128 requests.
- Each request got about 2.7x slower, because a bigger batch makes each forward pass take longer.
- KV cache memory was not the limit here: vLLM had room for about 929,000 tokens, and this test used a small part of it.

## Limits of this test

- One run per batch size.
- Very short prompts, so this mostly measures decoding.
- A small model, with all requests arriving at the same moment.
- No comparison with another inference engine.

## Run it

Upload `vllm_batching_benchmark.ipynb` to Colab, choose a T4 GPU, run the install cell, restart the session, then run the remaining cells.

`bench.py` is the benchmark script on its own, for any Linux machine with vLLM installed and a supported GPU.
