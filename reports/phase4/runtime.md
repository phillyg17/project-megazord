# MEGAZORD · Local teacher checks

We ran the teachers one at a time on a 64 GB M1 Max. Each check used the model’s native template, greedy decoding and a 512-token output limit. We checked the exact answer to an arithmetic question, a structured call to `lookup_bin` with an integer argument, and the final label after a simulated tool result. The harness never executes generated calls or saves reasoning text.

## Results

| Teacher | Reasoning | Passed | Tool exchange | Output tokens | Output tokens/s |
|---|---|---:|---:|---:|---:|
| [Cascade-3](prechecks/cascade_smoke.json) | thinking | 3/3 | 2.66 s | 89 | 33.4 |
| [Muse Glimmer](prechecks/muse_smoke.json) | high | 3/3 | 29.85 s | 161 | 5.4 |
| [Muse Glimmer](prechecks/muse_smoke.json) | xhigh | 3/3 | 29.81 s | 147 | 4.9 |

The rate divides all output tokens, including reasoning, by the combined wall time of the tool request and the follow-up. It includes prompt processing and local API overhead. The first arithmetic request is excluded to reduce startup effects. Each setting had one exchange, with different tokenizers and cache behavior. The second Muse run overlapped with file verification. Use the [Step 0 pilot](../../protocols/phase3_arch_surgery.md) to estimate accepted examples per hour and compare reasoning settings on coding tasks.

## Reproduce the checks

From `megazord/`, run each command separately. The [harness](../../scripts/teacher_smoke.py) checks local files against the [pinned sizes and SHA-256 hashes](prechecks/teacher_files.json), starts a temporary loopback server, runs the checks and shuts down the server.

```sh
python3.11 -B scripts/teacher_smoke.py cascade
python3.11 -B scripts/teacher_smoke.py muse
```

## Cascade-3 30B-A3B · MLX 8-bit

All seven weight shards and five configuration, index and tokenizer files matched the [philipg11 snapshot](https://huggingface.co/philipg11/Nemotron-Labs-Cascade-3-30B-A3B-mlx-8Bit/tree/78ac7b42344e306c803b915d18b7d833806882a2). We used oMLX’s bundled MLX 0.32.4 and MLX-LM 0.32.3.dev8+g0d4d3d04f. We enabled thinking and requested truncation of reasoning from earlier user turns. The harness sends the parsed tool call back without private reasoning.

To start a persistent local server manually, run

```sh
CASCADE_MLX=models/teachers/Nemotron-Cascade
PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \
HF_HUB_OFFLINE=1 python3.11 -B -m mlx_lm server \
  --model "${CASCADE_MLX:?Set CASCADE_MLX to the complete local snapshot}" \
  --host 127.0.0.1 --port 8091 --allowed-origins http://127.0.0.1:8091 \
  --decode-concurrency 1 --prompt-concurrency 1 \
  --chat-template-args '{"enable_thinking":true,"truncate_history_thinking":true}'
```

## Muse Glimmer 1.5 30B · UD-Q6_K_XL

The 26.25 GB file matched the [Unsloth snapshot](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/2dd5a0f81302c37277e463196ef0f0fe71d331ee). We used [llama.cpp b13494](https://github.com/ggml-org/llama.cpp/releases/tag/b13494) with an 8,192-token context. The server’s template endpoint rendered reasoning strengths 256 for `high` and 512 for `xhigh`. These values control the prompt’s reasoning instruction. The output limit is a separate setting.

To start a persistent local server manually with `high` as the default, run

```sh
MUSE_GGUF=models/teachers/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf
models/runtime/llama-b13494/llama-server \
  --model "${MUSE_GGUF:?Set MUSE_GGUF to the complete Muse GGUF}" \
  --offline --host 127.0.0.1 --port 8091 --no-webui --no-mmproj \
  --ctx-size 8192 --parallel 1 --n-gpu-layers 99 --jinja \
  --chat-template-kwargs '{"reasoning_effort":"high"}'
```
