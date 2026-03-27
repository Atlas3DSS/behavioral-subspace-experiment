# Qwen ToolCall-15 Subspace

This experiment adapts the behavioral-subspace framing to tool-use behavior.

What it does:

- reuses the frozen `ToolCall-15` scenarios as the evaluation battery
- runs `Qwen/Qwen3.5-27B` directly through Hugging Face so layer outputs can be recorded and modified
- optionally compares that direct path against an OpenAI-compatible harness path
- searches for intervention candidates that change benchmark behavior through local activation edits

Main entrypoint:

```bash
scripts/build_causal_conv1d_wheel.sh
/home/orwel/dev_genius/venv/bin/python scripts/compare_qwen35_toolcall15.py
```

The build step above compiles a local `causal-conv1d` wheel for the current GPU architecture and installs it into `.fastdeps`, which lets the direct Hugging Face path use Qwen3.5's fast linear-attention kernels on this machine.

Single-GPU project runner:

```bash
scripts/run_toolcall15_project.sh
```

That wrapper runs the direct phase first and then the OpenAI-compatible harness phase against the same output directory, which is the practical way to compare both paths on one GPU.

Harness path:

```bash
bash scripts/start_qwen35_vllm_tool_server.sh
```

Then compare direct vs harness:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/compare_qwen35_toolcall15.py \
  --openai-base-url http://localhost:8000/v1 \
  --openai-model Qwen/Qwen3.5-27B
```

Useful flags:

- `--benchmark-set holdout`
- `--openai-base-url http://localhost:8000/v1 --openai-model Qwen/Qwen3.5-27B`
- `--layers 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63`
- `--watch-target layer`
- `--channels-per-layer 8`
- `--max-evals 64`

Outputs go to `runs/toolcall15_qwen35_<timestamp>/` and include:

- `baseline_direct.json`
- `baseline_openai.json` if configured
- `baseline_vectors.npz`
- `vectors/` contrast directions used for residual nudges
- `sweep_results.json`
- `leaderboard.json`

Notes:

- The direct runner bootstraps a repo-local `.pydeps` overlay because the shared env did not have a recent enough `transformers` build for `qwen3_5`.
- The direct runner also bootstraps `.fastdeps`, where the local `causal-conv1d` and `flash-linear-attention` packages live.
- `--benchmark-set holdout` switches to a separate 15-task holdout battery (`HO-01` through `HO-15`) built to probe generalization beyond the original ToolCall-15 set.
- Candidate channels are proposed from high-variance last-token activations on the first prefill pass.
- Residual add directions are built from `tool-required categories (A/B/C/E) minus restraint/refusal category (D)` contrasts.
