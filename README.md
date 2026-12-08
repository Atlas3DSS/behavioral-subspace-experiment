# Behavioral Subspace Experiment

This repository adapts a behavioral-subspace workflow to tool-use behavior in `Qwen/Qwen3.5-27B`.

The current focus is ToolCall-15:

- run Qwen directly through Hugging Face so hidden states can be recorded and intervened on
- compare that direct path against an OpenAI-compatible harness path
- search for local channel and residual interventions that change benchmark behavior
- evaluate those interventions on a separate 15-task holdout set to check generalization
- score sarcasm style, helpfulness, and thought authenticity so style steering does not collapse competence

## Why This Repo Exists

The stock direct Hugging Face path for Qwen3.5 can be too slow to use as an intervention search loop if the fast linear-attention stack is missing. This repo packages the practical fixes needed to make that path usable on a single high-memory GPU.

## Utility Bits

These are the speed and workflow utilities that make the experiment practical:

- `scripts/build_causal_conv1d_wheel.sh`
  - downloads `causal-conv1d` source
  - patches the upstream build to honor a targeted architecture list
  - builds a local wheel for the current GPU
  - installs it into `.fastdeps`
- repo-local overlays
  - `.pydeps` holds the newer local `transformers` overlay needed for `qwen3_5`
  - `.fastdeps` holds locally installed acceleration packages such as `causal-conv1d` and `flash-linear-attention`
- `scripts/run_toolcall15_project.sh`
  - runs the direct phase first
  - then runs the OpenAI-compatible harness phase against the same output directory
  - avoids trying to keep both the direct model and vLLM resident on one GPU at the same time
- `scripts/run_combined_scorecard.py`
  - runs the original ToolCall-15 set, the 15-task holdout set, and a 15-task sarcasm/helpfulness style set
  - computes a composite score across competence, style control, helpfulness, and thought authenticity
  - defaults to `--enable-thinking` in direct mode so performative tone-planning in reasoning can be penalized
- `scripts/start_qwen35_vllm_tool_server.sh`
  - brings up the harness endpoint with Qwen tool-calling options enabled

## Layout

- `toolcall15_subspace/`
  - benchmark port, runtime, model backends, activation recorder, interventions, and runner
  - includes both the original ToolCall-15 port and a separate 15-task holdout set
- `scripts/compare_qwen35_toolcall15.py`
  - main experiment entrypoint
  - supports `direct`, `openai`, and `combined` phases
- `scripts/build_causal_conv1d_wheel.sh`
  - fast-kernel builder for the direct HF path
- `scripts/run_toolcall15_project.sh`
  - single-GPU phase runner
- `scripts/start_qwen35_vllm_tool_server.sh`
  - vLLM harness launcher
- `scripts/run_combined_scorecard.py`
  - combined sarcasm/helpfulness/competence scorecard runner
- `QWEN_TOOLCALL15_SUBSPACE.md`
  - usage notes

## Quick Start

Build the local fast kernel for the current GPU:

```bash
scripts/build_causal_conv1d_wheel.sh
```

Run the direct ToolCall-15 baseline and intervention sweep:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/compare_qwen35_toolcall15.py --phase direct
```

Run only the harness baseline against an existing server:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/compare_qwen35_toolcall15.py \
  --phase openai \
  --output-dir runs/<existing_run_dir> \
  --openai-base-url http://localhost:8000/v1 \
  --openai-model Qwen/Qwen3.5-27B
```

Run the full single-GPU workflow:

```bash
scripts/run_toolcall15_project.sh
```

Run the 15-task holdout set instead of the original ToolCall-15 battery:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/compare_qwen35_toolcall15.py \
  --phase direct \
  --benchmark-set holdout
```

Run the combined sarcasm/helpfulness/competence scorecard:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/run_combined_scorecard.py --phase direct
```

Evaluate shortlisted interventions against that combined scorecard:

```bash
/home/orwel/dev_genius/venv/bin/python scripts/run_combined_scorecard.py \
  --phase direct \
  --interventions-file runs/<run_dir>/leaderboard.json \
  --top-interventions 8
```

## Notes

- cold-start weight loading is still a real cost, so the direct path is meant to stay resident and run many evaluations per process
- run artifacts are written under `runs/`
- local overlays, build outputs, and run artifacts are ignored by git
- contributor attribution is documented in `CONTRIBUTORS.md` and in the git history
- thought-authenticity is a heuristic score over surfaced reasoning. It specifically down-scores "helpful model trying to perform sarcasm" traces such as explicit tone-planning and "be sarcastic but stay nice" overlays.
- the OpenAI-compatible harness path does not currently expose reasoning traces, so thought-authenticity is only available in direct runs with thinking enabled

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
