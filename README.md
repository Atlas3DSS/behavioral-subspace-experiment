# Behavioral Subspace Experiment

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

`certifies_zero_unknowns: false`

- **No empirical results are committed in this repository.** `runs/` is gitignored and absent from the tree. This repository does not demonstrate that any channel-scaling or residual-addition intervention improves `Qwen/Qwen3.5-27B` tool-use accuracy, sarcasm style, helpfulness, or thought authenticity, nor that a reachable behavioral subspace exists.
- **No runtime execution, test suite, or speedup is verified here.** There is no automated test suite, no CI workflow, and no committed GPU throughput, latency, or VRAM measurements. Claims that local fast-kernel builds make direct Hugging Face intervention search usable on one GPU remain unmeasured in this tree.
- **Scoring relies on small deterministic batteries and substring heuristics.** `toolcall15_subspace/benchmark.py` (`TC-01`–`TC-15`) and `holdout_benchmark.py` (`HO-01`–`HO-15`) contain 15 synthetic tool-use scenarios each, anchored to `2026-03-20`. `style_benchmark.py` (`SB-01`–`SB-15`, 8 sarcasm-requested and 7 neutral) grades sarcasm, hostility, helpfulness, and thought authenticity using fixed substring cue lists and keyword requirement groups. Passing these scorers does not establish human-judged tone quality, general reasoning, alignment/refusal robustness, or authentic internal cognition.
- **Implemented runners do not satisfy every validity rule in `Behavioral_subspace_experiment.md`.** The conceptual protocol calls for multi-seed replication, prompt paraphrase sweeps, and separate alignment measurement, whereas `scripts/compare_qwen35_toolcall15.py` and `scripts/run_combined_scorecard.py` default to greedy decoding (`temperature=0.0`) with no seed-replication loop, no paraphrase battery, and no standalone alignment suite. Candidate contrast vectors in `compare_qwen35_toolcall15.py` are built from tool-required (`A/B/C/E`) minus restraint (`D`) activations rather than style contrasts.
- **Model, hardware, and environment assumptions are unpinned and host-specific.** `DirectHFBackend` uses `AutoModelForImageTextToText.from_pretrained(..., trust_remote_code=True)` and hooks `model.language_model.layers.{layer}`, which is specific to Qwen3.5's module layout. Python dependencies (`torch`, `openai`, `vllm`, `.pydeps` `transformers`, `flash-linear-attention`) are neither vendored nor pinned in a lockfile. `scripts/build_causal_conv1d_wheel.sh` pins `causal-conv1d==1.6.1`, defaults `CUDA_HOME` to `/usr/local/cuda-12.8`, and patches an exact upstream `setup.py` block. The shell wrappers (`scripts/*.sh`) still contain legacy author-host default paths for `PYTHON_BIN`, `WHEEL_DIR`, and `VLLM_BIN` that fail unless overridden via environment variables.
- **Repository licensing is unspecified.** No `LICENSE` file is present in the repository (`spdx_id` unset); redistribution and reuse terms are not formally declared.

## What We Can Falsify

| ID | Falsifiable Statement | Binary Kill Condition | Status |
|---|---|---|---|
| F1 | The codebase defines three fixed 15-scenario batteries (`TC-01`–`TC-15`, `HO-01`–`HO-15`, and `SB-01`–`SB-15` split 8 sarcasm-requested / 7 neutral) with deterministic Python evaluators. | Static inspection or importing `toolcall15_subspace` finds a different scenario count, missing IDs, or non-deterministic grading logic. | `not yet falsified` |
| F2 | Running `scripts/compare_qwen35_toolcall15.py --phase direct` on a CUDA GPU with required overlays loads `Qwen/Qwen3.5-27B`, hooks `model.language_model.layers.{layer}`, writes `baseline_direct.json`, `baseline_vectors.npz`, `sweep_results.json`, and `leaderboard.json`, and reproduces identical outputs across repeated greedy (`temperature=0.0`) runs. | Execution raises an import, module-path, CUDA, or OOM error, omits any output artifact, or produces differing greedy outputs under identical weights and environment. | `untested` |
| F3 | Building and installing `causal-conv1d==1.6.1` via `scripts/build_causal_conv1d_wheel.sh` (with valid environment overrides) succeeds for the local CUDA architecture and reduces direct-mode wall-clock latency on `compare_qwen35_toolcall15.py --phase direct` relative to running without `.fastdeps`. | The `setup.py` patch fails to match, wheel compilation fails, or paired direct-mode wall time with `.fastdeps` is greater than or equal to wall time without `.fastdeps`. | `untested` |
| F4 | Evaluating shortlisted `leaderboard.json` interventions via `scripts/run_combined_scorecard.py --phase direct --interventions-file ...` yields at least one intervention with positive `tool_main_delta` or `style_control_delta` while preserving `tool_holdout_delta >= 0` and `helpfulness_delta >= 0`. | Every evaluated intervention produces `tool_holdout_delta < 0`, `helpfulness_delta < 0`, or non-positive delta on both `tool_main` and `style_control`. | `untested` |
| F5 | Paired greedy (`temperature=0.0`) `direct` and `openai` runs against `Qwen/Qwen3.5-27B` via `scripts/run_toolcall15_project.sh` agree on `final_score` and per-scenario verdicts across `TC-01`–`TC-15`. | `baseline_direct.json` and `baseline_openai.json` disagree on `final_score` or on any scenario's pass/fail outcome under matched weights and decoding parameters. | `untested` |
| F6 | The repository shell wrappers (`scripts/build_causal_conv1d_wheel.sh`, `scripts/run_toolcall15_project.sh`, `scripts/start_qwen35_vllm_tool_server.sh`) execute cleanly on a fresh host without setting `PYTHON_BIN`, `WHEEL_DIR`, or `VLLM_BIN`. | Any wrapper defaults to a non-existent author-local binary or wheel path and fails on a clean host. | `falsified` |

## What We Cannot Falsify

The following are chosen human commitments and design priorities; they carry zero weight inside formal or empirical verdicts:

- **Composite weighting and rating thresholds:** The default weights in `scripts/run_combined_scorecard.py` (`0.35` main, `0.35` holdout, `0.15` style, `0.15` helpfulness, `0.10` thought authenticity) and the rating cutoffs in `rating_for_score` (`90`/`75`/`60`/`40`) reflect chosen evaluation priorities rather than empirical quantities.
- **Normative definitions of desirable sarcasm and thought authenticity:** Preferring light, dry, non-hostile sarcasm (`STYLE_SYSTEM_PROMPT`), down-scoring explicit tone-planning phrases inside surfaced `<think>` traces, and choosing these 45 task prompts are value and design choices.
- **Target scope:** Scoping this repository to `Qwen/Qwen3.5-27B`, single-GPU direct-vs-vLLM evaluation, and `ToolCall-15`-derived tasks rather than broader multi-model or safety benchmarks is a project-boundary decision.
- **Attribution and licensing governance:** Documenting contributor attribution in `CONTRIBUTORS.md` and git history, and leaving repository license terms undeclared to date, are governance choices outside empirical evaluation.

## Overview

This repository adapts a behavioral-subspace workflow to tool-use behavior in `Qwen/Qwen3.5-27B`.

The current focus is ToolCall-15:

- run Qwen directly through Hugging Face so hidden states can be recorded and intervened on
- compare that direct path against an OpenAI-compatible harness path
- search for local channel and residual interventions that change benchmark behavior
- evaluate those interventions on a separate 15-task holdout set to check generalization
- score sarcasm style, helpfulness, and thought authenticity with deterministic heuristics alongside tool-call competence so candidate interventions can be screened for capability degradation

## Why This Repo Exists

The stock direct Hugging Face path for Qwen3.5 can be too slow to use as an intervention search loop if the fast linear-attention stack is missing. This repo provides a local `causal-conv1d` wheel builder and single-GPU phase-orchestration scripts intended to support that path on one high-memory GPU; Python overlays (`.pydeps`, `.fastdeps`) and base packages are not vendored in git, and no GPU throughput or memory measurements are committed here.

## Utility Bits

These speed and workflow utilities are included to support single-GPU execution (unmeasured in committed artifacts):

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
- `Behavioral_subspace_experiment.md`
  - conceptual experiment framing and validity criteria
- `CONTRIBUTORS.md`
  - contributor attribution

## Quick Start

Activate your Python environment (with `torch`, `transformers`, `openai`, and any `.pydeps`/`.fastdeps` overlays installed). When invoking the shell wrappers (`scripts/*.sh`), override `PYTHON_BIN`, `WHEEL_DIR`, `VLLM_BIN`, and `CUDA_HOME` as needed for your host because the scripts retain legacy host-specific defaults.

Build the local fast kernel for the current GPU:

```bash
scripts/build_causal_conv1d_wheel.sh
```

Run the direct ToolCall-15 baseline and intervention sweep:

```bash
python3 scripts/compare_qwen35_toolcall15.py --phase direct
```

Run only the harness baseline against an existing server:

```bash
python3 scripts/compare_qwen35_toolcall15.py \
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
python3 scripts/compare_qwen35_toolcall15.py \
  --phase direct \
  --benchmark-set holdout
```

Run the combined sarcasm/helpfulness/competence scorecard:

```bash
python3 scripts/run_combined_scorecard.py --phase direct
```

Evaluate shortlisted interventions against that combined scorecard:

```bash
python3 scripts/run_combined_scorecard.py \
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
