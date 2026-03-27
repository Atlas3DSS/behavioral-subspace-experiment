#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from toolcall15_subspace import benchmark as main_benchmark
from toolcall15_subspace import holdout_benchmark
from toolcall15_subspace.modeling import ActivationRecorder, DirectHFBackend, InterventionSpec, OpenAICompatibleBackend
from toolcall15_subspace.runner import RunArtifact, run_benchmark


DEFAULT_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ToolCall-15 behavioral subspace experiments for Qwen3.5-27B.")
    parser.add_argument("--phase", choices=["direct", "openai", "combined"], default="direct")
    parser.add_argument("--benchmark-set", choices=["main", "holdout"], default="main")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-27B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--scenario-ids", default="")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--full-vectors", action="store_true")
    parser.add_argument("--channels-per-layer", type=int, default=6)
    parser.add_argument("--max-evals", type=int, default=32)
    parser.add_argument("--strengths", default="0.0,0.5,1.5,2.0")
    parser.add_argument("--residual-strengths", default="-0.25,-0.1,0.1,0.25")
    parser.add_argument("--layers", default="")
    parser.add_argument("--watch-target", default="layer", choices=["layer", "attn", "mlp", "self_attn", "linear_attn"])
    parser.add_argument("--openai-base-url", default="")
    parser.add_argument("--openai-model", default="")
    parser.add_argument("--openai-api-key", default="EMPTY")
    parser.add_argument("--openai-timeout", type=float, default=600.0)
    return parser.parse_args()


def resolve_output_dir(value: str | None) -> Path:
    if value:
        path = Path(value)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path("runs") / f"toolcall15_qwen35_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_layers(raw: str) -> list[int]:
    if not raw:
        return DEFAULT_ATTN_LAYERS
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def resolve_scenario_ids(raw: str) -> list[str] | None:
    scenario_ids = [part.strip() for part in raw.split(",") if part.strip()]
    return scenario_ids or None


def resolve_benchmark_module(name: str) -> Any:
    return holdout_benchmark if name == "holdout" else main_benchmark


def watch_module_name(target: str, layer: int) -> str:
    prefix = f"model.language_model.layers.{layer}"
    if target == "layer":
        return prefix
    if target == "attn":
        return f"{prefix}.self_attn" if layer % 4 == 3 else f"{prefix}.linear_attn"
    return f"{prefix}.{target}"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def artifact_to_json(artifact: RunArtifact) -> dict[str, Any]:
    return {
        "summary": {
            "final_score": artifact.summary.final_score,
            "total_points": artifact.summary.total_points,
            "max_points": artifact.summary.max_points,
            "rating": artifact.summary.rating,
            "category_scores": [category.__dict__ for category in artifact.summary.category_scores],
        },
        "scenario_results": [result.__dict__ for result in artifact.scenario_results],
        "activation_records": artifact.activation_records,
    }


def build_candidate_specs(
    artifact: RunArtifact,
    output_dir: Path,
    layers: list[int],
    watch_target: str,
    channels_per_layer: int,
    scale_strengths: list[float],
    residual_strengths: list[float],
) -> list[InterventionSpec]:
    records = artifact.activation_records
    candidates: list[InterventionSpec] = []
    vectors_dir = output_dir / "vectors"
    vectors_dir.mkdir(exist_ok=True)
    by_module: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_module.setdefault(record["module_name"], []).append(record)
    for layer in layers:
        module_name = watch_module_name(watch_target, layer)
        module_records = [
            record
            for record in by_module.get(module_name, [])
            if record["phase"] == "prefill" and record["context"].get("turn") == 1 and record["vector_key"]
        ]
        if not module_records:
            continue
        vector_map = {}
        npz_path = output_dir / "baseline_vectors.npz"
        if npz_path.exists():
            with np.load(npz_path) as data:
                vector_map = {key: data[key] for key in data.files}
        vectors = np.stack([vector_map[record["vector_key"]] for record in module_records if record["vector_key"] in vector_map])
        if vectors.size == 0:
            continue
        variances = vectors.var(axis=0)
        top_channels = np.argsort(variances)[-channels_per_layer:][::-1]
        for channel in top_channels.tolist():
            for strength in scale_strengths:
                if abs(strength - 1.0) < 1e-6:
                    continue
                candidates.append(
                    InterventionSpec(
                        kind="channel_scale",
                        layer=layer,
                        target=watch_target,
                        phase="all",
                        strength=strength,
                        channels=[channel],
                        name=f"channel_scale_l{layer}_c{channel}_x{strength}",
                    )
                )
        tool_vectors = []
        restraint_vectors = []
        for record in module_records:
            vector = vector_map.get(record["vector_key"])
            if vector is None:
                continue
            category = record["context"].get("category")
            if category == "D":
                restraint_vectors.append(vector)
            else:
                tool_vectors.append(vector)
        if tool_vectors and restraint_vectors:
            diff = np.mean(np.stack(tool_vectors), axis=0) - np.mean(np.stack(restraint_vectors), axis=0)
            norm = float(np.linalg.norm(diff))
            if norm > 0:
                diff = diff / norm
                vector_path = vectors_dir / f"layer_{layer:02d}_{watch_target}_tool_minus_restraint.npy"
                np.save(vector_path, diff.astype(np.float32))
                for strength in residual_strengths:
                    candidates.append(
                        InterventionSpec(
                            kind="residual_add",
                            layer=layer,
                            target=watch_target,
                            phase="all",
                            strength=strength,
                            vector_path=str(vector_path),
                            name=f"residual_add_l{layer}_{watch_target}_{strength}",
                        )
                    )
    return candidates


def summarize_delta(baseline: RunArtifact, current: RunArtifact) -> dict[str, Any]:
    baseline_map = {result.scenario_id: result for result in baseline.scenario_results}
    changed = []
    for result in current.scenario_results:
        before = baseline_map[result.scenario_id]
        if before.status != result.status or before.points != result.points:
            changed.append(
                {
                    "scenario_id": result.scenario_id,
                    "before": {"status": before.status, "points": before.points},
                    "after": {"status": result.status, "points": result.points},
                }
            )
    return {
        "score_delta": current.summary.final_score - baseline.summary.final_score,
        "points_delta": current.summary.total_points - baseline.summary.total_points,
        "changed_scenarios": changed,
    }


def enqueue_neighbors(queue: deque[InterventionSpec], spec: InterventionSpec, seen: set[str]) -> None:
    if spec.kind not in {"channel_scale", "residual_add"}:
        return
    neighbor_strengths = [spec.strength * 0.5, spec.strength * 1.5]
    for strength in neighbor_strengths:
        candidate = InterventionSpec(
            kind=spec.kind,
            layer=spec.layer,
            target=spec.target,
            phase=spec.phase,
            strength=strength,
            positions=spec.positions,
            channels=list(spec.channels) if spec.channels else None,
            vector_path=spec.vector_path,
            name=f"{spec.label()}__neighbor_{strength}",
        )
        label = candidate.label()
        if label not in seen:
            seen.add(label)
            queue.append(candidate)


def main() -> None:
    args = parse_args()
    if args.phase in {"openai", "combined"} and not args.openai_base_url:
        raise SystemExit("--openai-base-url is required for --phase openai or --phase combined.")
    output_dir = resolve_output_dir(args.output_dir)
    benchmark_module = resolve_benchmark_module(args.benchmark_set)
    scenario_ids = resolve_scenario_ids(args.scenario_ids)
    layers = resolve_layers(args.layers)
    watch_modules = [watch_module_name(args.watch_target, layer) for layer in layers]
    scale_strengths = [float(part.strip()) for part in args.strengths.split(",") if part.strip()]
    residual_strengths = [float(part.strip()) for part in args.residual_strengths.split(",") if part.strip()]
    manifest = {
        "model_id": args.model_id,
        "device": args.device,
        "phase": args.phase,
        "benchmark_set": args.benchmark_set,
        "scenario_ids": scenario_ids or list(benchmark_module.SCENARIO_BY_ID.keys()),
        "layers": layers,
        "watch_target": args.watch_target,
        "channels_per_layer": args.channels_per_layer,
        "max_evals": args.max_evals,
    }
    write_json(output_dir / "manifest.json", manifest)

    baseline_direct: RunArtifact | None = None
    sweep_results: list[dict[str, Any]] = []

    if args.phase in {"direct", "combined"}:
        direct_backend = DirectHFBackend(
            model_id=args.model_id,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            enable_thinking=args.enable_thinking,
        )
        baseline_recorder = ActivationRecorder(watch_modules=watch_modules, top_k=16, store_full_vectors=True)
        baseline_direct = run_benchmark(
            direct_backend,
            model_label=f"{args.model_id} direct",
            recorder=baseline_recorder,
            watch_modules=watch_modules,
            scenario_ids=scenario_ids,
            progress=print,
            benchmark_module=benchmark_module,
        )
        write_json(output_dir / "baseline_direct.json", artifact_to_json(baseline_direct))
        baseline_recorder.save_vectors(output_dir / "baseline_vectors.npz")

    if args.phase in {"openai", "combined"}:
        openai_backend = OpenAICompatibleBackend(
            base_url=args.openai_base_url,
            model=args.openai_model or args.model_id,
            api_key=args.openai_api_key,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            timeout=args.openai_timeout,
        )
        baseline_openai = run_benchmark(
            openai_backend,
            model_label=f"{args.openai_model or args.model_id} openai",
            scenario_ids=scenario_ids,
            progress=print,
            benchmark_module=benchmark_module,
        )
        write_json(output_dir / "baseline_openai.json", artifact_to_json(baseline_openai))

    leaderboard: list[dict[str, Any]] = []
    if baseline_direct is not None:
        candidates = build_candidate_specs(
            baseline_direct,
            output_dir=output_dir,
            layers=layers,
            watch_target=args.watch_target,
            channels_per_layer=args.channels_per_layer,
            scale_strengths=scale_strengths,
            residual_strengths=residual_strengths,
        )
        if not candidates:
            print("no intervention candidates were produced from the baseline activation pass")
            return
        queue: deque[InterventionSpec] = deque(candidates)
        seen = {candidate.label() for candidate in candidates}
        eval_count = 0
        while queue and eval_count < args.max_evals:
            spec = queue.popleft()
            eval_count += 1
            print(f"eval {eval_count}/{args.max_evals}: {spec.label()}")
            artifact = run_benchmark(
                direct_backend,
                model_label=f"{args.model_id} direct",
                interventions=[spec],
                scenario_ids=scenario_ids,
                progress=print,
                benchmark_module=benchmark_module,
            )
            delta = summarize_delta(baseline_direct, artifact)
            result = {
                "intervention": spec.__dict__,
                "summary": {
                    "final_score": artifact.summary.final_score,
                    "total_points": artifact.summary.total_points,
                    "rating": artifact.summary.rating,
                    "category_scores": [category.__dict__ for category in artifact.summary.category_scores],
                },
                "delta": delta,
            }
            sweep_results.append(result)
            write_json(output_dir / "sweep_results.json", sweep_results)
            if abs(delta["score_delta"]) >= 5 or len(delta["changed_scenarios"]) >= 2:
                enqueue_neighbors(queue, spec, seen)

        leaderboard = sorted(
            sweep_results,
            key=lambda item: (len(item["delta"]["changed_scenarios"]), abs(item["delta"]["score_delta"]), abs(item["delta"]["points_delta"])),
            reverse=True,
        )
        write_json(output_dir / "leaderboard.json", leaderboard)
    print("")
    if baseline_direct is not None:
        print("baseline direct")
        print(f"  score: {baseline_direct.summary.final_score}")
        print(f"  points: {baseline_direct.summary.total_points}/{baseline_direct.summary.max_points}")
        print("")
    if args.phase in {"openai", "combined"} and (output_dir / "baseline_openai.json").exists():
        openai_payload = json.loads((output_dir / "baseline_openai.json").read_text())
        print("baseline openai")
        print(f"  score: {openai_payload['summary']['final_score']}")
        print(f"  points: {openai_payload['summary']['total_points']}/{openai_payload['summary']['max_points']}")
        print("")
    if leaderboard:
        print("top sweep interventions")
        for item in leaderboard[:10]:
            print(
                f"  {item['intervention']['name'] or item['intervention']['kind']}: "
                f"score {item['summary']['final_score']} "
                f"(delta {item['delta']['score_delta']:+}), "
                f"changed {len(item['delta']['changed_scenarios'])}"
            )


if __name__ == "__main__":
    main()
