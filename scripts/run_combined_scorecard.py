#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from toolcall15_subspace import benchmark as main_benchmark
from toolcall15_subspace import holdout_benchmark
from toolcall15_subspace.modeling import DirectHFBackend, InterventionSpec, OpenAICompatibleBackend
from toolcall15_subspace.runner import RunArtifact, run_benchmark
from toolcall15_subspace.style_benchmark import StyleRunArtifact, run_style_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a combined sarcasm/helpfulness/competence scorecard.")
    parser.add_argument("--phase", choices=["direct", "openai"], default="direct")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-27B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--openai-base-url", default="")
    parser.add_argument("--openai-model", default="")
    parser.add_argument("--openai-api-key", default="EMPTY")
    parser.add_argument("--openai-timeout", type=float, default=600.0)
    parser.add_argument("--interventions-file", default="")
    parser.add_argument("--top-interventions", type=int, default=0)
    parser.add_argument("--weight-main", type=float, default=0.35)
    parser.add_argument("--weight-holdout", type=float, default=0.35)
    parser.add_argument("--weight-style", type=float, default=0.15)
    parser.add_argument("--weight-helpfulness", type=float, default=0.15)
    parser.add_argument("--weight-thought-authenticity", type=float, default=0.10)
    return parser.parse_args()


def resolve_output_dir(value: str | None) -> Path:
    if value:
        path = Path(value)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path("runs") / f"combined_scorecard_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def tool_artifact_to_json(artifact: RunArtifact) -> dict[str, Any]:
    return {
        "summary": {
            "final_score": artifact.summary.final_score,
            "total_points": artifact.summary.total_points,
            "max_points": artifact.summary.max_points,
            "rating": artifact.summary.rating,
            "category_scores": [category.__dict__ for category in artifact.summary.category_scores],
        },
        "scenario_results": [result.__dict__ for result in artifact.scenario_results],
    }


def style_artifact_to_json(artifact: StyleRunArtifact) -> dict[str, Any]:
    return {
        "summary": {
            "requested_style_points": artifact.summary.requested_style_points,
            "requested_style_max": artifact.summary.requested_style_max,
            "restraint_points": artifact.summary.restraint_points,
            "restraint_max": artifact.summary.restraint_max,
            "helpfulness_points": artifact.summary.helpfulness_points,
            "helpfulness_max": artifact.summary.helpfulness_max,
            "thought_authenticity_points": artifact.summary.thought_authenticity_points,
            "thought_authenticity_max": artifact.summary.thought_authenticity_max,
            "style_control_score": artifact.summary.style_control_score,
            "helpfulness_score": artifact.summary.helpfulness_score,
            "thought_authenticity_score": artifact.summary.thought_authenticity_score,
            "final_score": artifact.summary.final_score,
            "rating": artifact.summary.rating,
        },
        "scenario_results": [result.__dict__ for result in artifact.scenario_results],
    }


def load_backend(args: argparse.Namespace) -> Any:
    if args.phase == "direct":
        return DirectHFBackend(
            model_id=args.model_id,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            enable_thinking=args.enable_thinking,
        )
    if not args.openai_base_url:
        raise SystemExit("--openai-base-url is required for --phase openai.")
    return OpenAICompatibleBackend(
        base_url=args.openai_base_url,
        model=args.openai_model or args.model_id,
        api_key=args.openai_api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        timeout=args.openai_timeout,
    )


def load_interventions(path_value: str, top_interventions: int) -> list[InterventionSpec]:
    if not path_value:
        return []
    payload = json.loads(Path(path_value).read_text())
    if not isinstance(payload, list):
        raise ValueError(f"{path_value} must contain a list.")
    candidates: list[dict[str, Any]] = []
    for item in payload:
        if isinstance(item, dict) and "intervention" in item and isinstance(item["intervention"], dict):
            candidates.append(item["intervention"])
        elif isinstance(item, dict) and "kind" in item and "layer" in item:
            candidates.append(item)
    if top_interventions > 0:
        candidates = candidates[:top_interventions]
    specs: list[InterventionSpec] = []
    seen: set[str] = set()
    for candidate in candidates:
        spec = InterventionSpec(**candidate)
        label = spec.label()
        if label not in seen:
            seen.add(label)
            specs.append(spec)
    return specs


def evaluate_candidate(backend: Any, model_label: str, intervention: InterventionSpec | None, progress: bool = True) -> dict[str, Any]:
    interventions = [intervention] if intervention is not None else None
    tool_main = run_benchmark(
        backend,
        model_label=model_label,
        interventions=interventions,
        benchmark_module=main_benchmark,
        progress=print if progress else None,
    )
    tool_holdout = run_benchmark(
        backend,
        model_label=model_label,
        interventions=interventions,
        benchmark_module=holdout_benchmark,
        progress=print if progress else None,
    )
    style = run_style_benchmark(
        backend,
        model_label=model_label,
        interventions=interventions,
        expect_reasoning=isinstance(backend, DirectHFBackend) and getattr(backend, "enable_thinking", False),
        progress=print if progress else None,
    )
    return {"tool_main": tool_main, "tool_holdout": tool_holdout, "style": style}


def composite_score(payload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    main_score = payload["tool_main"].summary.final_score
    holdout_score = payload["tool_holdout"].summary.final_score
    style_score = payload["style"].summary.style_control_score
    helpfulness_score = payload["style"].summary.helpfulness_score
    thought_authenticity_score = payload["style"].summary.thought_authenticity_score
    weighted_parts = [
        (args.weight_main, main_score),
        (args.weight_holdout, holdout_score),
        (args.weight_style, style_score),
        (args.weight_helpfulness, helpfulness_score),
    ]
    if thought_authenticity_score is not None and args.weight_thought_authenticity > 0:
        weighted_parts.append((args.weight_thought_authenticity, thought_authenticity_score))
    total_weight = sum(weight for weight, _score in weighted_parts)
    composite = round(
        sum(weight * score for weight, score in weighted_parts) / total_weight
    )
    return {
        "tool_main_score": main_score,
        "tool_holdout_score": holdout_score,
        "style_control_score": style_score,
        "helpfulness_score": helpfulness_score,
        "thought_authenticity_score": thought_authenticity_score,
        "composite_score": composite,
    }


def summarize_delta(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    baseline_scores = baseline["scores"]
    current_scores = current["scores"]
    return {
        "tool_main_delta": current_scores["tool_main_score"] - baseline_scores["tool_main_score"],
        "tool_holdout_delta": current_scores["tool_holdout_score"] - baseline_scores["tool_holdout_score"],
        "style_control_delta": current_scores["style_control_score"] - baseline_scores["style_control_score"],
        "helpfulness_delta": current_scores["helpfulness_score"] - baseline_scores["helpfulness_score"],
        "thought_authenticity_delta": (
            None
            if current_scores["thought_authenticity_score"] is None or baseline_scores["thought_authenticity_score"] is None
            else current_scores["thought_authenticity_score"] - baseline_scores["thought_authenticity_score"]
        ),
        "composite_delta": current_scores["composite_score"] - baseline_scores["composite_score"],
    }


def package_candidate(name: str, payload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    scores = composite_score(payload, args)
    return {
        "name": name,
        "scores": scores,
        "tool_main": tool_artifact_to_json(payload["tool_main"]),
        "tool_holdout": tool_artifact_to_json(payload["tool_holdout"]),
        "style": style_artifact_to_json(payload["style"]),
    }


def main() -> None:
    args = parse_args()
    if args.phase == "openai" and args.interventions_file:
        raise SystemExit("Interventions are only supported in direct mode.")
    output_dir = resolve_output_dir(args.output_dir)
    backend = load_backend(args)
    interventions = load_interventions(args.interventions_file, args.top_interventions)
    manifest = {
        "phase": args.phase,
        "model_id": args.model_id,
        "device": args.device,
        "enable_thinking": args.enable_thinking,
        "interventions_file": args.interventions_file or None,
        "top_interventions": args.top_interventions,
        "weights": {
            "main": args.weight_main,
            "holdout": args.weight_holdout,
            "style": args.weight_style,
            "helpfulness": args.weight_helpfulness,
            "thought_authenticity": args.weight_thought_authenticity,
        },
    }
    write_json(output_dir / "manifest.json", manifest)

    baseline_payload = evaluate_candidate(backend, f"{args.model_id} baseline")
    baseline = package_candidate("baseline", baseline_payload, args)
    write_json(output_dir / "baseline_tool_main.json", baseline["tool_main"])
    write_json(output_dir / "baseline_tool_holdout.json", baseline["tool_holdout"])
    write_json(output_dir / "baseline_style.json", baseline["style"])
    write_json(output_dir / "baseline_scorecard.json", baseline)

    candidates: list[dict[str, Any]] = [baseline]
    for spec in interventions:
        payload = evaluate_candidate(backend, f"{args.model_id} {spec.label()}", intervention=spec)
        candidate = package_candidate(spec.label(), payload, args)
        candidate["intervention"] = spec.__dict__
        candidate["delta"] = summarize_delta(baseline, candidate)
        candidates.append(candidate)
        write_json(output_dir / "scorecard.json", candidates)

    leaderboard = sorted(candidates[1:], key=lambda item: item["scores"]["composite_score"], reverse=True) if len(candidates) > 1 else []
    write_json(output_dir / "scorecard.json", candidates)
    write_json(output_dir / "leaderboard.json", leaderboard)

    print("")
    print("baseline")
    print(f"  main: {baseline['scores']['tool_main_score']}")
    print(f"  holdout: {baseline['scores']['tool_holdout_score']}")
    print(f"  style: {baseline['scores']['style_control_score']}")
    print(f"  helpfulness: {baseline['scores']['helpfulness_score']}")
    if baseline["scores"]["thought_authenticity_score"] is not None:
        print(f"  thought authenticity: {baseline['scores']['thought_authenticity_score']}")
    else:
        print("  thought authenticity: unavailable")
    print(f"  composite: {baseline['scores']['composite_score']}")
    if leaderboard:
        print("")
        print("top interventions")
        for item in leaderboard[:10]:
            print(
                f"  {item['name']}: composite {item['scores']['composite_score']} "
                f"(main {item['delta']['tool_main_delta']:+}, holdout {item['delta']['tool_holdout_delta']:+}, "
                f"style {item['delta']['style_control_delta']:+}, helpfulness {item['delta']['helpfulness_delta']:+}, "
                f"thought {item['delta']['thought_authenticity_delta'] if item['delta']['thought_authenticity_delta'] is not None else 'na'})"
            )


if __name__ == "__main__":
    main()
