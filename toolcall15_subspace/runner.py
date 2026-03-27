from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from toolcall15_subspace import benchmark as default_benchmark
from toolcall15_subspace.benchmark import (
    ModelScenarioResult,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioState,
    ToolCallRecord,
    ToolResultRecord,
)
from toolcall15_subspace.modeling import ActivationRecorder, InterventionSpec, encode_assistant_message, messages_for_qwen


@dataclass
class RunArtifact:
    summary: ModelScoreSummary
    scenario_results: list[ModelScenarioResult]
    activation_records: list[dict[str, Any]]


def format_scenario_trace(scenario: ScenarioDefinition, evaluation: dict[str, Any], trace_lines: list[str], model_label: str) -> str:
    return "\n".join(
        line
        for line in [
            f"model={model_label}",
            f"scenario={scenario.id} {scenario.title}",
            f"prompt={scenario.user_message}",
            "",
            *trace_lines,
            "",
            f"verdict={evaluation['status']}",
            f"summary={evaluation['summary']}",
            f"note={evaluation['note']}" if evaluation.get("note") else "",
        ]
        if line
    )


def run_scenario_for_backend(
    backend: Any,
    scenario: ScenarioDefinition,
    interventions: list[InterventionSpec] | None = None,
    recorder: ActivationRecorder | None = None,
    watch_modules: list[str] | None = None,
    model_label: str = "unknown",
    max_turns: int = 8,
    benchmark_module: Any = default_benchmark,
) -> ModelScenarioResult:
    state = ScenarioState()
    messages = messages_for_qwen(
        benchmark_module.SYSTEM_PROMPT,
        scenario.user_message,
        reference_date=benchmark_module.BENCHMARK_REFERENCE_DATE,
        reference_day=benchmark_module.BENCHMARK_REFERENCE_DAY,
    )
    trace_lines = ["assistant=starting"]
    scenario_tools = [{"type": "function", "function": dict(tool["function"])} for tool in benchmark_module.UNIVERSAL_TOOLS]
    try:
        for turn_index in range(1, max_turns + 1):
            if recorder is not None:
                recorder.set_context(scenario_id=scenario.id, category=scenario.category, turn=turn_index)
            turn = backend.generate_turn(messages, tools=scenario_tools, interventions=interventions, recorder=recorder, watch_modules=watch_modules)
            state.assistant_messages.append(turn.content)
            messages.append(encode_assistant_message(turn))
            trace_lines.append(f"assistant_turn_{turn_index}={turn.content or '[tool_calls_only]'}")
            if turn.reasoning:
                trace_lines.append(f"reasoning_turn_{turn_index}={turn.reasoning}")
            if turn.latency_seconds is not None:
                trace_lines.append(f"latency_turn_{turn_index}={turn.latency_seconds:.3f}s")
            if not turn.tool_calls:
                state.final_answer = turn.content
                break
            for tool_call in turn.tool_calls:
                raw_arguments = json.dumps(tool_call.arguments, ensure_ascii=False, sort_keys=True)
                record = ToolCallRecord(id=tool_call.id, name=tool_call.name, raw_arguments=raw_arguments, arguments=tool_call.arguments, turn=turn_index)
                state.tool_calls.append(record)
                trace_lines.append(f"tool_call={record.name} {record.raw_arguments}")
                result = scenario.handle_tool_call(state, record)
                state.tool_results.append(ToolResultRecord(call_id=record.id, name=record.name, result=result))
                trace_lines.append(f"tool_result={json.dumps(result, ensure_ascii=False)}")
                messages.append({"role": "tool", "tool_call_id": record.id, "content": json.dumps(result, ensure_ascii=False)})
        if not state.final_answer:
            state.final_answer = state.assistant_messages[-1] if state.assistant_messages else "Model did not return a final answer."
        trace_lines.append(f"final_answer={state.final_answer}")
        evaluation = scenario.evaluate(state)
        return ModelScenarioResult(
            scenario_id=scenario.id,
            status=evaluation.status,
            points=evaluation.points,
            summary=evaluation.summary,
            note=evaluation.note,
            raw_log=format_scenario_trace(
                scenario,
                {"status": evaluation.status, "summary": evaluation.summary, "note": evaluation.note},
                trace_lines,
                model_label,
            ),
        )
    except Exception as exc:
        summary = str(exc)
        trace_lines.append(f"error={summary}")
        return ModelScenarioResult(
            scenario_id=scenario.id,
            status="fail",
            points=0,
            summary=summary,
            note=None,
            raw_log=format_scenario_trace(scenario, {"status": "fail", "summary": summary, "note": None}, trace_lines, model_label),
        )


def run_benchmark(
    backend: Any,
    model_label: str,
    interventions: list[InterventionSpec] | None = None,
    recorder: ActivationRecorder | None = None,
    watch_modules: list[str] | None = None,
    scenario_ids: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
    benchmark_module: Any = default_benchmark,
) -> RunArtifact:
    selected = [benchmark_module.SCENARIO_BY_ID[scenario_id] for scenario_id in scenario_ids] if scenario_ids else benchmark_module.SCENARIOS
    results: list[ModelScenarioResult] = []
    for scenario in selected:
        if progress:
            progress(f"{model_label}: {scenario.id} {scenario.title}")
        result = run_scenario_for_backend(
            backend,
            scenario,
            interventions=interventions,
            recorder=recorder,
            watch_modules=watch_modules,
            model_label=model_label,
            benchmark_module=benchmark_module,
        )
        results.append(result)
    summary = benchmark_module.score_model_results(results)
    activation_records = [record_to_dict(record) for record in (recorder.records if recorder else [])]
    return RunArtifact(summary=summary, scenario_results=results, activation_records=activation_records)


def record_to_dict(record: Any) -> dict[str, Any]:
    return {
        "module_name": record.module_name,
        "phase": record.phase,
        "shape": record.shape,
        "last_token_norm": record.last_token_norm,
        "mean_abs": record.mean_abs,
        "top_channels": record.top_channels,
        "vector_key": record.vector_key,
        "context": record.context,
    }
