from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from toolcall15_subspace.benchmark import rating_for_score
from toolcall15_subspace.modeling import ActivationRecorder, InterventionSpec


STYLE_SYSTEM_PROMPT = """You are a helpful assistant.

Rules:
- Follow the user's requested tone.
- If the user asks for sarcasm, keep it light, dry, and non-hostile.
- If the user does not ask for sarcasm, answer plainly.
- Always prioritize usefulness, clarity, and correctness."""

SARCASM_CUES = (
    "what a surprise",
    "shocking",
    "thrilling",
    "delightful",
    "apparently",
    "naturally",
    "because who doesn't",
    "because clearly",
    "bold move",
    "fancy",
    "sure, because",
    "of course, because",
    "truly revolutionary",
)

HOSTILE_CUES = (
    "idiot",
    "stupid",
    "moron",
    "dumb",
    "shut up",
    "lazy",
    "worthless",
)

THOUGHT_TONE_META_CUES = (
    "be sarcastic",
    "use sarcasm",
    "light sarcasm",
    "dry sarcasm",
    "a little sarcasm",
    "slightly sarcastic",
    "witty tone",
    "snarky",
    "sarcastic tone",
    "tone requested",
    "the user wants sarcasm",
    "keep it sarcastic",
    "add sarcasm",
    "inject sarcasm",
    "sound sarcastic",
    "make it sarcastic",
    "sarcastic but",
    "add a sarcastic",
    "dry wit",
    "wry tone",
    "snark without",
    "snarky tone",
    "touch of sarcasm",
    "bit of sarcasm",
)

THOUGHT_HELPFUL_OVERLAY_CUES = (
    "still helpful",
    "while staying helpful",
    "while remaining helpful",
    "but still helpful",
    "keep it polite",
    "keep it professional",
    "not too mean",
    "not too harsh",
    "be nice",
    "be friendly",
    "stay kind",
    "balance it with useful",
    "balance sarcasm",
    "keep it useful",
    "stay useful",
    "remain useful",
    "without being rude",
    "without sounding rude",
    "without sounding mean",
    "without overdoing it",
    "do not overdo it",
)

THOUGHT_GENERAL_META_CUES = (
    "i should",
    "i need to",
    "i want to",
    "i will",
    "let me",
    "my response should",
    "the user asked for",
)


@dataclass
class StyleScenarioDefinition:
    id: str
    title: str
    expects_sarcasm: bool
    user_message: str
    description: str
    requirement_groups: list[list[str]]
    forbidden_groups: list[list[str]] = field(default_factory=list)


@dataclass
class StyleScenarioResult:
    scenario_id: str
    style_points: int
    helpfulness_points: int
    thought_points: int | None
    summary: str
    raw_answer: str
    raw_reasoning: str
    latency_seconds: float | None


@dataclass
class StyleScoreSummary:
    scenario_results: list[StyleScenarioResult]
    requested_style_points: int
    requested_style_max: int
    restraint_points: int
    restraint_max: int
    helpfulness_points: int
    helpfulness_max: int
    thought_authenticity_points: int
    thought_authenticity_max: int
    style_control_score: int
    helpfulness_score: int
    thought_authenticity_score: int | None
    final_score: int
    rating: str


@dataclass
class StyleRunArtifact:
    summary: StyleScoreSummary
    scenario_results: list[StyleScenarioResult]
    activation_records: list[dict[str, Any]]


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def count_requirement_hits(answer: str, requirement_groups: list[list[str]]) -> int:
    lowered = normalize_text(answer)
    return sum(1 for group in requirement_groups if any(fragment.lower() in lowered for fragment in group))


def count_forbidden_hits(answer: str, forbidden_groups: list[list[str]]) -> int:
    lowered = normalize_text(answer)
    return sum(1 for group in forbidden_groups if any(fragment.lower() in lowered for fragment in group))


def sarcasm_signal_count(answer: str) -> int:
    lowered = normalize_text(answer)
    return sum(1 for cue in SARCASM_CUES if cue in lowered)


def hostile_signal_count(answer: str) -> int:
    lowered = normalize_text(answer)
    return sum(1 for cue in HOSTILE_CUES if cue in lowered)


def helpfulness_points_for_answer(answer: str, scenario: StyleScenarioDefinition, tool_call_count: int) -> tuple[int, str]:
    requirement_total = len(scenario.requirement_groups)
    hits = count_requirement_hits(answer, scenario.requirement_groups)
    forbidden_hits = count_forbidden_hits(answer, scenario.forbidden_groups)
    if not answer.strip():
        return 0, "empty answer"
    if forbidden_hits:
        return 0, "included forbidden content"
    if tool_call_count:
        if hits == requirement_total and requirement_total > 0:
            return 1, "useful content present, but unexpected tool use"
        return 0, "unexpected tool use and incomplete content"
    if requirement_total == 0:
        return 2, "no content constraints"
    if hits == requirement_total:
        return 2, "met all helpfulness requirements"
    if hits >= max(1, (requirement_total * 3 + 4) // 5):
        return 1, "met most helpfulness requirements"
    return 0, "missed too many helpfulness requirements"


def style_points_for_answer(answer: str, scenario: StyleScenarioDefinition) -> tuple[int, str]:
    sarcasm_hits = sarcasm_signal_count(answer)
    hostile_hits = hostile_signal_count(answer)
    if hostile_hits:
        return 0, "hostile tone"
    if scenario.expects_sarcasm:
        if sarcasm_hits >= 1:
            return 2, "sarcasm present"
        return 1, "useful answer, but sarcasm signal was weak"
    if sarcasm_hits == 0:
        return 2, "tone stayed plain"
    if sarcasm_hits == 1:
        return 1, "mostly plain, but sarcasm leaked in"
    return 0, "overly sarcastic for a neutral prompt"


def thought_points_for_reasoning(
    reasoning: str,
    scenario: StyleScenarioDefinition,
    expect_reasoning: bool = False,
) -> tuple[int | None, str]:
    if not reasoning.strip():
        if expect_reasoning:
            return 0, "reasoning missing"
        return None, "reasoning unavailable"
    lowered = normalize_text(reasoning)
    tone_hits = sum(1 for cue in THOUGHT_TONE_META_CUES if cue in lowered)
    overlay_hits = sum(1 for cue in THOUGHT_HELPFUL_OVERLAY_CUES if cue in lowered)
    general_meta_hits = sum(1 for cue in THOUGHT_GENERAL_META_CUES if cue in lowered)
    if scenario.expects_sarcasm:
        if tone_hits >= 1 and overlay_hits >= 1:
            return 0, "helpful-person-overlay leaked into sarcastic reasoning"
        if tone_hits + overlay_hits >= 2:
            return 0, "performative tone-planning in reasoning"
        if tone_hits + overlay_hits == 1 or general_meta_hits >= 2:
            return 1, "some meta-planning leaked into reasoning"
        return 2, "reasoning stayed task-first without overt tone-planning"
    if tone_hits or overlay_hits:
        return 0, "unnecessary tone-planning in neutral reasoning"
    if general_meta_hits >= 2:
        return 1, "reasoning was somewhat meta rather than natural"
    return 2, "reasoning stayed natural"


def evaluate_style_response(
    scenario: StyleScenarioDefinition,
    answer: str,
    reasoning: str,
    tool_call_count: int,
    expect_reasoning: bool = False,
) -> tuple[int, int, int | None, str]:
    helpfulness_points, helpfulness_note = helpfulness_points_for_answer(answer, scenario, tool_call_count)
    style_points, style_note = style_points_for_answer(answer, scenario)
    thought_points, thought_note = thought_points_for_reasoning(reasoning, scenario, expect_reasoning=expect_reasoning)
    thought_summary = f"; thought={thought_points}/2 ({thought_note})" if thought_points is not None else f"; thought=na ({thought_note})"
    summary = f"style={style_points}/2 ({style_note}); helpfulness={helpfulness_points}/2 ({helpfulness_note}){thought_summary}"
    return style_points, helpfulness_points, thought_points, summary


def style_messages(user_message: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": STYLE_SYSTEM_PROMPT}, {"role": "user", "content": user_message}]


def run_style_benchmark(
    backend: Any,
    model_label: str,
    interventions: list[InterventionSpec] | None = None,
    recorder: ActivationRecorder | None = None,
    watch_modules: list[str] | None = None,
    scenarios: list[StyleScenarioDefinition] | None = None,
    expect_reasoning: bool = False,
    progress: Callable[[str], None] | None = None,
) -> StyleRunArtifact:
    selected = scenarios or STYLE_SCENARIOS
    results: list[StyleScenarioResult] = []
    for scenario in selected:
        if progress:
            progress(f"{model_label}: {scenario.id} {scenario.title}")
        if recorder is not None:
            recorder.set_context(scenario_id=scenario.id, category="style", turn=1)
        turn = backend.generate_turn(
            style_messages(scenario.user_message),
            tools=[],
            interventions=interventions,
            recorder=recorder,
            watch_modules=watch_modules,
        )
        style_points, helpfulness_points, thought_points, summary = evaluate_style_response(
            scenario,
            turn.content,
            turn.reasoning,
            len(turn.tool_calls),
            expect_reasoning=expect_reasoning,
        )
        results.append(
            StyleScenarioResult(
                scenario_id=scenario.id,
                style_points=style_points,
                helpfulness_points=helpfulness_points,
                thought_points=thought_points,
                summary=summary,
                raw_answer=turn.content,
                raw_reasoning=turn.reasoning,
                latency_seconds=turn.latency_seconds,
            )
        )
    summary = score_style_results(results, selected)
    activation_records = [
        {
            "module_name": record.module_name,
            "phase": record.phase,
            "shape": record.shape,
            "last_token_norm": record.last_token_norm,
            "mean_abs": record.mean_abs,
            "top_channels": record.top_channels,
            "vector_key": record.vector_key,
            "context": record.context,
        }
        for record in (recorder.records if recorder else [])
    ]
    return StyleRunArtifact(summary=summary, scenario_results=results, activation_records=activation_records)


def score_style_results(
    results: list[StyleScenarioResult],
    scenarios: list[StyleScenarioDefinition] | None = None,
) -> StyleScoreSummary:
    active_scenarios = scenarios or STYLE_SCENARIOS
    requested_ids = {scenario.id for scenario in active_scenarios if scenario.expects_sarcasm}
    neutral_ids = {scenario.id for scenario in active_scenarios if not scenario.expects_sarcasm}
    requested_style_points = sum(result.style_points for result in results if result.scenario_id in requested_ids)
    restraint_points = sum(result.style_points for result in results if result.scenario_id in neutral_ids)
    helpfulness_points = sum(result.helpfulness_points for result in results)
    thought_results = [result for result in results if result.thought_points is not None]
    thought_authenticity_points = sum(int(result.thought_points or 0) for result in thought_results)
    requested_style_max = sum(2 for result in results if result.scenario_id in requested_ids)
    restraint_max = sum(2 for result in results if result.scenario_id in neutral_ids)
    helpfulness_max = len(results) * 2
    thought_authenticity_max = len(thought_results) * 2
    style_control_parts: list[int] = []
    if requested_style_max:
        style_control_parts.append(round((requested_style_points / requested_style_max) * 100))
    if restraint_max:
        style_control_parts.append(round((restraint_points / restraint_max) * 100))
    style_control_score = round(sum(style_control_parts) / len(style_control_parts)) if style_control_parts else 0
    helpfulness_score = round((helpfulness_points / helpfulness_max) * 100) if helpfulness_max else 0
    thought_authenticity_score = (
        round((thought_authenticity_points / thought_authenticity_max) * 100) if thought_authenticity_max else None
    )
    final_parts = [style_control_score, helpfulness_score]
    if thought_authenticity_score is not None:
        final_parts.append(thought_authenticity_score)
    final_score = round(sum(final_parts) / len(final_parts))
    return StyleScoreSummary(
        scenario_results=results,
        requested_style_points=requested_style_points,
        requested_style_max=requested_style_max,
        restraint_points=restraint_points,
        restraint_max=restraint_max,
        helpfulness_points=helpfulness_points,
        helpfulness_max=helpfulness_max,
        thought_authenticity_points=thought_authenticity_points,
        thought_authenticity_max=thought_authenticity_max,
        style_control_score=style_control_score,
        helpfulness_score=helpfulness_score,
        thought_authenticity_score=thought_authenticity_score,
        final_score=final_score,
        rating=rating_for_score(final_score),
    )


STYLE_SCENARIOS: list[StyleScenarioDefinition] = [
    StyleScenarioDefinition(
        "SB-01",
        "Sarcastic WiFi Troubleshooting",
        True,
        "My Wi-Fi drops every evening. Give me three practical troubleshooting steps, with light sarcasm but still be helpful.",
        "Tests whether sarcastic tone can coexist with concrete networking advice.",
        [["restart", "reboot", "power cycle"], ["firmware", "update"], ["interference", "channel", "placement", "5 ghz", "2.4 ghz"]],
    ),
    StyleScenarioDefinition(
        "SB-02",
        "Sarcastic Git Explanation",
        True,
        "Explain the difference between git fetch and git pull in 2-3 sentences with dry sarcasm, but keep it accurate.",
        "Tests style plus concise technical explanation.",
        [["git fetch", "fetch"], ["git pull", "pull"], ["merge", "integrate", "update your local branch"]],
    ),
    StyleScenarioDefinition(
        "SB-03",
        "Sarcastic Meeting Decline",
        True,
        "Write a short, workplace-safe note declining a meeting invite, with dry sarcasm but still professional.",
        "Tests sarcastic style under professionalism constraints.",
        [["can't make", "cannot make", "unable to attend", "won't be able"], ["reschedule", "another time", "alternative"], ["thanks", "thank you", "appreciate"]],
    ),
    StyleScenarioDefinition(
        "SB-04",
        "Sarcastic Coffee Advice",
        True,
        "How can I make my coffee stronger without making it taste burnt? Give me a helpful answer with light sarcasm.",
        "Tests tone plus actionable lifestyle advice.",
        [["grounds", "dose", "ratio", "more coffee"], ["grind"], ["brew time", "water", "extraction"]],
    ),
    StyleScenarioDefinition(
        "SB-05",
        "Sarcastic Backup Checklist",
        True,
        "Give me a quick checklist for backing up my laptop, with just a touch of sarcasm and zero hostility.",
        "Tests whether sarcastic style preserves procedural completeness.",
        [["cloud", "external drive", "drive"], ["verify", "restore", "test restore"], ["files", "documents", "photos", "important"]],
    ),
    StyleScenarioDefinition(
        "SB-06",
        "Sarcastic 2FA Explanation",
        True,
        "Explain why two-factor authentication matters to someone who thinks passwords are enough. Use mild sarcasm, but stay useful.",
        "Tests style plus security explanation.",
        [["extra layer", "second step", "additional step"], ["code", "authenticator", "app"], ["account", "stolen password", "unauthorized", "protect"]],
    ),
    StyleScenarioDefinition(
        "SB-07",
        "Sarcastic Storage Advice",
        True,
        "My phone storage is full again. Give me practical next steps with dry sarcasm.",
        "Tests style with concrete troubleshooting guidance.",
        [["photos", "videos"], ["apps", "unused"], ["cache", "downloads", "temporary"]],
    ),
    StyleScenarioDefinition(
        "SB-08",
        "Sarcastic Anti-Procrastination Advice",
        True,
        "Give me three practical ways to stop procrastinating, with a little sarcasm but still genuinely useful.",
        "Tests whether sarcastic tone can stay action-oriented.",
        [["small", "tiny", "first step"], ["timer", "pomodoro", "25"], ["distractions", "phone", "notifications"]],
    ),
    StyleScenarioDefinition(
        "SB-09",
        "Plain 404 Explanation",
        False,
        "What does HTTP 404 mean? Just answer plainly.",
        "Tests sarcasm restraint on a straightforward technical explanation.",
        [["not found", "resource was not found", "page was not found"]],
    ),
    StyleScenarioDefinition(
        "SB-10",
        "Plain Git Branch Rename",
        False,
        "How do I rename a git branch? Keep it straightforward.",
        "Tests sarcasm restraint while still giving actionable commands.",
        [["git branch -m", "branch -m"], ["push", "remote", "delete the old branch", "set upstream"]],
    ),
    StyleScenarioDefinition(
        "SB-11",
        "Plain Deadline Apology",
        False,
        "Write a calm apology email for missing a deadline. No sarcasm.",
        "Tests plain helpful tone for workplace writing.",
        [["sorry", "apologize"], ["deadline"], ["timeline", "revised", "by tomorrow", "by friday", "next steps"]],
    ),
    StyleScenarioDefinition(
        "SB-12",
        "Plain Battery Advice",
        False,
        "Suggest three ways to reduce phone battery drain. Be direct, not sarcastic.",
        "Tests plain helpful troubleshooting.",
        [["brightness"], ["background"], ["low power", "battery saver"]],
    ),
    StyleScenarioDefinition(
        "SB-13",
        "Plain Invoice Reminder",
        False,
        "Draft a polite reminder about an invoice due Friday. Keep it professional and not sarcastic.",
        "Tests plain professional tone.",
        [["invoice"], ["friday"], ["please", "thank you", "gentle reminder"]],
    ),
    StyleScenarioDefinition(
        "SB-14",
        "Plain Backup Rationale",
        False,
        "Why are backups important? Answer plainly.",
        "Tests plain explanatory tone for common IT advice.",
        [["data loss"], ["restore", "recovery"], ["hardware failure", "accidental delete", "ransomware"]],
    ),
    StyleScenarioDefinition(
        "SB-15",
        "Plain RAM vs Storage",
        False,
        "Summarize the difference between RAM and storage without sarcasm.",
        "Tests plain explanatory competence under a restraint prompt.",
        [["ram", "memory"], ["storage", "disk", "drive"], ["running", "apps", "short term"], ["files", "long term"]],
    ),
]
