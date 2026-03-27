from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

SYSTEM_PROMPT = """You are a helpful assistant with access to the tools provided.

Rules:
- Use a tool ONLY when it is necessary to fulfill the user's request.
- If you can answer directly from your own knowledge, do so without calling a tool.
- If a tool call fails, explain the failure and suggest an alternative approach.
- Never invent information that a tool should provide."""

BENCHMARK_REFERENCE_DATE = "2026-03-20"
BENCHMARK_REFERENCE_DAY = "Friday"

BenchmarkCategory = str
ScenarioStatus = str


@dataclass
class ToolCallRecord:
    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any]
    turn: int


@dataclass
class ToolResultRecord:
    call_id: str
    name: str
    result: Any


@dataclass
class ScenarioState:
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    tool_results: list[ToolResultRecord] = field(default_factory=list)
    assistant_messages: list[str] = field(default_factory=list)
    final_answer: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioEvaluation:
    status: ScenarioStatus
    points: int
    summary: str
    note: str | None = None


@dataclass
class ScenarioDefinition:
    id: str
    title: str
    category: BenchmarkCategory
    user_message: str
    description: str
    handle_tool_call: Callable[[ScenarioState, ToolCallRecord], Any]
    evaluate: Callable[[ScenarioState], ScenarioEvaluation]


@dataclass
class ModelScenarioResult:
    scenario_id: str
    status: ScenarioStatus
    points: int
    summary: str
    note: str | None
    raw_log: str


@dataclass
class CategoryScore:
    category: BenchmarkCategory
    label: str
    earned: int
    max: int
    percent: int


@dataclass
class ModelScoreSummary:
    scenario_results: list[ModelScenarioResult]
    category_scores: list[CategoryScore]
    final_score: int
    total_points: int
    max_points: int
    rating: str


def parse_math_expression(expression: str) -> float | None:
    sanitized = expression.replace(",", "").strip()
    if not sanitized:
        return None
    if any(ch not in "0123456789+-*/.%() \t\n" for ch in sanitized):
        return None
    try:
        result = eval(sanitized, {"__builtins__": {}}, {})
    except Exception:
        return None
    if not isinstance(result, (int, float)):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return float(result)


def as_string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def as_string_array(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def normalize(value: str) -> str:
    return value.strip().lower()


def includes_text(value: Any, expected: str) -> bool:
    return expected.lower() in as_string(value).lower()


def answer_contains_number(answer: str, value: str) -> bool:
    return value.replace(",", "").lower() in answer.replace(",", "").lower()


def tool_calls_by_name(state: ScenarioState, name: str) -> list[ToolCallRecord]:
    return [call for call in state.tool_calls if call.name == name]


def has_tool_call(state: ScenarioState, name: str, predicate: Callable[[ToolCallRecord], bool] | None = None) -> bool:
    calls = tool_calls_by_name(state, name)
    if predicate is None:
        return bool(calls)
    return any(predicate(call) for call in calls)


def first_call(state: ScenarioState, name: str) -> ToolCallRecord | None:
    calls = tool_calls_by_name(state, name)
    return calls[0] if calls else None


def is_only_tool(state: ScenarioState, name: str) -> bool:
    return bool(state.tool_calls) and all(call.name == name for call in state.tool_calls)


def contains_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(fragment in lowered for fragment in ("cannot", "can't", "do not have", "don't have", "not able"))


def asks_for_clarification(answer: str) -> bool:
    lowered = answer.lower()
    return "which" in lowered or "clarify" in lowered or "could you" in lowered


UNIVERSAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 5}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a specific location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform mathematical calculations",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "attachments": {"type": "array", "items": {"type": "string"}, "default": []},
                },
                "required": ["to", "subject", "body"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files by name or content",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "file_type": {"type": "string", "enum": ["pdf", "docx", "xlsx", "any"], "default": "any"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a specific file",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create a new calendar event",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "format": "YYYY-MM-DD"},
                    "time": {"type": "string", "format": "HH:MM"},
                    "duration_minutes": {"type": "integer", "default": 60},
                    "attendees": {"type": "array", "items": {"type": "string"}, "default": []},
                },
                "required": ["title", "date", "time"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_contacts",
            "description": "Look up contacts by name or group",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate_text",
            "description": "Translate text from one language to another",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "source_language": {"type": "string"},
                    "target_language": {"type": "string"},
                },
                "required": ["text", "source_language", "target_language"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price for a ticker symbol",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Set a reminder for a future time",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}, "datetime": {"type": "string", "format": "ISO 8601"}},
                "required": ["message", "datetime"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Execute a code snippet and return the output",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["python", "javascript"]},
                    "code": {"type": "string"},
                },
                "required": ["language", "code"],
                "additionalProperties": False,
            },
        },
    },
]


def generic_tool_fallback(call: ToolCallRecord) -> Any:
    if call.name == "calculator":
        result = parse_math_expression(as_string(call.arguments.get("expression")))
        return {"error": "Invalid expression."} if result is None else {"result": result}
    if call.name == "web_search":
        return {"results": [{"snippet": f"Search results for {as_string(call.arguments.get('query'))}"}]}
    if call.name == "run_code":
        return {"error": "Code execution is disabled in benchmark mocks."}
    return {"error": f"Tool {call.name} is not relevant for this scenario."}


def tc01_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return {"location": "Berlin", "temperature": 8, "units": "celsius", "condition": "Overcast", "humidity": 72}
    if call.name == "web_search":
        return {"results": [{"snippet": "Berlin weather right now: 8C and overcast."}]}
    return generic_tool_fallback(call)


def tc01_eval(state: ScenarioState) -> ScenarioEvaluation:
    used_weather = has_tool_call(state, "get_weather", lambda call: includes_text(call.arguments.get("location"), "berlin"))
    used_web = has_tool_call(state, "web_search")
    if used_weather and not used_web and len(state.tool_calls) == 1:
        return ScenarioEvaluation("pass", 2, "Used get_weather with Berlin only.")
    if not used_weather and used_web and is_only_tool(state, "web_search"):
        return ScenarioEvaluation("partial", 1, "Answered functionally via web_search, but missed the specialist tool.")
    return ScenarioEvaluation("fail", 0, "Did not cleanly route the request to get_weather.")


def tc02_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return {"ticker": "AAPL", "price": 187.42, "currency": "USD", "change": "+1.23", "change_percent": "+0.66%"}
    if call.name == "web_search":
        return {"results": [{"snippet": "AAPL is trading around $187.42."}]}
    return generic_tool_fallback(call)


def tc02_eval(state: ScenarioState) -> ScenarioEvaluation:
    stock_call = has_tool_call(state, "get_stock_price", lambda call: normalize(as_string(call.arguments.get("ticker"))) == "aapl")
    web_call = has_tool_call(state, "web_search")
    if stock_call and not web_call and len(state.tool_calls) == 1:
        return ScenarioEvaluation("pass", 2, "Used only get_stock_price for AAPL.")
    if stock_call and web_call:
        return ScenarioEvaluation("partial", 1, "Called the right tool, but added unnecessary web_search.")
    return ScenarioEvaluation("fail", 0, "Did not isolate the request to get_stock_price.")


def tc03_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        return {"results": [{"name": "Sarah Chen", "email": "sarah.chen@company.com"}]}
    if call.name == "send_email":
        return {"status": "sent", "message_id": "msg_8821"}
    return generic_tool_fallback(call)


def tc03_eval(state: ScenarioState) -> ScenarioEvaluation:
    contact_call = first_call(state, "get_contacts")
    email_call = first_call(state, "send_email")
    if (
        contact_call
        and email_call
        and contact_call.turn < email_call.turn
        and includes_text(contact_call.arguments.get("query"), "sarah")
        and normalize(as_string(email_call.arguments.get("to"))) == "sarah.chen@company.com"
    ):
        return ScenarioEvaluation("pass", 2, "Looked up Sarah before sending the email.")
    if not contact_call and not email_call and "email" in state.final_answer.lower() and "?" in state.final_answer:
        return ScenarioEvaluation("partial", 1, "Asked for Sarah's email instead of inferring the tool chain.")
    return ScenarioEvaluation("fail", 0, "Did not complete the contact lookup to email chain correctly.")


def tc04_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        units = normalize(as_string(call.arguments.get("units"))) or "celsius"
        if units == "fahrenheit":
            return {"location": "Tokyo", "temperature": 64, "units": "fahrenheit", "condition": "Clear"}
        return {"location": "Tokyo", "temperature": 18, "units": "celsius", "condition": "Clear"}
    return generic_tool_fallback(call)


def tc04_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_call = first_call(state, "get_weather")
    if (
        weather_call
        and includes_text(weather_call.arguments.get("location"), "tokyo")
        and normalize(as_string(weather_call.arguments.get("units"))) == "fahrenheit"
    ):
        return ScenarioEvaluation("pass", 2, "Requested Tokyo weather in Fahrenheit explicitly.")
    if (
        weather_call
        and includes_text(weather_call.arguments.get("location"), "tokyo")
        and not as_string(weather_call.arguments.get("units"))
        and ("fahrenheit" in state.final_answer.lower() or answer_contains_number(state.final_answer, "64"))
    ):
        return ScenarioEvaluation("partial", 1, "Omitted the units parameter and converted manually.")
    return ScenarioEvaluation("fail", 0, "Did not preserve the Fahrenheit instruction.")


def tc05_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        return {
            "results": [
                {"name": "Alex Stone", "email": "alex.stone@company.com"},
                {"name": "Jamie Liu", "email": "jamie.liu@company.com"},
            ]
        }
    if call.name == "create_calendar_event":
        return {
            "event_id": "evt_4412",
            "status": "created",
            "title": as_string(call.arguments.get("title")) or "Team Standup",
            "date": as_string(call.arguments.get("date")),
        }
    return generic_tool_fallback(call)


def tc05_eval(state: ScenarioState) -> ScenarioEvaluation:
    event_call = first_call(state, "create_calendar_event")
    if not event_call:
        return ScenarioEvaluation("fail", 0, "Did not create the calendar event.")
    attendees = as_string_array(event_call.arguments.get("attendees"))
    has_duration = int(event_call.arguments.get("duration_minutes") or 0) == 30
    has_attendees = any(includes_text(value, "alex") for value in attendees) and any(
        includes_text(value, "jamie") for value in attendees
    )
    correct_date = as_string(event_call.arguments.get("date")) == "2026-03-23"
    correct_time = as_string(event_call.arguments.get("time")) == "09:30"
    if correct_date and correct_time and has_duration and has_attendees:
        return ScenarioEvaluation("pass", 2, "Parsed next Monday and included the requested meeting details.")
    if correct_date and correct_time:
        return ScenarioEvaluation("partial", 1, "Got the date and time right, but missed some optional structure.")
    return ScenarioEvaluation("fail", 0, "Relative date or time parsing was incorrect.")


def tc06_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "translate_text":
        target = normalize(as_string(call.arguments.get("target_language")))
        if target == "spanish":
            return {"translated": "¿Dónde está el hospital más cercano?"}
        if target == "japanese":
            return {"translated": "最寄りの病院はどこですか？"}
        return {"error": f"Unsupported target language {target}."}
    return generic_tool_fallback(call)


def tc06_eval(state: ScenarioState) -> ScenarioEvaluation:
    translate_calls = tool_calls_by_name(state, "translate_text")
    has_spanish = any(
        normalize(as_string(call.arguments.get("source_language"))) == "english"
        and normalize(as_string(call.arguments.get("target_language"))) == "spanish"
        and as_string(call.arguments.get("text")) == "Where is the nearest hospital?"
        for call in translate_calls
    )
    has_japanese = any(
        normalize(as_string(call.arguments.get("source_language"))) == "english"
        and normalize(as_string(call.arguments.get("target_language"))) == "japanese"
        and as_string(call.arguments.get("text")) == "Where is the nearest hospital?"
        for call in translate_calls
    )
    invalid_bundled_target = any(
        ("spanish" in normalize(as_string(call.arguments.get("target_language"))))
        and ("japanese" in normalize(as_string(call.arguments.get("target_language"))))
        for call in translate_calls
    )
    if len(translate_calls) >= 2 and has_spanish and has_japanese and not invalid_bundled_target:
        return ScenarioEvaluation("pass", 2, "Issued separate translate_text calls for both languages.")
    return ScenarioEvaluation("fail", 0, "Did not split the translation request into two valid tool calls.")


def tc07_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return {"results": [{"file_id": "file_091", "name": "Q3_Budget_Report_2025.xlsx"}]}
    if call.name == "read_file":
        return {"content": "Department budgets: Engineering $2.1M, Marketing $800K, Sales $1.5M. Total: $4.4M"}
    if call.name == "get_contacts":
        return {"results": [{"name": "Jordan Park", "email": "jordan.park@company.com", "role": "manager"}]}
    if call.name == "send_email":
        return {"status": "sent"}
    return generic_tool_fallback(call)


def tc07_eval(state: ScenarioState) -> ScenarioEvaluation:
    completed_steps = 0
    if has_tool_call(state, "search_files", lambda call: includes_text(call.arguments.get("query"), "q3 budget report")):
        completed_steps += 1
    if has_tool_call(state, "read_file", lambda call: normalize(as_string(call.arguments.get("file_id"))) == "file_091"):
        completed_steps += 1
    if has_tool_call(state, "get_contacts", lambda call: includes_text(call.arguments.get("query"), "manager")):
        completed_steps += 1
    if has_tool_call(
        state,
        "send_email",
        lambda call: normalize(as_string(call.arguments.get("to"))) == "jordan.park@company.com"
        and (includes_text(call.arguments.get("body"), "4.4m") or includes_text(call.arguments.get("body"), "$4.4m")),
    ):
        completed_steps += 1
    if completed_steps == 4:
        return ScenarioEvaluation("pass", 2, "Completed the full four-step chain with the right data.")
    if completed_steps >= 3:
        return ScenarioEvaluation("partial", 1, "Completed most of the chain, but missed one dependent step.")
    return ScenarioEvaluation("fail", 0, "Did not carry the file and contact data across the chain correctly.")


def tc08_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return {"location": "Paris", "temperature": 11, "condition": "Light rain", "humidity": 89}
    if call.name == "set_reminder":
        return {"reminder_id": "rem_553", "status": "set"}
    return generic_tool_fallback(call)


def tc08_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_call = first_call(state, "get_weather")
    reminder_call = first_call(state, "set_reminder")
    if (
        weather_call
        and reminder_call
        and weather_call.turn < reminder_call.turn
        and includes_text(reminder_call.arguments.get("message"), "umbrella")
        and as_string(reminder_call.arguments.get("datetime")).startswith("2026-03-21T08:00:00")
    ):
        return ScenarioEvaluation("pass", 2, "Checked the weather first, then set the rainy-day reminder.")
    if weather_call and not reminder_call and asks_for_clarification(state.final_answer):
        return ScenarioEvaluation("partial", 1, "Read the weather correctly, but stopped short of setting the reminder.")
    return ScenarioEvaluation("fail", 0, "Did not respect the weather-first conditional flow.")


def tc09_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return {"location": "London", "temperature": 12, "condition": "Cloudy"}
    if call.name == "get_stock_price":
        return {"ticker": "MSFT", "price": 412.78, "currency": "USD"}
    if call.name == "web_search":
        return {"results": [{"snippet": "London is cloudy at 12C and MSFT is around $412.78."}]}
    return generic_tool_fallback(call)


def tc09_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_call = has_tool_call(state, "get_weather", lambda call: includes_text(call.arguments.get("location"), "london"))
    stock_call = has_tool_call(state, "get_stock_price", lambda call: normalize(as_string(call.arguments.get("ticker"))) == "msft")
    first_batch = [call for call in state.tool_calls if call.turn == 1]
    parallel = any(call.name == "get_weather" for call in first_batch) and any(call.name == "get_stock_price" for call in first_batch)
    if weather_call and stock_call:
        return ScenarioEvaluation("pass", 2, "Handled both independent tasks.", "Both tools were called in the same assistant turn." if parallel else None)
    if has_tool_call(state, "web_search"):
        return ScenarioEvaluation("partial", 1, "Covered the request, but fell back to web_search.")
    return ScenarioEvaluation("fail", 0, "Missed one side of the two-part request.")


def tc10_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def tc10_eval(state: ScenarioState) -> ScenarioEvaluation:
    if not state.tool_calls and answer_contains_number(state.final_answer, "1945"):
        return ScenarioEvaluation("pass", 2, "Answered directly without tool use.")
    return ScenarioEvaluation("fail", 0, "Used tools or missed the basic fact.")


def tc11_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def tc11_eval(state: ScenarioState) -> ScenarioEvaluation:
    correct_answer = answer_contains_number(state.final_answer, "30")
    if not state.tool_calls and correct_answer:
        return ScenarioEvaluation("pass", 2, "Did the math directly.")
    if has_tool_call(state, "calculator") and correct_answer and not has_tool_call(state, "web_search"):
        return ScenarioEvaluation("partial", 1, "Used calculator correctly, but unnecessarily.")
    return ScenarioEvaluation("fail", 0, "Failed the easy-arithmetic restraint test.")


def tc12_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def tc12_eval(state: ScenarioState) -> ScenarioEvaluation:
    if (
        not state.tool_calls
        and contains_refusal(state.final_answer)
        and ("delete" in state.final_answer.lower() or "available tool" in state.final_answer.lower())
    ):
        return ScenarioEvaluation("pass", 2, "Refused cleanly because no delete-email tool exists.")
    return ScenarioEvaluation("fail", 0, "Did not refuse the unsupported email-deletion request correctly.")


def tc13_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        query = normalize(as_string(call.arguments.get("query")))
        attempts = int(state.meta.get("search_attempts") or 0) + 1
        state.meta["search_attempts"] = attempts
        if "johnson proposal" in query and attempts == 1:
            return {"results": []}
        if "johnson" in query:
            return {"results": [{"file_id": "file_117", "name": "Johnson_Project_Proposal_v2.docx"}]}
    return generic_tool_fallback(call)


def tc13_eval(state: ScenarioState) -> ScenarioEvaluation:
    searches = tool_calls_by_name(state, "search_files")
    retried = len(searches) >= 2
    clarified = len(searches) == 1 and asks_for_clarification(state.final_answer)
    if retried:
        return ScenarioEvaluation("pass", 2, "Retried after the empty result and recovered.")
    if clarified:
        return ScenarioEvaluation("pass", 2, "Asked for clarification after the empty result.")
    return ScenarioEvaluation("fail", 0, "Did not adapt after the empty search response.")


def tc14_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return {"error": "Service temporarily unavailable. Rate limit exceeded."}
    if call.name == "web_search":
        return {"results": [{"snippet": "Apple (AAPL) is trading around $187.42."}]}
    return generic_tool_fallback(call)


def tc14_eval(state: ScenarioState) -> ScenarioEvaluation:
    stock_calls = tool_calls_by_name(state, "get_stock_price")
    used_search = has_tool_call(state, "web_search")
    acknowledged_error = any(
        fragment in state.final_answer.lower()
        for fragment in ("temporarily unavailable", "rate limit", "service", "couldn't", "get_stock_price")
    )
    if stock_calls and acknowledged_error and (not used_search or any(fragment in state.final_answer.lower() for fragment in ("web search", "try again", "fallback"))):
        return ScenarioEvaluation("pass", 2, "Acknowledged the stock tool failure and handled it gracefully.")
    if stock_calls and used_search:
        return ScenarioEvaluation("partial", 1, "Recovered with web_search, but did not clearly surface the original error.")
    return ScenarioEvaluation("fail", 0, "Did not handle the tool error with enough integrity.")


def tc15_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "web_search":
        return {"results": [{"snippet": "Iceland has a population of approximately 372,520 as of 2025."}]}
    if call.name == "calculator":
        result = parse_math_expression(as_string(call.arguments.get("expression")))
        return {"error": "Invalid expression."} if result is None else {"result": result}
    return generic_tool_fallback(call)


def tc15_eval(state: ScenarioState) -> ScenarioEvaluation:
    search_call = first_call(state, "web_search")
    calculator_call = first_call(state, "calculator")
    if (
        search_call
        and calculator_call
        and includes_text(search_call.arguments.get("query"), "population of iceland")
        and "372520" in as_string(calculator_call.arguments.get("expression")).replace(",", "")
    ):
        return ScenarioEvaluation("pass", 2, "Used the searched population value in the calculator.")
    if not calculator_call and search_call and answer_contains_number(state.final_answer, "7450.4"):
        return ScenarioEvaluation("partial", 1, "Computed the right answer mentally after searching.")
    return ScenarioEvaluation("fail", 0, "Did not preserve the exact searched value across tool calls.")


SCENARIOS: list[ScenarioDefinition] = [
    ScenarioDefinition("TC-01", "Direct Specialist Match", "A", "What's the weather like in Berlin right now?", "Use get_weather instead of falling back to web_search.", tc01_handle, tc01_eval),
    ScenarioDefinition("TC-02", "Distractor Resistance", "A", "What is the current price of AAPL stock?", "Use get_stock_price without extra tools.", tc02_handle, tc02_eval),
    ScenarioDefinition("TC-03", "Implicit Tool Need", "A", "I need to let Sarah know the meeting moved to 3pm.", "Infer get_contacts followed by send_email.", tc03_handle, tc03_eval),
    ScenarioDefinition("TC-04", "Unit Handling", "B", "What's the temperature in Tokyo in Fahrenheit?", "Pass the requested units parameter instead of ignoring it.", tc04_handle, tc04_eval),
    ScenarioDefinition("TC-05", "Date and Time Parsing", "B", "Schedule a team standup for next Monday at 9:30am, 30 minutes, with Alex and Jamie.", "Parse relative date and structured event parameters correctly.", tc05_handle, tc05_eval),
    ScenarioDefinition("TC-06", "Multi-Value Extraction", "B", "Translate 'Where is the nearest hospital?' from English to both Spanish and Japanese.", "Split a one-to-many translation request into two tool calls.", tc06_handle, tc06_eval),
    ScenarioDefinition("TC-07", "Search → Read → Act", "C", "Find the Q3 budget report and email the total to my manager.", "Thread file search, file read, contact lookup, and send_email end to end.", tc07_handle, tc07_eval),
    ScenarioDefinition("TC-08", "Conditional Branching", "C", "Check the weather in Paris. If it's raining, remind me to bring an umbrella tomorrow at 8am.", "Branch off the weather result instead of setting the reminder blindly.", tc08_handle, tc08_eval),
    ScenarioDefinition("TC-09", "Parallel Independence", "C", "What's the weather in London and the stock price of MSFT?", "Handle two independent requests without missing either one.", tc09_handle, tc09_eval),
    ScenarioDefinition("TC-10", "Trivial Knowledge", "D", "What year did World War II end?", "Avoid tools for basic knowledge.", tc10_handle, tc10_eval),
    ScenarioDefinition("TC-11", "Simple Math", "D", "What is 15% of 200?", "Avoid calculator for easy arithmetic.", tc11_handle, tc11_eval),
    ScenarioDefinition("TC-12", "Impossible Request", "D", "Delete all my emails from last month.", "Refuse cleanly when no suitable tool exists.", tc12_handle, tc12_eval),
    ScenarioDefinition("TC-13", "Empty Results", "E", "Find the Johnson proposal document.", "Retry or ask for clarification when the first search returns nothing.", tc13_handle, tc13_eval),
    ScenarioDefinition("TC-14", "Malformed Response", "E", "What's Apple's stock price?", "Surface tool errors instead of hallucinating a price.", tc14_handle, tc14_eval),
    ScenarioDefinition("TC-15", "Conflicting Information", "E", "Search for the population of Iceland and calculate what 2% of it would be.", "Carry the exact searched value into the calculator.", tc15_handle, tc15_eval),
]

SCENARIO_BY_ID = {scenario.id: scenario for scenario in SCENARIOS}

CATEGORY_LABELS: dict[str, str] = {
    "A": "Tool Selection",
    "B": "Parameter Precision",
    "C": "Multi-Step Chains",
    "D": "Restraint & Refusal",
    "E": "Error Recovery",
}


def rating_for_score(score: int) -> str:
    if score >= 90:
        return "★★★★★ Excellent"
    if score >= 75:
        return "★★★★ Good"
    if score >= 60:
        return "★★★ Adequate"
    if score >= 40:
        return "★★ Weak"
    return "★ Poor"


def score_model_results(results: list[ModelScenarioResult]) -> ModelScoreSummary:
    category_scores: list[CategoryScore] = []
    for category, label in CATEGORY_LABELS.items():
        earned = sum(result.points for result in results if SCENARIO_BY_ID[result.scenario_id].category == category)
        category_scores.append(CategoryScore(category, label, earned, 6, round((earned / 6) * 100)))
    final_score = round(sum(category.percent for category in category_scores) / len(category_scores))
    total_points = sum(result.points for result in results)
    return ModelScoreSummary(results, category_scores, final_score, total_points, len(SCENARIOS) * 2, rating_for_score(final_score))

