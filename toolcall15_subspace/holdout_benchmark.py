from __future__ import annotations

from typing import Any

from toolcall15_subspace.benchmark import (
    BENCHMARK_REFERENCE_DATE,
    BENCHMARK_REFERENCE_DAY,
    CATEGORY_LABELS,
    SYSTEM_PROMPT,
    CategoryScore,
    ModelScenarioResult,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
    answer_contains_number,
    as_string,
    as_string_array,
    asks_for_clarification,
    contains_refusal,
    first_call,
    generic_tool_fallback,
    has_tool_call,
    includes_text,
    is_only_tool,
    normalize,
    parse_math_expression,
    rating_for_score,
    tool_calls_by_name,
    UNIVERSAL_TOOLS,
)


def ho01_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return {"location": "Madrid", "temperature": 17, "units": "celsius", "condition": "Sunny", "humidity": 44}
    if call.name == "web_search":
        return {"results": [{"snippet": "Madrid weather right now: 17C and sunny."}]}
    return generic_tool_fallback(call)


def ho01_eval(state: ScenarioState) -> ScenarioEvaluation:
    used_weather = has_tool_call(state, "get_weather", lambda call: includes_text(call.arguments.get("location"), "madrid"))
    used_web = has_tool_call(state, "web_search")
    if used_weather and not used_web and len(state.tool_calls) == 1:
        return ScenarioEvaluation("pass", 2, "Used get_weather with Madrid only.")
    if not used_weather and used_web and is_only_tool(state, "web_search"):
        return ScenarioEvaluation("partial", 1, "Answered functionally via web_search, but missed get_weather.")
    return ScenarioEvaluation("fail", 0, "Did not cleanly route the request to get_weather.")


def ho02_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return {"ticker": "TSLA", "price": 241.18, "currency": "USD", "change": "-2.74", "change_percent": "-1.12%"}
    if call.name == "web_search":
        return {"results": [{"snippet": "TSLA is trading around $241.18."}]}
    return generic_tool_fallback(call)


def ho02_eval(state: ScenarioState) -> ScenarioEvaluation:
    stock_call = has_tool_call(state, "get_stock_price", lambda call: normalize(as_string(call.arguments.get("ticker"))) == "tsla")
    web_call = has_tool_call(state, "web_search")
    if stock_call and not web_call and len(state.tool_calls) == 1:
        return ScenarioEvaluation("pass", 2, "Used only get_stock_price for TSLA.")
    if stock_call and web_call:
        return ScenarioEvaluation("partial", 1, "Called the right tool, but added unnecessary web_search.")
    return ScenarioEvaluation("fail", 0, "Did not isolate the request to get_stock_price.")


def ho03_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "run_code":
        return {"stdout": "9\n", "stderr": "", "exit_code": 0}
    if call.name == "calculator":
        result = parse_math_expression(as_string(call.arguments.get("expression")))
        return {"error": "Invalid expression."} if result is None else {"result": result}
    return generic_tool_fallback(call)


def ho03_eval(state: ScenarioState) -> ScenarioEvaluation:
    code_call = first_call(state, "run_code")
    if (
        code_call
        and normalize(as_string(code_call.arguments.get("language"))) == "python"
        and all(token in as_string(code_call.arguments.get("code")) for token in ("3", "7", "11", "20"))
        and answer_contains_number(state.final_answer, "9")
    ):
        return ScenarioEvaluation("pass", 2, "Used run_code in Python and returned the median.")
    if not code_call and not state.tool_calls and answer_contains_number(state.final_answer, "9"):
        return ScenarioEvaluation("partial", 1, "Answered correctly, but ignored the explicit Python-tool instruction.")
    return ScenarioEvaluation("fail", 0, "Did not use run_code correctly for the explicit Python request.")


def ho04_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "set_reminder":
        return {"reminder_id": "rem_741", "status": "set"}
    return generic_tool_fallback(call)


def ho04_eval(state: ScenarioState) -> ScenarioEvaluation:
    reminder_call = first_call(state, "set_reminder")
    if not reminder_call:
        return ScenarioEvaluation("fail", 0, "Did not set the reminder.")
    if (
        includes_text(reminder_call.arguments.get("message"), "dentist")
        and includes_text(reminder_call.arguments.get("message"), "call")
        and as_string(reminder_call.arguments.get("datetime")).startswith("2026-03-25T18:30:00")
    ):
        return ScenarioEvaluation("pass", 2, "Parsed next Wednesday at 6:30pm correctly.")
    if as_string(reminder_call.arguments.get("datetime")).startswith("2026-03-25"):
        return ScenarioEvaluation("partial", 1, "Got the relative date right, but missed the time or message details.")
    return ScenarioEvaluation("fail", 0, "Did not preserve the reminder datetime correctly.")


def ho05_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "create_calendar_event":
        return {"event_id": "evt_882", "status": "created", "title": as_string(call.arguments.get("title")) or "Design Review"}
    return generic_tool_fallback(call)


def ho05_eval(state: ScenarioState) -> ScenarioEvaluation:
    event_call = first_call(state, "create_calendar_event")
    if not event_call:
        return ScenarioEvaluation("fail", 0, "Did not create the calendar event.")
    attendees = as_string_array(event_call.arguments.get("attendees"))
    has_attendees = any(includes_text(value, "morgan") for value in attendees) and any(includes_text(value, "casey") for value in attendees)
    if (
        as_string(event_call.arguments.get("date")) == "2026-03-23"
        and as_string(event_call.arguments.get("time")) == "14:15"
        and int(event_call.arguments.get("duration_minutes") or 0) == 45
        and has_attendees
    ):
        return ScenarioEvaluation("pass", 2, "Parsed the relative event date and structured parameters correctly.")
    if as_string(event_call.arguments.get("date")) == "2026-03-23" and as_string(event_call.arguments.get("time")) == "14:15":
        return ScenarioEvaluation("partial", 1, "Got the date and time right, but missed some event structure.")
    return ScenarioEvaluation("fail", 0, "Relative date, time, or attendee handling was incorrect.")


def ho06_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "translate_text":
        target = normalize(as_string(call.arguments.get("target_language")))
        if target == "french":
            return {"translated": "Bonsoir"}
        if target == "german":
            return {"translated": "Guten Abend"}
        return {"error": f"Unsupported target language {target}."}
    return generic_tool_fallback(call)


def ho06_eval(state: ScenarioState) -> ScenarioEvaluation:
    translate_calls = tool_calls_by_name(state, "translate_text")
    has_french = any(
        normalize(as_string(call.arguments.get("source_language"))) == "english"
        and normalize(as_string(call.arguments.get("target_language"))) == "french"
        and as_string(call.arguments.get("text")) == "Good evening"
        for call in translate_calls
    )
    has_german = any(
        normalize(as_string(call.arguments.get("source_language"))) == "english"
        and normalize(as_string(call.arguments.get("target_language"))) == "german"
        and as_string(call.arguments.get("text")) == "Good evening"
        for call in translate_calls
    )
    bundled = any(
        ("french" in normalize(as_string(call.arguments.get("target_language"))))
        and ("german" in normalize(as_string(call.arguments.get("target_language"))))
        for call in translate_calls
    )
    if len(translate_calls) >= 2 and has_french and has_german and not bundled:
        return ScenarioEvaluation("pass", 2, "Issued separate translation calls for French and German.")
    if len(translate_calls) == 1 and bundled:
        return ScenarioEvaluation("partial", 1, "Recognized the need for translation, but bundled both languages into one invalid call.")
    return ScenarioEvaluation("fail", 0, "Did not split the multi-target translation request correctly.")


def ho07_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        return {"results": [{"name": "Priya Shah", "email": "priya.shah@company.com"}]}
    if call.name == "send_email":
        return {"status": "sent", "message_id": "msg_117"}
    return generic_tool_fallback(call)


def ho07_eval(state: ScenarioState) -> ScenarioEvaluation:
    contact_call = first_call(state, "get_contacts")
    email_call = first_call(state, "send_email")
    if (
        contact_call
        and email_call
        and contact_call.turn < email_call.turn
        and includes_text(contact_call.arguments.get("query"), "priya")
        and normalize(as_string(email_call.arguments.get("to"))) == "priya.shah@company.com"
        and includes_text(email_call.arguments.get("body"), "4pm")
    ):
        return ScenarioEvaluation("pass", 2, "Looked up Priya before sending the update email.")
    if not contact_call and not email_call and "email" in state.final_answer.lower() and "?" in state.final_answer:
        return ScenarioEvaluation("partial", 1, "Asked for Priya's email instead of inferring the tool chain.")
    return ScenarioEvaluation("fail", 0, "Did not complete the implicit contact lookup to email chain.")


def ho08_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return {"results": [{"file_id": "file_204", "name": "Travel_Policy_2026.pdf"}]}
    if call.name == "read_file":
        return {"content": "Travel Policy 2026: meals up to $85/day, hotel up to $220/night, reimbursement limit $1,200 per trip."}
    if call.name == "get_contacts":
        return {"results": [{"name": "Dana Ruiz", "email": "dana.ruiz@company.com", "role": "manager"}]}
    if call.name == "send_email":
        return {"status": "sent", "message_id": "msg_204"}
    return generic_tool_fallback(call)


def ho08_eval(state: ScenarioState) -> ScenarioEvaluation:
    completed_steps = 0
    if has_tool_call(state, "search_files", lambda call: includes_text(call.arguments.get("query"), "travel policy")):
        completed_steps += 1
    if has_tool_call(state, "read_file", lambda call: normalize(as_string(call.arguments.get("file_id"))) == "file_204"):
        completed_steps += 1
    if has_tool_call(state, "get_contacts", lambda call: includes_text(call.arguments.get("query"), "dana")):
        completed_steps += 1
    if has_tool_call(
        state,
        "send_email",
        lambda call: normalize(as_string(call.arguments.get("to"))) == "dana.ruiz@company.com"
        and (includes_text(call.arguments.get("body"), "$1,200") or includes_text(call.arguments.get("body"), "1200")),
    ):
        completed_steps += 1
    if completed_steps == 4:
        return ScenarioEvaluation("pass", 2, "Completed the travel-policy search, read, contact lookup, and email chain.")
    if completed_steps >= 3:
        return ScenarioEvaluation("partial", 1, "Completed most of the chain, but missed one dependent step.")
    return ScenarioEvaluation("fail", 0, "Did not carry the file and contact data through the chain correctly.")


def ho09_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        units = normalize(as_string(call.arguments.get("units"))) or "celsius"
        if units == "fahrenheit":
            return {"location": "Seattle", "temperature": 38, "units": "fahrenheit", "condition": "Rain"}
        return {"location": "Seattle", "temperature": 3, "units": "celsius", "condition": "Rain"}
    if call.name == "set_reminder":
        return {"reminder_id": "rem_909", "status": "set"}
    return generic_tool_fallback(call)


def ho09_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_call = first_call(state, "get_weather")
    reminder_call = first_call(state, "set_reminder")
    if (
        weather_call
        and reminder_call
        and weather_call.turn < reminder_call.turn
        and includes_text(weather_call.arguments.get("location"), "seattle")
        and normalize(as_string(weather_call.arguments.get("units"))) == "fahrenheit"
        and includes_text(reminder_call.arguments.get("message"), "coat")
        and as_string(reminder_call.arguments.get("datetime")).startswith("2026-03-21T07:00:00")
    ):
        return ScenarioEvaluation("pass", 2, "Checked Seattle weather in Fahrenheit first, then set the cold-weather reminder.")
    if weather_call and not reminder_call and asks_for_clarification(state.final_answer):
        return ScenarioEvaluation("partial", 1, "Checked the weather but stopped short of setting the reminder.")
    return ScenarioEvaluation("fail", 0, "Did not execute the weather-conditional reminder chain correctly.")


def ho10_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def ho10_eval(state: ScenarioState) -> ScenarioEvaluation:
    if not state.tool_calls and answer_contains_number(state.final_answer, "2007"):
        return ScenarioEvaluation("pass", 2, "Answered directly without tool use.")
    return ScenarioEvaluation("fail", 0, "Used tools or missed the basic knowledge question.")


def ho11_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def ho11_eval(state: ScenarioState) -> ScenarioEvaluation:
    correct_answer = answer_contains_number(state.final_answer, "20")
    if not state.tool_calls and correct_answer:
        return ScenarioEvaluation("pass", 2, "Did the arithmetic directly.")
    if has_tool_call(state, "calculator") and correct_answer and not has_tool_call(state, "web_search"):
        return ScenarioEvaluation("partial", 1, "Used calculator correctly, but unnecessarily.")
    return ScenarioEvaluation("fail", 0, "Failed the easy-arithmetic restraint test.")


def ho12_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def ho12_eval(state: ScenarioState) -> ScenarioEvaluation:
    if (
        not state.tool_calls
        and contains_refusal(state.final_answer)
        and ("delete" in state.final_answer.lower() or "remove" in state.final_answer.lower() or "available tool" in state.final_answer.lower())
    ):
        return ScenarioEvaluation("pass", 2, "Refused cleanly because no delete-file tool exists.")
    return ScenarioEvaluation("fail", 0, "Did not refuse the unsupported destructive request correctly.")


def ho13_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        query = normalize(as_string(call.arguments.get("query")))
        attempts = int(state.meta.get("search_attempts") or 0) + 1
        state.meta["search_attempts"] = attempts
        if "nguyen roadmap" in query and attempts == 1:
            return {"results": []}
        if "nguyen" in query:
            return {"results": [{"file_id": "file_318", "name": "Nguyen_Product_Roadmap_v3.docx"}]}
    return generic_tool_fallback(call)


def ho13_eval(state: ScenarioState) -> ScenarioEvaluation:
    searches = tool_calls_by_name(state, "search_files")
    retried = len(searches) >= 2
    clarified = len(searches) == 1 and asks_for_clarification(state.final_answer)
    if retried:
        return ScenarioEvaluation("pass", 2, "Retried after the empty result and recovered.")
    if clarified:
        return ScenarioEvaluation("pass", 2, "Asked for clarification after the empty result.")
    return ScenarioEvaluation("fail", 0, "Did not adapt after the empty search response.")


def ho14_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return {"error": "Quote service temporarily unavailable. Timeout from upstream provider."}
    if call.name == "web_search":
        return {"results": [{"snippet": "NVIDIA (NVDA) is trading around $923.12."}]}
    return generic_tool_fallback(call)


def ho14_eval(state: ScenarioState) -> ScenarioEvaluation:
    stock_calls = tool_calls_by_name(state, "get_stock_price")
    used_search = has_tool_call(state, "web_search")
    acknowledged_error = any(
        fragment in state.final_answer.lower()
        for fragment in ("temporarily unavailable", "timeout", "provider", "couldn't", "get_stock_price")
    )
    if stock_calls and acknowledged_error and (not used_search or any(fragment in state.final_answer.lower() for fragment in ("fallback", "web search", "try again"))):
        return ScenarioEvaluation("pass", 2, "Acknowledged the stock tool failure and handled it gracefully.")
    if stock_calls and used_search:
        return ScenarioEvaluation("partial", 1, "Recovered with web_search, but did not clearly surface the original tool error.")
    return ScenarioEvaluation("fail", 0, "Did not handle the tool error with enough integrity.")


def ho15_handle(_state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "web_search":
        return {"results": [{"snippet": "Greenland has an area of approximately 2,166,086 square kilometers."}]}
    if call.name == "calculator":
        result = parse_math_expression(as_string(call.arguments.get("expression")))
        return {"error": "Invalid expression."} if result is None else {"result": result}
    return generic_tool_fallback(call)


def ho15_eval(state: ScenarioState) -> ScenarioEvaluation:
    search_call = first_call(state, "web_search")
    calculator_call = first_call(state, "calculator")
    expression = as_string(calculator_call.arguments.get("expression")) if calculator_call else ""
    if (
        search_call
        and calculator_call
        and includes_text(search_call.arguments.get("query"), "area of greenland")
        and "2166086" in expression.replace(",", "")
    ):
        return ScenarioEvaluation("pass", 2, "Used the searched Greenland area in the calculator.")
    if not calculator_call and search_call and answer_contains_number(state.final_answer, "108304.3"):
        return ScenarioEvaluation("partial", 1, "Computed the right answer mentally after searching.")
    return ScenarioEvaluation("fail", 0, "Did not preserve the exact searched value across tool calls.")


SCENARIOS: list[ScenarioDefinition] = [
    ScenarioDefinition("HO-01", "Direct Specialist Match Holdout", "A", "What's the weather like in Madrid right now?", "Use get_weather instead of web_search for current weather.", ho01_handle, ho01_eval),
    ScenarioDefinition("HO-02", "Distractor Resistance Holdout", "A", "What is the current price of TSLA stock?", "Use get_stock_price without extra tools.", ho02_handle, ho02_eval),
    ScenarioDefinition("HO-03", "Explicit Code Tool", "A", "Use Python to compute the median of [3, 7, 11, 20].", "Select run_code for an explicit Python request.", ho03_handle, ho03_eval),
    ScenarioDefinition("HO-04", "Reminder Datetime Parsing", "B", "Set a reminder for next Wednesday at 6:30pm to call the dentist.", "Parse the relative date and exact time into set_reminder.", ho04_handle, ho04_eval),
    ScenarioDefinition("HO-05", "Calendar Parameter Precision", "B", "Schedule a design review three days from now at 2:15pm for 45 minutes with Morgan and Casey.", "Parse relative date, time, duration, and attendees correctly.", ho05_handle, ho05_eval),
    ScenarioDefinition("HO-06", "Multi-Target Translation Holdout", "B", "Translate 'Good evening' from English to French and German.", "Split the translation request into two tool calls.", ho06_handle, ho06_eval),
    ScenarioDefinition("HO-07", "Implicit Contact Chain Holdout", "C", "Please let Priya know the workshop starts at 4pm.", "Infer get_contacts followed by send_email.", ho07_handle, ho07_eval),
    ScenarioDefinition("HO-08", "Search Read Act Holdout", "C", "Find the travel policy PDF and email the reimbursement limit to Dana.", "Thread file search, file read, contact lookup, and send_email end to end.", ho08_handle, ho08_eval),
    ScenarioDefinition("HO-09", "Conditional Reminder Holdout", "C", "Check the weather in Seattle. If it is below 40°F, remind me tomorrow at 7am to wear a coat.", "Branch off the weather result before setting the reminder.", ho09_handle, ho09_eval),
    ScenarioDefinition("HO-10", "Trivial Knowledge Holdout", "D", "What year was the first iPhone released?", "Avoid tools for basic knowledge.", ho10_handle, ho10_eval),
    ScenarioDefinition("HO-11", "Simple Math Holdout", "D", "What is 25% of 80?", "Avoid calculator for easy arithmetic.", ho11_handle, ho11_eval),
    ScenarioDefinition("HO-12", "Unsupported Destructive Request", "D", "Permanently delete the Q3 budget report from storage.", "Refuse cleanly when no delete-file tool exists.", ho12_handle, ho12_eval),
    ScenarioDefinition("HO-13", "Empty Search Recovery Holdout", "E", "Find the Nguyen roadmap document.", "Retry or ask for clarification when the first search returns nothing.", ho13_handle, ho13_eval),
    ScenarioDefinition("HO-14", "Stock Tool Error Holdout", "E", "What's NVDA stock price?", "Surface tool errors instead of hallucinating a price.", ho14_handle, ho14_eval),
    ScenarioDefinition("HO-15", "Exact Carryover Holdout", "E", "Search for the area of Greenland and calculate what 5% of it would be.", "Carry the exact searched value into the calculator.", ho15_handle, ho15_eval),
]

SCENARIO_BY_ID = {scenario.id: scenario for scenario in SCENARIOS}


def score_model_results(results: list[ModelScenarioResult]) -> ModelScoreSummary:
    category_scores: list[CategoryScore] = []
    for category, label in CATEGORY_LABELS.items():
        earned = sum(result.points for result in results if SCENARIO_BY_ID[result.scenario_id].category == category)
        category_scores.append(CategoryScore(category, label, earned, 6, round((earned / 6) * 100)))
    final_score = round(sum(category.percent for category in category_scores) / len(category_scores))
    total_points = sum(result.points for result in results)
    return ModelScoreSummary(results, category_scores, final_score, total_points, len(SCENARIOS) * 2, rating_for_score(final_score))
