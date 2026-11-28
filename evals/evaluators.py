import re

from evals.config import MAX_LATENCY_SECONDS


def evaluate_correctness(
    actual_answer: str,
    expected_keywords: list[str]
) -> bool:

    if not actual_answer or not expected_keywords:
        return False

    return all(
        re.search(
            rf"\b{re.escape(keyword)}\b",
            actual_answer,
            re.IGNORECASE
        ) is not None
        for keyword in expected_keywords
    )

def evaluate_correctness(
    actual_answer: str,
    expected_keywords: list[str]
) -> dict:

    if not expected_keywords:
        raise ValueError("Expected keywords cannot be empty")

    matched_keywords = []
    missing_keywords = []

    for keyword in expected_keywords:

        pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"

        if re.search(
            pattern,
            actual_answer,
            flags=re.IGNORECASE
        ):
            matched_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)

    score = (
        len(matched_keywords)
        / len(expected_keywords)
    )

    return {
        "score": score,
        "passed": score == 1.0,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords
    }


def evaluate_latency(latency_seconds: float) -> dict:

    passed = latency_seconds <= MAX_LATENCY_SECONDS

    return {
        "latency_seconds": round(latency_seconds, 2),
        "threshold_seconds": MAX_LATENCY_SECONDS,
        "passed": passed
    }


def evaluate_tool_usage(
    tools_used: list[str],
    required: bool,
    expected_tools: list[str] | None = None
) -> dict:

    tool_names = sorted(set(tools_used))
    expected_tool_names = sorted(set(expected_tools or []))
    missing_tools = sorted(set(expected_tool_names) - set(tool_names))
    passed = (
        (bool(tool_names) if required else not tool_names)
        and not missing_tools
    )

    return {
        "tool_calls": len(tools_used),
        "tools_used": tool_names,
        "required": required,
        "expected_tools": expected_tool_names,
        "missing_tools": missing_tools,
        "passed": passed
    }