import json
from pathlib import Path

from evals.agent_client import invoke_agent
from evals.evaluators import (
    evaluate_correctness,
    evaluate_latency,
    evaluate_tool_usage
)
from evals.config import MIN_PASS_RATE


DATASET_PATH = Path(__file__).parent / "dataset.json"


def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty")

    return dataset

def warm_up_agent():

    print("\nWarming up StateInfoAgent...")

    result = invoke_agent(
        "What is the state abbreviation of Illinois?"
    )

    print(
        f"Warm-up completed in "
        f"{result['latency_seconds']:.2f}s"
    )

def run_evaluations():

    warm_up_agent()
    
    dataset = load_dataset()

    total_tests = len(dataset)

    correctness_passed = 0
    latency_passed = 0
    tool_usage_passed = 0
    successful_requests = 0

    total_latency = 0.0

    print("\nSTATEINFO AGENT EVALUATION")
    print("=" * 60)

    for test_case in dataset:

        print(f"\nTest Case: {test_case['id']}")
        print(f"Question: {test_case['question']}")

        try:

            result = invoke_agent(test_case["question"])

            correctness = evaluate_correctness(
                result["response"],
                test_case["expected_keywords"]
            )

            latency = evaluate_latency(
                result["latency_seconds"]
            )

            tool_usage = evaluate_tool_usage(
                result["tools_used"],
                test_case.get("tool_required", False),
                test_case.get("expected_tools")
            )

            successful_requests += 1
            total_latency += result["latency_seconds"]

            if correctness["passed"]:
                correctness_passed += 1

            if latency["passed"]:
                latency_passed += 1

            if tool_usage["passed"]:
                tool_usage_passed += 1

            print(f"Expected: {test_case['expected_answer']}")
            print(f"Actual: {result['response']}")
            print(f"Tools: {tool_usage['tools_used']}")
            print(f"Tool calls: {tool_usage['tool_calls']}")
            print(f"Correctness score: {correctness['score']}")
            print(f"Latency: {latency['latency_seconds']}s")

            print(
                "Correctness: "
                + ("PASS" if correctness["passed"] else "FAIL")
            )

            print(
                "Latency: "
                + ("PASS" if latency["passed"] else "FAIL")
            )

            print(
                "Tool usage: "
                + ("PASS" if tool_usage["passed"] else "FAIL")
            )

        except Exception as ex:

            print(f"ERROR: {ex}")

        print("-" * 60)

    pass_rate = correctness_passed / total_tests

    average_latency = (
        total_latency / successful_requests
        if successful_requests
        else 0.0
    )

    evaluation_passed = (
        pass_rate >= MIN_PASS_RATE
        and successful_requests == total_tests
        and latency_passed == total_tests
        and tool_usage_passed == total_tests
    )

    print("\nEVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total tests: {total_tests}")
    print(f"Successful requests: {successful_requests}")
    print(f"Failed requests: {total_tests - successful_requests}")
    print(f"Correctness passed: {correctness_passed}")
    print(f"Correctness failed: {total_tests - correctness_passed}")
    print(f"Correctness pass rate: {pass_rate:.2%}")
    print(f"Latency passed: {latency_passed}/{total_tests}")
    print(f"Tool usage passed: {tool_usage_passed}/{total_tests}")

    if successful_requests:
        print(f"Average latency: {average_latency:.2f}s")
    else:
        print("Average latency: N/A")

    print(f"Required pass rate: {MIN_PASS_RATE:.2%}")

    print(
        "FINAL RESULT: "
        + ("PASS" if evaluation_passed else "FAIL")
    )

    return evaluation_passed


if __name__ == "__main__":

    passed = run_evaluations()

    raise SystemExit(0 if passed else 1)