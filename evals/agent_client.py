import time
import uuid
import httpx

from evals.config import (
    CHAT_ENDPOINT,
    REQUEST_TIMEOUT
)

def invoke_agent(question: str) -> dict:

    payload = {
        "message": question,
        "thread_id": str(uuid.uuid4())
    }

    start_time = time.perf_counter()

    response = httpx.post(
        CHAT_ENDPOINT,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    elapsed_time = time.perf_counter() - start_time

    response.raise_for_status()

    result = response.json()

    return {
        "response": result["response"],
        "tools_used": result["tools_used"],
        "citations": result["citations"],
        "thread_id": result["thread_id"],
        "latency_seconds": elapsed_time,
        "status_code": response.status_code
    }