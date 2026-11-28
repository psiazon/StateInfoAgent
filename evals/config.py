import os

AGENT_BASE_URL = os.getenv(
    "EVAL_AGENT_BASE_URL",
    "http://127.0.0.1:8000"
)

CHAT_ENDPOINT = f"{AGENT_BASE_URL}/api/agent/chat"

REQUEST_TIMEOUT = 120

# Evaluation acceptance criteria
MIN_PASS_RATE = 0.90

MAX_LATENCY_SECONDS = 15.0