import os
from dotenv import load_dotenv

load_dotenv()


# Agent endpoint configuration
AGENT_BASE_URL = os.getenv(
    "EVAL_AGENT_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

CHAT_ENDPOINT = f"{AGENT_BASE_URL}/api/agent/chat"

REQUEST_TIMEOUT = 120


# Evaluation acceptance criteria
MIN_PASS_RATE = 0.90

MAX_LATENCY_SECONDS = 15.0


# LangSmith configuration
DATASET_NAME = os.getenv(
    "LANGSMITH_DATASET",
    "StateInfoAgent-Evaluation"
)

EXPERIMENT_PREFIX = os.getenv(
    "EVAL_EXPERIMENT_PREFIX",
    "StateInfoAgent-Evaluation"
)

MAX_CONCURRENCY = int(
    os.getenv("EVAL_MAX_CONCURRENCY", "1")
)