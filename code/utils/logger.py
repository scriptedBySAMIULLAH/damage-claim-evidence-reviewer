from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path.home() / "hackerrank_orchestrate" / "log.txt"


def log_claim(user_id: str, case_id: str, claim_status: str, token_usage: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    key_label = f"key_{token_usage.get('key_index', 0)}"
    entry = (
        f"\n## [{ts}] Claim: {user_id} / {case_id}\n"
        f"claim_status: {claim_status}\n"
        f"api_key_used: {key_label}\n"
        f"prompt_tokens: {token_usage.get('prompt_tokens')}\n"
        f"output_tokens: {token_usage.get('output_tokens')}\n"
        f"total_tokens: {token_usage.get('total_tokens')}\n"
        f"retry_count: {token_usage.get('retry_count', 0)}\n"
    )
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(entry)


def log_error(user_id: str, case_id: str, exc: Exception) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = (
        f"\n## [{ts}] ROW ERROR: {user_id} / {case_id}\n"
        f"exception_type: {type(exc).__name__}\n"
        f"exception_message: {exc}\n"
    )
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(entry)
