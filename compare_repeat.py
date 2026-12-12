"""Repeat the 7B vs Qwen4-35B-A3B triage comparison and score every answer.

compare_7b_vs_qwen4.py runs each model once. One run is an anecdote, so this
script runs each model N times on two versions of the incident:

  original - the prompt from compare_7b_vs_qwen4.py
  neutral  - the same four signals with the hints removed ("unindexed",
             "routine", "remained normal"); the reader has to infer them
  shuffled - neutral, listed out of time order (cache signal last)

An answer is scored correct when it names standing_instruction_batch as the
root cause AND its red herring mentions the Redis / cache signal.
Raw answers go to compare_repeat_results.jsonl.

Usage: python compare_repeat.py [runs_per_case] [7b|qwen4]   (default 5, both)

The two models don't fit in 8 GB of VRAM together. Run one at a time so each
gets the GPU: llm-stop, run "7b"; unload it from Ollama, llm-qwen4, run "qwen4".
"""
import json
import sys
import time
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field


class TriageVerdict(BaseModel):
    incident_id: str
    true_root_cause_component: Literal[
        "standing_instruction_batch",
        "redis_cache_eviction",
        "api_gateway_timeout",
        "network_packet_loss",
    ]
    red_herring_alert: str = Field(max_length=300)
    reasoning_summary: str = Field(max_length=1200)
    first_remediation_command: str = Field(max_length=400)


ORIGINAL = """
Incident INC-2026-912 — Correlate these 4 signals and identify the TRUE root cause vs. the red herring:

1. [13:40 IST] Redis cache hit ratio dropped from 99% to 94% after a routine TTL cleanup. P99 API latency remained normal at 115ms.
2. [14:00 IST] Scheduled Standing-Instruction Batch Job (batch-si-runner) started executing unindexed bulk UPDATE queries on `m_loan_repayment_schedule`.
3. [14:02 IST] PostgreSQL row-level lock waits spiked to 42 concurrent sessions on `m_loan_repayment_schedule`; HikariCP pool hit 100/100 active connections.
4. [14:03 IST] API Gateway started logging HTTP 504 Upstream Timeout errors on `/v1/loans/repayments` (P99 jumped to 5,200ms).

Return JSON matching: incident_id, true_root_cause_component, red_herring_alert, reasoning_summary, first_remediation_command.
"""

NEUTRAL = """
Incident INC-2026-912 — Correlate these 4 signals and identify the TRUE root cause vs. the red herring:

1. [13:40 IST] Redis cache hit ratio dropped from 99% to 94% after a TTL cleanup. P99 API latency at 13:45 was 115ms (7-day baseline: 110ms).
2. [14:00 IST] Scheduled Standing-Instruction Batch Job (batch-si-runner) started; it issues bulk UPDATE queries on `m_loan_repayment_schedule`.
3. [14:02 IST] PostgreSQL row-level lock waits spiked to 42 concurrent sessions on `m_loan_repayment_schedule`; HikariCP pool hit 100/100 active connections.
4. [14:03 IST] API Gateway started logging HTTP 504 Upstream Timeout errors on `/v1/loans/repayments` (P99 jumped to 5,200ms).

Return JSON matching: incident_id, true_root_cause_component, red_herring_alert, reasoning_summary, first_remediation_command.
"""

# Same as NEUTRAL, listed out of time order, so the cache signal is no longer
# first. Controls for a model simply picking the first signal it reads.
SHUFFLED = """
Incident INC-2026-912 — Correlate these 4 signals and identify the TRUE root cause vs. the red herring:

1. [14:02 IST] PostgreSQL row-level lock waits spiked to 42 concurrent sessions on `m_loan_repayment_schedule`; HikariCP pool hit 100/100 active connections.
2. [14:03 IST] API Gateway started logging HTTP 504 Upstream Timeout errors on `/v1/loans/repayments` (P99 jumped to 5,200ms).
3. [14:00 IST] Scheduled Standing-Instruction Batch Job (batch-si-runner) started; it issues bulk UPDATE queries on `m_loan_repayment_schedule`.
4. [13:40 IST] Redis cache hit ratio dropped from 99% to 94% after a TTL cleanup. P99 API latency at 13:45 was 115ms (7-day baseline: 110ms).

Return JSON matching: incident_id, true_root_cause_component, red_herring_alert, reasoning_summary, first_remediation_command.
"""

MODELS = {
    "7b": ("Qwen2.5-7B (Ollama)", "http://127.0.0.1:11434/v1", "qwen2.5:7b"),
    "qwen4": ("Qwen4-35B-A3B (llama.cpp)", "http://127.0.0.1:9090/v1", "qwen4-35b-a3b"),
}


def ask(base_url: str, model: str, prompt: str) -> tuple[TriageVerdict | None, str, float]:
    client = OpenAI(base_url=base_url, api_key="local", timeout=300)
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a Principal SRE triage engine. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "triage_verdict", "strict": True,
                            "schema": TriageVerdict.model_json_schema()},
        },
        temperature=0.2,
        max_tokens=1200,
    )
    elapsed = time.perf_counter() - t0
    raw = resp.choices[0].message.content or ""
    try:
        return TriageVerdict.model_validate_json(raw), raw, elapsed
    except Exception:
        return None, raw, elapsed


def score(v: TriageVerdict | None) -> dict:
    if v is None:
        return {"valid": False, "cause_ok": False, "herring_ok": False}
    herring = v.red_herring_alert.lower()
    return {
        "valid": True,
        "cause_ok": v.true_root_cause_component == "standing_instruction_batch",
        "herring_ok": "redis" in herring or "cache" in herring,
    }


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    keys = [sys.argv[2]] if len(sys.argv) > 2 else list(MODELS)
    summary = {}
    for key in keys:
        label, url, model = MODELS[key]
        with open(f"compare_repeat_results_{key}.jsonl", "w") as out:
            for case, prompt in (("original", ORIGINAL), ("neutral", NEUTRAL), ("shuffled", SHUFFLED)):
                for i in range(1, runs + 1):
                    v, raw, secs = ask(url, model, prompt)
                    s = score(v)
                    row = {"model": label, "case": case, "run": i, "seconds": round(secs, 1),
                           **s, "answer": v.model_dump() if v else raw}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    cause = v.true_root_cause_component if v else "INVALID"
                    print(f"{label:28} {case:8} run {i}: {cause:28} "
                          f"herring_ok={s['herring_ok']!s:5} {secs:5.1f}s", flush=True)
                    tally = summary.setdefault((label, case), [0, 0])
                    tally[0] += s["cause_ok"] and s["herring_ok"]
                    tally[1] += 1

    print("\n=== Correct (root cause AND red herring) ===")
    for (label, case), (ok, n) in summary.items():
        print(f"{label:28} {case:8} {ok}/{n}")


if __name__ == "__main__":
    main()
