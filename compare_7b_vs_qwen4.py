import json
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
    red_herring_alert: str = Field(max_length=160)
    reasoning_summary: str = Field(max_length=400)
    first_remediation_command: str = Field(max_length=160)


HARD_TRIAGE_PROMPT = """
Incident INC-2026-912 — Correlate these 4 signals and identify the TRUE root cause vs. the red herring:

1. [13:40 IST] Redis cache hit ratio dropped from 99% to 94% after a routine TTL cleanup. P99 API latency remained normal at 115ms.
2. [14:00 IST] Scheduled Standing-Instruction Batch Job (batch-si-runner) started executing unindexed bulk UPDATE queries on `m_loan_repayment_schedule`.
3. [14:02 IST] PostgreSQL row-level lock waits spiked to 42 concurrent sessions on `m_loan_repayment_schedule`; HikariCP pool hit 100/100 active connections.
4. [14:03 IST] API Gateway started logging HTTP 504 Upstream Timeout errors on `/v1/loans/repayments` (P99 jumped to 5,200ms).

Return JSON matching: incident_id, true_root_cause_component, red_herring_alert, reasoning_summary, first_remediation_command.
"""


def run_benchmark(label: str, base_url: str, model_name: str):
    client = OpenAI(base_url=base_url, api_key="local")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a Principal SRE triage engine. Output valid JSON only."},
            {"role": "user", "content": HARD_TRIAGE_PROMPT},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "triage_verdict",
                "strict": True,
                "schema": TriageVerdict.model_json_schema(),
            },
        },
        temperature=0.2,
        max_tokens=500,
    )
    elapsed = time.perf_counter() - t0
    verdict = TriageVerdict.model_validate_json(resp.choices[0].message.content)
    print(f"\n=== {label} ({elapsed:.2f}s) ===")
    print(json.dumps(verdict.model_dump(), indent=2))


if __name__ == "__main__":
    # 1. Local 7B dense model via Ollama (ensure Qwen4 uses ~6.5GB VRAM, 7B uses ~4.7GB; run sequentially if VRAM is tight)
    run_benchmark("Qwen2.5-7B (Ollama Dense 7B)", "http://127.0.0.1:11434/v1", "qwen2.5:7b")

    # 2. Local Qwen4-35B-A3B via llama-server (port 9090)
    run_benchmark("Qwen4-35B-A3B (llama.cpp MoE)", "http://127.0.0.1:9090/v1", "qwen4-35b-a3b")