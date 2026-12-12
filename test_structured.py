import json
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel, Field

client = OpenAI(base_url="http://127.0.0.1:9090/v1", api_key="local")


class TriageAction(BaseModel):
    step: int = Field(description="Execution order starting at 1")
    check_name: str = Field(max_length=80)
    target_subsystem: Literal["database", "network", "application", "infrastructure"]
    is_automated: bool


class IncidentTriageReport(BaseModel):
    incident_id: str
    severity: Literal["P1", "P2", "P3", "P4"]
    probable_root_cause: str = Field(max_length=200)
    confidence_score: int = Field(ge=1, le=100)
    recommended_actions: list[TriageAction] = Field(max_length=4)


sample_alert = """
Alert: Apache Fineract repayment API latency jumped from 120ms to 4,800ms at 14:05 IST.
PostgreSQL connection pool is at 98/100 active connections with lock waits on m_loan_repayment_schedule.
A batch standing-instruction job started at 14:00 IST.
"""

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are a Principal SRE triage engine. Respond strictly in JSON matching "
                "these fields: incident_id, severity (P1-P4), probable_root_cause, "
                "confidence_score (1-100), and recommended_actions (list of objects with "
                "step, check_name, target_subsystem [database|network|application|infrastructure], is_automated)."
            ),
        },
        {
            "role": "user",
            "content": f"Triage this incident (INC-2026-884):\n{sample_alert}",
        },
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "incident_triage_report",
            "strict": True,
            "schema": IncidentTriageReport.model_json_schema(),
        },
    },
    max_tokens=600,
)

raw_json = resp.choices[0].message.content
report = IncidentTriageReport.model_validate_json(raw_json)

print("=== VALIDATED PYDANTIC OBJECT ===")
print(json.dumps(report.model_dump(), indent=2))
