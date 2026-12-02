from __future__ import annotations

import json
from pathlib import Path

from agent_gateway.agent.evidence import generate_evidence


def test_evidence_json_has_documented_fields(tmp_path: Path):
    output = tmp_path / "evidence.json"

    evidence = generate_evidence("scripted", 1, output)

    assert json.loads(output.read_text(encoding="utf-8")) == evidence
    assert evidence["model"] == "scripted"
    assert evidence["runs_per_task"] == 1
    assert len(evidence["tasks"]) == 5
    for field in (
        "success_rate",
        "tokens",
        "cost_estimate",
        "governance_interventions",
        "human_approvals_required",
        "failures",
    ):
        assert field in evidence["overall"]
    for task in evidence["tasks"]:
        assert "median_time_seconds" in task
        assert "p90_time_seconds" in task
