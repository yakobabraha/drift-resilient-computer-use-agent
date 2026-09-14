from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.invoice_workflow import (
    INVOICE_TASK,
    make_invoice_environment,
    unsupported_bootstrap_drifts,
)


ROOT = Path(__file__).resolve().parents[1]
INVOICE_PAGE = ROOT / "demos" / "invoice_app.html"


def _run(drift: str, *, seed: int = 42):
    environment = make_invoice_environment(
        INVOICE_PAGE,
        drift=drift,
        intensity=2,
        headless=True,
    )
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        agent = HierarchicalHybridAgent(
            AgentConfig(
                confidence_threshold=0.25,
                require_visual_anchor_for_fast_path=False,
            )
        )
        return agent.run(environment, INVOICE_TASK, seed=seed)
    finally:
        environment.close()


@pytest.mark.parametrize(
    "drift",
    ["none", "relocation", "style", "dom-id", "distractor"],
)
def test_existing_hybrid_agent_completes_real_invoice(drift: str) -> None:
    result = _run(drift)
    assert result.success
    assert len(result.traces) == len(INVOICE_TASK.steps)
    assert all(trace.success for trace in result.traces)
    assert all(trace.path == "fast_path" for trace in result.traces)
    assert [trace.target for trace in result.traces] == [
        step.target for step in INVOICE_TASK.steps
    ]


def test_recovery_only_modes_are_not_misrepresented_as_supported() -> None:
    assert unsupported_bootstrap_drifts("popup,async,label") == {
        "popup",
        "async",
        "label",
    }


def test_second_identical_episode_uses_learned_visual_anchors() -> None:
    environment = make_invoice_environment(INVOICE_PAGE, headless=True)
    agent = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        )
    )
    try:
        try:
            environment._start()
        except Exception as exc:
            pytest.skip(f"Playwright browser is not installed or cannot launch: {exc}")
        first = agent.run(environment, INVOICE_TASK, seed=23)
        second = agent.run(environment, INVOICE_TASK, seed=23)
    finally:
        environment.close()

    assert first.success and second.success
    assert all(trace.action.rationale == "structural-only" for trace in first.traces)
    assert all(
        trace.action.rationale == "visual-structural-fusion"
        for trace in second.traces
    )
    assert all(trace.confidence > 0.95 for trace in second.traces)
