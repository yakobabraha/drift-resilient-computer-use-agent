"""Legacy synthetic-simulator comparison command."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .agent import HierarchicalHybridAgent, PureVLMPolicy
from .config import AgentConfig
from .evaluation import evaluate
from .models import ActionType, Task, TaskStep
from .simulator import DriftSchedule, EnterpriseUISimulator


def invoice_task() -> Task:
    return Task(
        "batch-invoice-entry",
        (
            TaskStep("vendor", ActionType.TYPE, "ACME GmbH"),
            TaskStep("invoice number", ActionType.TYPE, "INV-2026-0042"),
            TaskStep("amount", ActionType.TYPE, "1499.00"),
            TaskStep("submit", ActionType.CLICK),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate resilient CUA policies under UI drift.")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--drift-probability", type=float, default=0.45)
    parser.add_argument("--threshold", type=float, default=0.72)
    args = parser.parse_args()
    config = AgentConfig(
        confidence_threshold=args.threshold,
        require_visual_anchor_for_fast_path=True,
    )
    drift = DriftSchedule(probability=args.drift_probability)
    environment = lambda: EnterpriseUISimulator(drift)
    task = invoice_task()
    hybrid, _ = evaluate(lambda: HierarchicalHybridAgent(config), environment, task, args.episodes)
    pure_vlm, _ = evaluate(lambda: PureVLMPolicy(config), environment, task, args.episodes)
    print(json.dumps({"hybrid": asdict(hybrid), "pure_vlm": asdict(pure_vlm)}, indent=2))


if __name__ == "__main__":
    main()
