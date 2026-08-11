"""Run the existing hierarchical hybrid agent on the real invoice browser."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.evaluation import aggregate
from resilient_cua.invoice_workflow import (
    INVOICE_TASK,
    make_invoice_environment,
    unsupported_bootstrap_drifts,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Connect HierarchicalHybridAgent to the controlled Playwright invoice app."
    )
    parser.add_argument("--drift", default="none")
    parser.add_argument("--intensity", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help=(
            "Temporary structural-bootstrap threshold. The thesis default 0.72 "
            "requires the real VLM fallback implemented in the next milestone."
        ),
    )
    parser.add_argument("--headed", action="store_true")
    parser.add_argument(
        "--fixed-seed",
        action="store_true",
        help="Reuse the same layout every episode (useful for checking the learned anchor path).",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    unsupported = unsupported_bootstrap_drifts(args.drift)
    if unsupported:
        parser.error(
            "These drift modes require the next recovery/VLM milestone: "
            + ", ".join(sorted(unsupported))
        )

    page = Path(__file__).resolve().parent / "invoice_app.html"
    environment = make_invoice_environment(
        page,
        drift=args.drift,
        intensity=args.intensity,
        headless=not args.headed,
    )
    agent = HierarchicalHybridAgent(
        AgentConfig(confidence_threshold=args.threshold)
    )

    results = []
    wall_clock_ms = []
    try:
        for episode in range(args.episodes):
            episode_seed = args.seed if args.fixed_seed else args.seed + episode
            started = time.perf_counter()
            result = agent.run(environment, INVOICE_TASK, seed=episode_seed)
            wall_clock_ms.append((time.perf_counter() - started) * 1000.0)
            results.append(result)
    finally:
        environment.close()

    metrics = aggregate(results)
    output = {
        "configuration": {
            "drift": args.drift,
            "intensity": args.intensity,
            "threshold": args.threshold,
            "seed": args.seed,
            "fixed_seed": args.fixed_seed,
        },
        "metrics": asdict(metrics),
        "wall_clock_ms": wall_clock_ms,
        "episodes": [asdict(result) for result in results],
    }
    print(json.dumps(output, indent=2))
    return 0 if all(result.success for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
