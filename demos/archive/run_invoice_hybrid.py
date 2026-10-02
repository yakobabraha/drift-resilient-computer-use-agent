"""Run the existing hierarchical hybrid agent on the real invoice browser."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.evaluation import aggregate
from resilient_cua.invoice_workflow import (
    INVOICE_TASK,
    make_invoice_environment,
    unsupported_bootstrap_drifts,
)
from resilient_cua.reasoning import OpenAIVisionReasoner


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
        default=None,
        help="Confidence threshold tau (default: 0.72, or 0.25 in offline bootstrap mode).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"),
        help="OpenAI vision model used on the deliberate/recovery path.",
    )
    parser.add_argument(
        "--image-detail", choices=("low", "high", "auto"), default="high"
    )
    parser.add_argument(
        "--offline-bootstrap",
        action="store_true",
        help="Do not call a VLM; only stable-semantic drift modes are available.",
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

    threshold = args.threshold
    if threshold is None:
        threshold = 0.25 if args.offline_bootstrap else 0.72

    unsupported = unsupported_bootstrap_drifts(args.drift)
    if args.offline_bootstrap and unsupported:
        parser.error(
            "These drift modes require the OpenAI VLM recovery path: "
            + ", ".join(sorted(unsupported))
        )

    reasoner = None
    if not args.offline_bootstrap:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        if not os.getenv("OPENAI_API_KEY"):
            parser.error(
                "OPENAI_API_KEY is missing. Add it to .env or use --offline-bootstrap."
            )
        reasoner = OpenAIVisionReasoner(
            model=args.model,
            image_detail=args.image_detail,
        )

    page = Path(__file__).resolve().parents[1] / "invoice_app.html"
    environment = make_invoice_environment(
        page,
        drift=args.drift,
        intensity=args.intensity,
        headless=not args.headed,
    )
    agent = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=threshold,
            require_visual_anchor_for_fast_path=not args.offline_bootstrap,
        ),
        reasoner=reasoner,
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
            "threshold": threshold,
            "require_visual_anchor_for_fast_path": not args.offline_bootstrap,
            "seed": args.seed,
            "fixed_seed": args.fixed_seed,
            "reasoner": "oracle-free structural bootstrap"
            if args.offline_bootstrap
            else "openai-vision",
            "model": None if args.offline_bootstrap else args.model,
            "image_detail": None if args.offline_bootstrap else args.image_detail,
        },
        "metrics": asdict(metrics),
        "wall_clock_ms": wall_clock_ms,
        "episodes": [asdict(result) for result in results],
    }
    if isinstance(reasoner, OpenAIVisionReasoner):
        output["vlm_usage"] = {
            "calls": reasoner.calls,
            "input_tokens": reasoner.input_tokens,
            "output_tokens": reasoner.output_tokens,
        }
    print(json.dumps(output, indent=2))
    return 0 if all(result.success for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
