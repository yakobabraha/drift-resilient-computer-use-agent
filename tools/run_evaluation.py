"""Reproduce the controlled invoice evaluation from one audited entry point.

The launcher is deliberately dry-run by default. API-backed systems require
both ``--execute`` and ``--allow-api`` so a full matrix cannot consume credits
accidentally.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "evaluation" / "reproduction"
ALL_CONDITIONS = (
    "stable",
    "relocation",
    "style",
    "relocation_style",
    "popup",
    "delete",
)
API_SYSTEMS = {"hybrid", "vla"}


@dataclass(frozen=True)
class RunSpec:
    identifier: str
    system: str
    condition: str
    seed: int
    runner: str
    arguments: tuple[str, ...]
    output: str
    api_backed: bool

    def command(self, python: str) -> list[str]:
        return [python, self.runner, *self.arguments, "--output", self.output]


def _condition_arguments(condition: str, *, first_perturbed: int) -> list[str]:
    drift = {
        "stable": "none",
        "relocation": "relocation",
        "style": "style",
        "relocation_style": "relocation,style",
        "popup": "none",
        "delete": "none",
    }[condition]
    return [
        "--drift", drift,
        "--intensity", "1",
        "--drift-start-invoice", str(first_perturbed),
        "--popup-invoice", str(first_perturbed if condition == "popup" else 0),
        "--delete-invoice", str(first_perturbed if condition == "delete" else 0),
    ]


def build_plan(
    output_root: Path,
    systems: set[str],
    conditions: set[str],
    *,
    model: str,
    reasoning_effort: str,
    image_detail: str,
    threshold: float,
    headed: bool,
) -> list[RunSpec]:
    """Build the frozen thesis matrix without executing it."""
    output_root = output_root.resolve()
    headless = [] if headed else ["--headless"]
    specs: list[RunSpec] = []

    if "rpa" in systems:
        for condition in ALL_CONDITIONS:
            if condition not in conditions:
                continue
            for seed in range(101, 121):
                output = output_root / "rpa" / f"{condition}_seed{seed}.json"
                args = [
                    "--input", "demos/safety_two_episode_invoices.csv",
                    *_condition_arguments(condition, first_perturbed=2),
                    "--seed", str(seed),
                    *headless,
                ]
                specs.append(RunSpec(
                    f"rpa/{condition}/seed-{seed}", "rpa", condition, seed,
                    "demos/run_rpa_invoice_baseline.py", tuple(args), str(output), False,
                ))

    if "hybrid" in systems:
        for condition in ALL_CONDITIONS:
            if condition not in conditions:
                continue
            for seed in range(201, 206):
                output = output_root / "hybrid" / f"{condition}_seed{seed}.json"
                args = [
                    "--input", "demos/safety_two_episode_invoices.csv",
                    *_condition_arguments(condition, first_perturbed=2),
                    "--seed", str(seed),
                    "--threshold", str(threshold),
                    "--model", model,
                    "--reasoning-effort", reasoning_effort,
                    "--image-detail", image_detail,
                    *headless,
                ]
                specs.append(RunSpec(
                    f"hybrid/{condition}/seed-{seed}", "hybrid", condition, seed,
                    "demos/run_batch_invoices.py", tuple(args), str(output), True,
                ))

    if "vla" in systems:
        vla_conditions = {"stable", "relocation_style", "popup", "delete"}
        for condition in ALL_CONDITIONS:
            if condition not in conditions or condition not in vla_conditions:
                continue
            for seed in range(201, 204):
                output = output_root / "vla" / f"{condition}_seed{seed}.json"
                args = [
                    "--input", "demos/evaluation_single_invoice.csv",
                    *_condition_arguments(condition, first_perturbed=1),
                    "--seed", str(seed),
                    "--max-steps", "12",
                    "--model", model,
                    "--reasoning-effort", reasoning_effort,
                    "--image-detail", image_detail,
                    *headless,
                ]
                specs.append(RunSpec(
                    f"vla/{condition}/seed-{seed}", "vla", condition, seed,
                    "demos/run_vla_invoice_baseline.py", tuple(args), str(output), True,
                ))

    if "batch" in systems:
        batch_args = [
            "--input", "demos/evaluation_batch_20.csv",
            "--drift", "relocation,style",
            "--intensity", "1",
            "--drift-start-invoice", "11",
            "--popup-invoice", "0",
            "--delete-invoice", "0",
            "--seed", "301",
            *headless,
        ]
        rpa_output = output_root / "rpa_batch20_seed301.json"
        specs.append(RunSpec(
            "batch/rpa/seed-301", "rpa", "batch20", 301,
            "demos/run_rpa_invoice_baseline.py", tuple(batch_args),
            str(rpa_output), False,
        ))
        hybrid_output = output_root / "hybrid_batch20_seed301.json"
        hybrid_args = [
            *batch_args,
            "--threshold", str(threshold),
            "--model", model,
            "--reasoning-effort", reasoning_effort,
            "--image-detail", image_detail,
        ]
        specs.append(RunSpec(
            "batch/hybrid/seed-301", "hybrid", "batch20", 301,
            "demos/run_batch_invoices.py", tuple(hybrid_args),
            str(hybrid_output), True,
        ))

    return specs


def _parse_set(raw: str, allowed: Iterable[str], label: str) -> set[str]:
    allowed_set = set(allowed)
    values = {item.strip() for item in raw.split(",") if item.strip()}
    if "all" in values:
        return allowed_set
    unknown = values - allowed_set
    if not values or unknown:
        raise ValueError(f"Invalid {label}: {', '.join(sorted(unknown or values))}")
    return values


def _display(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def _git_metadata() -> dict[str, object]:
    def capture(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False,
        )
        return completed.stdout.strip()

    return {
        "commit": capture("rev-parse", "HEAD") or None,
        "dirty": bool(capture("status", "--porcelain")),
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Reproduce the frozen invoice evaluation matrix (dry-run by default)."
    )
    result.add_argument(
        "--systems", default="all",
        help="Comma-separated rpa,hybrid,vla,batch, or all (default: all).",
    )
    result.add_argument(
        "--conditions", default="all",
        help="Comma-separated drift conditions or all (batch is controlled separately).",
    )
    result.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--model", default="gpt-5.6")
    result.add_argument(
        "--reasoning-effort", choices=("minimal", "low", "medium", "high"),
        default="low",
    )
    result.add_argument("--image-detail", choices=("low", "high", "auto"), default="high")
    result.add_argument("--threshold", type=float, default=0.90)
    result.add_argument("--headed", action="store_true", help="Show the browser windows.")
    result.add_argument("--execute", action="store_true", help="Execute instead of printing.")
    result.add_argument(
        "--allow-api", action="store_true",
        help="Explicitly permit API-backed hybrid/VLA runs and their cost.",
    )
    result.add_argument(
        "--overwrite", action="store_true", help="Replace existing raw result files."
    )
    result.add_argument("--fail-fast", action="store_true")
    result.add_argument(
        "--analyze", action="store_true",
        help="Run analyze_final_evaluation.py after the selected runs.",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        systems = _parse_set(args.systems, ("rpa", "hybrid", "vla", "batch"), "systems")
        conditions = _parse_set(args.conditions, ALL_CONDITIONS, "conditions")
    except ValueError as error:
        parser().error(str(error))
    if not 0.0 <= args.threshold <= 1.0:
        parser().error("--threshold must be between 0 and 1")

    plan = build_plan(
        args.output_root, systems, conditions,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        image_detail=args.image_detail,
        threshold=args.threshold,
        headed=args.headed,
    )
    python = sys.executable
    api_runs = sum(spec.api_backed for spec in plan)
    if args.execute and api_runs and not args.allow_api:
        parser().error("selected runs use the API; add --allow-api to authorize them")
    print(f"Runs: {len(plan)} ({api_runs} API-backed)")
    print(f"Output root: {args.output_root.resolve()}")
    for index, spec in enumerate(plan, 1):
        print(f"{index:03d}. {spec.identifier}: {_display(spec.command(python))}")

    if not args.execute:
        print("Dry run only. Add --execute; API systems also require --allow-api.")
        return 0
    started = datetime.now(timezone.utc).isoformat()
    manifest_path = args.output_root.resolve() / "run_manifest.json"
    manifest: dict[str, object] = {
        "schema_version": 1,
        "started_at": started,
        "finished_at": None,
        "python": sys.version,
        "executable": python,
        "repository": _git_metadata(),
        "configuration": {
            "systems": sorted(systems),
            "conditions": sorted(conditions),
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "image_detail": args.image_detail,
            "threshold": args.threshold,
            "headed": args.headed,
        },
        "runs": [],
    }
    _write_manifest(manifest_path, manifest)
    failures = 0
    outcomes: list[dict[str, object]] = []
    for index, spec in enumerate(plan, 1):
        destination = Path(spec.output)
        if destination.exists() and not args.overwrite:
            outcome = {**asdict(spec), "status": "skipped-existing", "returncode": None}
            outcomes.append(outcome)
            manifest["runs"] = outcomes
            _write_manifest(manifest_path, manifest)
            print(f"[{index}/{len(plan)}] skip existing: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        command = spec.command(python)
        print(f"[{index}/{len(plan)}] running {spec.identifier}", flush=True)
        before = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT, check=False)
        duration = time.perf_counter() - before
        status = "completed" if completed.returncode == 0 else "failed"
        outcome = {
            **asdict(spec),
            "status": status,
            "returncode": completed.returncode,
            "launcher_duration_seconds": duration,
        }
        outcomes.append(outcome)
        manifest["runs"] = outcomes
        _write_manifest(manifest_path, manifest)
        if completed.returncode:
            failures += 1
            if args.fail_fast:
                break

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["failures"] = failures
    _write_manifest(manifest_path, manifest)

    if args.analyze and failures == 0:
        analysis = subprocess.run(
            [
                python,
                "tools/analyze_final_evaluation.py",
                "--results-dir", str(args.output_root.resolve()),
                "--output-dir", str(args.output_root.resolve()),
            ],
            cwd=ROOT,
            check=False,
        )
        failures += int(analysis.returncode != 0)
    print(f"Manifest: {manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
