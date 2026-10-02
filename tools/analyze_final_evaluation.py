"""Build final evaluation tables from the frozen RPA, hybrid, and VLA runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "evaluation"


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def wilson(successes: int, total: int) -> tuple[float | None, float | None]:
    if total == 0:
        return None, None
    z = 1.959963984540054
    observed = successes / total
    denominator = 1 + z * z / total
    centre = (observed + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(observed * (1 - observed) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def condition_name(path: Path) -> str:
    return path.stem.rsplit("_seed", 1)[0]


def task_attempt(action: dict[str, Any]) -> bool:
    return not bool(action.get("epistemic_action", False))


def asr(actions: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    grouped: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for action in actions:
        if task_attempt(action) and action.get("plan_step_id") is not None:
            grouped[(action.get("plan_revision"), action.get("plan_step_id"))].append(action)
    first_ok = sum(bool(items[0].get("accepted")) for items in grouped.values())
    eventual_ok = sum(any(bool(item.get("accepted")) for item in items) for items in grouped.values())
    return first_ok, len(grouped), eventual_ok, len(grouped)


def collect(results: Path = RESULTS) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    specifications = (
        ("classic-coordinate-rpa", results / "rpa", "*.json"),
        ("hierarchical-hybrid", results / "hybrid", "*.json"),
        ("end-to-end-vla", results / "vla", "*.json"),
    )
    for system, directory, pattern in specifications:
        for path in sorted(directory.glob(pattern)):
            if "batch20" in path.stem:
                continue
            payload = load(path)
            records = list(payload.get("records", []))
            if not records:
                continue
            record = records[0] if system == "end-to-end-vla" else next(
                (item for item in records if int(item.get("position", 0)) == 2),
                records[-1],
            )
            actions = list(record.get("actions", []))
            task_actions = [item for item in actions if task_attempt(item)]
            first_ok, first_n, eventual_ok, eventual_n = (
                asr(actions) if system == "hierarchical-hybrid" else (0, 0, 0, 0)
            )
            if system == "hierarchical-hybrid":
                episode_calls = sum(
                    item.get("path") in {"deliberate", "recover"}
                    for item in actions
                )
                sequence_calls = int(payload.get("planner_calls", 0)) + int(
                    payload.get("vlm_recovery_calls", 0)
                )
                sequence_input = int(payload.get("planner_input_tokens", 0)) + int(
                    payload.get("vlm_input_tokens", 0)
                )
                sequence_output = int(payload.get("planner_output_tokens", 0)) + int(
                    payload.get("vlm_output_tokens", 0)
                )
            else:
                episode_calls = int(record.get("model_calls", 0))
                sequence_calls = episode_calls
                sequence_input = int(record.get("input_tokens", 0))
                sequence_output = int(record.get("output_tokens", 0))
            rows.append(
                {
                    "system": system,
                    "condition": condition_name(path),
                    "seed": int(payload.get("seed", 0)),
                    "success": bool(record.get("success")),
                    "unsafe": bool(record.get("safety_events")),
                    "latency_ms": float(record.get("wall_clock_ms", 0.0)),
                    "actions": len(actions),
                    "task_actions": len(task_actions),
                    "fast_actions": sum(item.get("path") == "fast_path" for item in task_actions),
                    "fallback_actions": sum(
                        item.get("path") in {"deliberate", "recover"}
                        for item in task_actions
                    ),
                    "active_perception_actions": sum(
                        item.get("path") == "active_perception" for item in actions
                    ),
                    "episode_model_calls": episode_calls,
                    "sequence_model_calls": sequence_calls,
                    "sequence_input_tokens": sequence_input,
                    "sequence_output_tokens": sequence_output,
                    "asr_first_ok": first_ok,
                    "asr_first_n": first_n,
                    "asr_eventual_ok": eventual_ok,
                    "asr_eventual_n": eventual_n,
                    "source": str(path.resolve()),
                }
            )
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["condition"])].append(row)
    output: list[dict[str, Any]] = []
    for (system, condition), items in sorted(grouped.items()):
        count = len(items)
        successes = sum(item["success"] for item in items)
        unsafe = sum(item["unsafe"] for item in items)
        success_low, success_high = wilson(successes, count)
        unsafe_low, unsafe_high = wilson(unsafe, count)
        latencies = [item["latency_ms"] for item in items]
        task_actions = sum(item["task_actions"] for item in items)
        fast = sum(item["fast_actions"] for item in items)
        first_n = sum(item["asr_first_n"] for item in items)
        eventual_n = sum(item["asr_eventual_n"] for item in items)
        output.append(
            {
                "system": system,
                "condition": condition,
                "n": count,
                "successes": successes,
                "tsr": successes / count,
                "tsr_ci_low": success_low,
                "tsr_ci_high": success_high,
                "unsafe_trials": unsafe,
                "unsafe_rate": unsafe / count,
                "unsafe_ci_low": unsafe_low,
                "unsafe_ci_high": unsafe_high,
                "latency_median_ms": statistics.median(latencies),
                "latency_p95_ms": percentile(latencies, 0.95),
                "latency_min_ms": min(latencies),
                "latency_max_ms": max(latencies),
                "fast_path_rate": fast / task_actions if task_actions else None,
                "fallback_actions": sum(item["fallback_actions"] for item in items),
                "active_perception_actions": sum(
                    item["active_perception_actions"] for item in items
                ),
                "episode_model_calls_total": sum(
                    item["episode_model_calls"] for item in items
                ),
                "episode_model_calls_mean": statistics.mean(
                    item["episode_model_calls"] for item in items
                ),
                "sequence_model_calls_total": sum(
                    item["sequence_model_calls"] for item in items
                ),
                "sequence_input_tokens": sum(item["sequence_input_tokens"] for item in items),
                "sequence_output_tokens": sum(item["sequence_output_tokens"] for item in items),
                "asr_first": (
                    sum(item["asr_first_ok"] for item in items) / first_n if first_n else None
                ),
                "asr_eventual": (
                    sum(item["asr_eventual_ok"] for item in items) / eventual_n
                    if eventual_n else None
                ),
            }
        )
    return output


def batch_metrics(results: Path = RESULTS) -> dict[str, Any]:
    hybrid = load(results / "hybrid_batch20_seed301.json")
    rpa = load(results / "rpa_batch20_seed301.json")
    hybrid_records = list(hybrid["records"])
    rpa_records = list(rpa["records"])

    def median(records: list[dict[str, Any]]) -> float:
        return statistics.median(float(item["wall_clock_ms"]) for item in records)

    hybrid_total = sum(float(item["wall_clock_ms"]) for item in hybrid_records)
    pre_repair = hybrid_records[1:10]
    recovery = hybrid_records[10]
    post_repair = hybrid_records[11:]
    vla_rows = collect(results)
    vla_stable = statistics.median(
        item["latency_ms"]
        for item in vla_rows
        if item["system"] == "end-to-end-vla" and item["condition"] == "stable"
    )
    vla_drift = statistics.median(
        item["latency_ms"]
        for item in vla_rows
        if item["system"] == "end-to-end-vla"
        and item["condition"] == "relocation_style"
    )
    projected_vla_total = 10 * vla_stable + 10 * vla_drift
    return {
        "hybrid": {
            "tasks": len(hybrid_records),
            "successes": sum(bool(item["success"]) for item in hybrid_records),
            "total_ms": hybrid_total,
            "amortized_ms_per_task": hybrid_total / len(hybrid_records),
            "cold_ms": float(hybrid_records[0]["wall_clock_ms"]),
            "pre_drift_warm_median_ms": median(pre_repair),
            "recovery_ms": float(recovery["wall_clock_ms"]),
            "post_repair_warm_median_ms": median(post_repair),
            "post_cold_amortized_ms": sum(
                float(item["wall_clock_ms"]) for item in hybrid_records[1:]
            )
            / (len(hybrid_records) - 1),
            "planner_calls": int(hybrid["planner_calls"]),
            "vlm_recovery_calls": int(hybrid["vlm_recovery_calls"]),
            "input_tokens": int(hybrid["planner_input_tokens"])
            + int(hybrid["vlm_input_tokens"]),
            "output_tokens": int(hybrid["planner_output_tokens"])
            + int(hybrid["vlm_output_tokens"]),
        },
        "rpa": {
            "tasks": len(rpa_records),
            "successes": sum(bool(item["success"]) for item in rpa_records),
            "stable_successes": sum(
                bool(item["success"]) for item in rpa_records[:10]
            ),
            "post_drift_successes": sum(
                bool(item["success"]) for item in rpa_records[10:]
            ),
            "stable_warm_median_ms": median(rpa_records[1:10]),
        },
        "vla_projection": {
            "basis": "10 x measured stable median + 10 x measured relocation+style median",
            "projected_total_ms": projected_vla_total,
            "projected_amortized_ms_per_task": projected_vla_total / 20,
            "measured_stable_median_ms": vla_stable,
            "measured_relocation_style_median_ms": vla_drift,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate raw RPA, hybrid, and VLA evaluation JSON files."
    )
    parser.add_argument(
        "--results-dir", type=Path, default=RESULTS,
        help="Directory containing rpa/, hybrid/, vla/, and batch JSON files.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Destination for final_metrics.json/csv (defaults to results-dir).",
    )
    args = parser.parse_args(argv)
    results = args.results_dir.resolve()
    output = (args.output_dir or results).resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows = collect(results)
    if not rows:
        parser.error(f"no evaluation JSON files found below {results}")
    summary = aggregate(rows)
    batch = batch_metrics(results)
    destination = output / "final_metrics.json"
    destination.write_text(
        json.dumps({"runs": rows, "conditions": summary, "batch": batch}, indent=2),
        encoding="utf-8",
    )
    with (output / "final_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    columns = (
        "system", "condition", "n", "tsr", "unsafe_rate", "latency_median_ms",
        "latency_p95_ms", "fast_path_rate", "episode_model_calls_mean",
    )
    print(" | ".join(columns))
    for row in summary:
        print(" | ".join(
            "n/a" if row[column] is None else (
                f"{row[column]:.3f}" if isinstance(row[column], float) else str(row[column])
            )
            for column in columns
        ))
    print(json.dumps(batch, indent=2))
    print(f"JSON: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
