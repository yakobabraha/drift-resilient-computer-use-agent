"""Run an instruction-only general planner in the controlled Access fixture."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from resilient_cua.access_drift import AccessDriftConfig
from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.affordance_integration import (
    HybridAffordanceIntegrator,
    SensorUnavailable,
    build_hybrid_sensor_suite,
)
from resilient_cua.config import AgentConfig
from resilient_cua.execution import ExecutionCoordinator, PlanExecutionTrace
from resilient_cua.general_planner import (
    GeneralPlannerConfig,
    GeneralPlanningError,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
)
from resilient_cua.northwind_order import (
    NorthwindOrderEnvironment,
    NorthwindOrderEvaluator,
)
from resilient_cua.planning import Plan
from resilient_cua.reasoning import OpenAIVisionReasoner
from resilient_cua.scene_graph import SemanticSceneGraph
from resilient_cua.world_model import StructuralMediator


DEFAULT_EXPECTED = {
    "CustomerID": "ALFKI",
    "EmployeeID": "7",
    "ShipVia": "3",
    "ProductID": "42",
    "UnitPrice": "37",
    "Quantity": "27",
}


def _instruction_for(values: dict[str, str]) -> str:
    return (
        "Enter these infos into this Northwind order form for: "
        f"customer {values['CustomerID']}, handled by employee "
        f"{values['EmployeeID']}, shipped with shipper {values['ShipVia']}, "
        f"containing {values['Quantity']} units of product "
        f"{values['ProductID']} at {values['UnitPrice']} per unit."
    )


def _configure_console() -> None:
    """Keep diagnostic OCR text from crashing legacy Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "anchor"


def _print_scene_graph(graph: SemanticSceneGraph) -> None:
    print(
        f"Scene graph: {len(graph.entities)} entities, "
        f"{len(graph.relations)} relations, root={graph.root_id!r}"
    )
    print("  Entities:")
    for entity in sorted(
        graph.entities.values(),
        key=lambda item: (item.bounds.y, item.bounds.x, item.entity_id),
    ):
        bounds = entity.bounds
        evidence = {
            key: entity.properties[key]
            for key in (
                "value",
                "value-candidates",
                "active-perception-bounds",
                "recognition-modes",
            )
            if key in entity.properties
        }
        print(
            f"    {entity.entity_id}: kind={entity.kind.value}, role={entity.role!r}, "
            f"name={entity.name!r}, bounds=({bounds.x},{bounds.y},"
            f"{bounds.width},{bounds.height}), confidence={entity.confidence:.3f}, "
            f"sources={entity.properties.get('perception-sources', '')!r}, "
            f"evidence={evidence!r}"
        )
    print("  Relations:")
    for relation in sorted(
        graph.relations,
        key=lambda item: (item.source_id, item.relation.value, item.target_id),
    ):
        print(
            f"    {relation.source_id} -[{relation.relation.value} "
            f"{relation.confidence:.3f}]-> {relation.target_id} "
            f"({relation.evidence})"
        )


def _save_anchor_templates(controller: HierarchicalHybridAgent, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for anchor in controller.perception.anchors.entries():
        filename = f"{_safe_filename(anchor.semantic_id)}-v{anchor.version}.png"
        Image.fromarray(anchor.template.astype("uint8")).convert("RGB").save(
            directory / filename
        )
        bounds = anchor.last_bounds
        manifest.append(
            {
                "semantic_id": anchor.semantic_id,
                "file": filename,
                "version": anchor.version,
                "observations": anchor.observations,
                "confidence": anchor.confidence,
                "source": anchor.source,
                "field_bounds": [bounds.x, bounds.y, bounds.width, bounds.height],
                "template_shape": list(anchor.template.shape),
                "require_semantic_context": anchor.require_semantic_context,
            }
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Anchor templates: {len(manifest)} saved to {directory}")


class ConsoleObserver:
    def plan_created(self, revision: int, plan: Plan) -> None:
        print(f"Plan {revision} ({plan.planner_name}):", flush=True)
        for index, step in enumerate(plan.steps, start=1):
            contexts = " > ".join(
                context.display_name for context in step.target.contexts
            )
            location = f" within {contexts}" if contexts else ""
            print(
                f"  {index}. {step.action.value} {step.target.display_name!r}"
                f"{location} [anchor={step.target.anchor_key}]",
                flush=True,
            )

    def attempt_completed(self, trace: PlanExecutionTrace) -> None:
        repair = trace.action.grounding_repair
        repair_bounds = None if repair is None else repair.bounds
        failure_detail = (
            f", action={trace.action.kind.value}, point={trace.action.point}, "
            f"monitor-bounds={repair_bounds}, rationale={trace.action.rationale!r}"
            if not trace.accepted
            else ""
        )
        print(
            f"  {trace.plan_step_id}: grounding={trace.semantic_grounding_source} "
            f"evidence={trace.semantic_grounding_evidence!r}, "
            f"fused={trace.confidence:.3f}, "
            f"anchor-confidence={trace.visual_anchor_confidence:.3f}, "
            f"grounding-path={trace.grounding_reason}, "
            f"preconditions={trace.preconditions_satisfied}, path={trace.path}, "
            f"delivered={trace.command_delivered}, "
            f"visual={trace.visual_response_observed}, "
            f"semantic={trace.semantic_effect_observed}, "
            f"monitor={trace.monitor_latency_ms:.0f}ms/"
            f"{trace.monitor_observations}obs, "
            f"failure={trace.failure_category}, "
            f"accepted={trace.accepted}, anchor={trace.anchor_version}"
            f"{failure_detail}",
            flush=True,
        )


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Give a general planner only an instruction and an unknown Access UI."
        )
    )
    parser.add_argument(
        "--instruction",
        help=(
            "Override the generated natural-language instruction. Normally the "
            "order-value arguments below generate it and the private oracle."
        ),
    )
    parser.add_argument("--customer", default=DEFAULT_EXPECTED["CustomerID"])
    parser.add_argument("--employee", default=DEFAULT_EXPECTED["EmployeeID"])
    parser.add_argument("--shipper", default=DEFAULT_EXPECTED["ShipVia"])
    parser.add_argument("--product", default=DEFAULT_EXPECTED["ProductID"])
    parser.add_argument("--quantity", default=DEFAULT_EXPECTED["Quantity"])
    parser.add_argument("--unit-price", default=DEFAULT_EXPECTED["UnitPrice"])
    parser.add_argument("--database", type=Path, required=True, help="Path to your own compatible Northwind database")
    parser.add_argument("--working-copy", type=Path)
    parser.add_argument("--model", default=os.getenv("RESILIENT_CUA_VLM_MODEL", "gpt-5.6"))
    parser.add_argument("--planner-model", default=os.getenv("RESILIENT_CUA_PLANNER_MODEL"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="Minimum cached visual-anchor confidence required by the reflex path.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help=(
            "Repeated orders using one anchor cache (default: 3). Use 4 with "
            "--drift-from-episode 3 for cold, warm, repair, warm phases."
        ),
    )
    parser.add_argument(
        "--drift-from-episode",
        type=int,
        default=2,
        help="First one-based episode that receives --drift (default: 2).",
    )
    parser.add_argument("--settle-ms", type=int, default=100)
    parser.add_argument(
        "--drift",
        default="none",
        help=(
            "Comma-separated Access drift: relocation, label, column-reorder, "
            "extra-row, resize, or all."
        ),
    )
    parser.add_argument("--drift-seed", type=int, default=17)
    parser.add_argument("--drift-intensity", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--expected-order-json",
        help=(
            "Optional private-oracle override. By default the oracle is built "
            "from --customer/--employee/--shipper/--product/--quantity/"
            "--unit-price. It is never passed to the agent."
        ),
    )
    parser.add_argument(
        "--expose-control-identity",
        action="store_true",
        help="Ablation: reveal Access control names and automation IDs.",
    )
    perception_mode = parser.add_mutually_exclusive_group()
    perception_mode.add_argument(
        "--structural-only",
        action="store_true",
        help="Ablation: disable screenshot-based UI-object detection and OCR.",
    )
    perception_mode.add_argument(
        "--visual-only",
        action="store_true",
        help=(
            "Visual-perception experiment: expose only screenshot UI-object "
            "detections and OCR. UIA remains hidden from planning and grounding."
        ),
    )
    parser.add_argument(
        "--ui-detector",
        choices=("edge", "omniparser"),
        default=os.getenv("RESILIENT_CUA_UI_DETECTOR", "edge"),
        help=(
            "Independent screenshot UI-object detector. 'edge' is the local "
            "baseline; 'omniparser' uses a configured learned model service."
        ),
    )
    parser.add_argument(
        "--ocr-backend",
        choices=("rapidocr", "tesseract"),
        default=os.getenv("RESILIENT_CUA_OCR_BACKEND", "rapidocr"),
        help="Independent screenshot OCR stream (default: local neural RapidOCR).",
    )
    parser.add_argument(
        "--omniparser-endpoint",
        default=os.getenv("RESILIENT_CUA_OMNIPARSER_ENDPOINT", ""),
        help="Gradio endpoint used only with --ui-detector omniparser.",
    )
    parser.add_argument(
        "--print-scene-graph",
        action="store_true",
        help="Print the final entity/relation graph after each episode.",
    )
    parser.add_argument(
        "--anchor-debug-dir",
        type=Path,
        help="Save learned visual-anchor crops and a JSON manifest by episode.",
    )
    return parser


def _expected_order(payload: str) -> dict[str, str]:
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--expected-order-json is invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit("--expected-order-json must be a JSON object")
    return {str(key): str(value) for key, value in parsed.items()}


def _order_values(args: argparse.Namespace) -> dict[str, str]:
    return {
        "CustomerID": str(args.customer),
        "EmployeeID": str(args.employee),
        "ShipVia": str(args.shipper),
        "ProductID": str(args.product),
        "UnitPrice": str(args.unit_price),
        "Quantity": str(args.quantity),
    }


def _post_failure_supervisor_calls(result) -> int:
    """Count VLM calls caused by a rejected mutating action.

    Initial deliberate grounding is not recovery. A later deliberate/recover
    trace for the same step counts only when an earlier non-epistemic command
    for that step was rejected by ActionMonitor.
    """

    rejected_steps: set[str] = set()
    calls = 0
    for trace in result.traces:
        if (
            trace.plan_step_id in rejected_steps
            and trace.path in {"deliberate", "recover"}
        ):
            calls += 1
        if not trace.accepted and not trace.epistemic_action:
            rejected_steps.add(trace.plan_step_id)
    return calls


def _perception_sensors(args: argparse.Namespace):
    """Build three independent streams from explicit experiment settings."""
    return build_hybrid_sensor_suite(
        structural_only=args.structural_only,
        visual_only=args.visual_only,
        ui_detector=args.ui_detector,
        ocr_backend=args.ocr_backend,
        omniparser_endpoint=args.omniparser_endpoint,
    )


def main() -> int:
    _configure_console()
    args = _parser().parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be at least 1")
    if not 1 <= args.drift_from_episode <= args.episodes + 1:
        raise SystemExit(
            "--drift-from-episode must be between 1 and episodes + 1"
        )
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing; add it to .env")
    try:
        drift = AccessDriftConfig.parse(
            args.drift,
            seed=args.drift_seed,
            intensity=args.drift_intensity,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    order_values = _order_values(args)
    instruction = args.instruction or _instruction_for(order_values)

    # This is the complete agent input. The benchmark oracle below is kept out
    # of both the Goal and the Environment observation stream.
    goal = NaturalLanguageGoalInterpreter().interpret(instruction)
    planner = OpenAIGeneralPlanner(
        model=args.planner_model or args.model,
        config=GeneralPlannerConfig(
            validation_retries=2,
            reuse_validated_plans=True,
        ),
    )
    try:
        perception_sensors = _perception_sensors(args)
    except SensorUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    controller = HierarchicalHybridAgent(
        AgentConfig(
            confidence_threshold=args.threshold,
            require_visual_anchor_for_fast_path=True,
            max_steps=40,
        ),
        reasoner=OpenAIVisionReasoner(model=args.model),
        structural_mediator=StructuralMediator(
            affordance_integrator=HybridAffordanceIntegrator(
                perception_sensors,
                parallel=True,
                prefer_structural_fast_path=args.structural_only
            )
        ),
    )
    environment = NorthwindOrderEnvironment(
        args.database,
        request=None,
        working_database=args.working_copy,
        action_settle_ms=args.settle_ms,
        mask_control_identity=not args.expose_control_identity,
        expose_database_state=False,
        visual_only=args.visual_only,
        # Each episode assigns its phase before reset. Starting stable ensures
        # that the cache contains a pre-drift visual reference.
        drift=AccessDriftConfig(),
    )
    expected = (
        _expected_order(args.expected_order_json)
        if args.expected_order_json is not None
        else order_values
    )

    print("Agent instruction:", goal.instruction)
    print("Agent goal parameters:", dict(goal.parameters))
    print("Agent-visible database oracle: disabled")
    print("Application-specific planner: disabled")
    print("Planner: general whole-plan planner")
    print(
        "Perception sensors: "
        + " + ".join(sensor.name for sensor in perception_sensors)
        + (
            " (structural ablation)"
            if args.structural_only
            else " (visual-only, parallel)"
            if args.visual_only
            else " (hybrid, parallel)"
        )
    )
    print(
        "Action channel: "
        + (
            "visual coordinate with UIA-assisted dispatch (UIA hidden from agent)"
            if args.visual_only
            else "coordinate action with UIA-assisted delivery"
        )
    )
    print(
        f"Reflex policy: cached visual anchor confidence >= {args.threshold:.2f}"
    )
    print(
        "Configured Access drift: "
        + (" + ".join(drift.names) if drift.enabled else "none")
        + f" (seed={drift.seed}, intensity={drift.intensity}, "
        + f"from episode={args.drift_from_episode})"
    )
    print(
        "Interface identity: "
        + (
            "unavailable (visual-only)"
            if args.visual_only
            else "exposed (ablation)"
            if args.expose_control_identity
            else "masked"
        )
    )

    try:
        coordinator = ExecutionCoordinator(planner, controller)
        all_successful = True
        total_post_failure_calls = 0
        total_rejected_attempts = 0
        for episode in range(1, args.episodes + 1):
            drift_active = episode >= args.drift_from_episode
            environment.drift = drift if drift_active else AccessDriftConfig()
            phase = (
                "stable/cold-cache learning"
                if episode == 1 and not drift_active
                else "drift detection and repair"
                if episode == args.drift_from_episode and drift.enabled
                else "repaired-cache reuse"
                if drift_active and drift.enabled
                else "stable-cache reuse"
            )
            planner_before = planner.calls
            plan_cache_before = planner.plan_cache_hits
            vision_before = controller.reasoner.calls
            episode_started = time.perf_counter()
            print(f"\nEpisode {episode}/{args.episodes}: {phase}", flush=True)
            if drift_active and drift.enabled:
                layouts = environment.resolved_field_layout()
                drift_fields = (*layouts["main"], *layouts["detail"])
                print(
                    "Episode drift instance: "
                    + "; ".join(
                        f"{item.field}={item.label_text!r}"
                        f"@({item.left},{item.top})"
                        for item in drift_fields
                    ),
                    flush=True,
                )
            result = coordinator.run(
                environment,
                goal,
                observer=ConsoleObserver(),
            )
            durable_state = dict(environment.order_state())
            oracle = NorthwindOrderEvaluator().evaluate(durable_state, expected)
            episode_success = result.success and oracle.success
            all_successful = all_successful and episode_success
            post_failure_calls = _post_failure_supervisor_calls(result)
            rejected_attempts = sum(
                1
                for trace in result.traces
                if not trace.accepted and not trace.epistemic_action
            )
            total_post_failure_calls += post_failure_calls
            total_rejected_attempts += rejected_attempts
            print(
                "Episode scene-graph result:",
                "SUCCESS" if result.success else "FAILED",
            )
            print("Durable database state:", durable_state)
            print("Private benchmark oracle:", "PASS" if oracle.success else "FAIL")
            if oracle.mismatches:
                print("Oracle mismatches:", dict(oracle.mismatches))
            print(f"Episode planner calls: {planner.calls - planner_before}")
            print(
                "Episode plan source: "
                + (
                    "validated-plan cache"
                    if planner.plan_cache_hits > plan_cache_before
                    else "System-2 planner"
                )
            )
            print(
                "Episode VLM supervisor action calls: "
                f"{controller.reasoner.calls - vision_before}"
            )
            print(
                "Episode post-failure VLM recovery calls: "
                f"{post_failure_calls}"
            )
            print(f"Episode rejected action attempts: {rejected_attempts}")
            print(
                "Episode wall-clock time: "
                f"{(time.perf_counter() - episode_started) * 1000.0:.0f} ms"
            )
            if result.loop_metrics:
                loops = result.loop_metrics
                print(
                    "Episode asynchronous loops: "
                    f"reflex={loops.reflex_cycles}, "
                    f"structural={loops.structural_updates}, "
                    f"supervisor={loops.supervisor_jobs}, "
                    f"parallel-perception="
                    f"{'yes' if loops.parallel_perception else 'no'}"
                )
            if args.print_scene_graph and coordinator.world_model is not None:
                _print_scene_graph(coordinator.world_model.scene_graph)
            if args.anchor_debug_dir is not None:
                _save_anchor_templates(
                    controller,
                    args.anchor_debug_dir / f"episode-{episode}",
                )

        print(f"\nTotal planner calls: {planner.calls}")
        print(f"Validated plan cache hits: {planner.plan_cache_hits}")
        print(f"Total VLM supervisor action calls: {controller.reasoner.calls}")
        print(
            "Total post-failure VLM recovery calls: "
            f"{total_post_failure_calls}"
        )
        print(f"Total rejected action attempts: {total_rejected_attempts}")
        return 0 if all_successful else 1
    except GeneralPlanningError as exc:
        print(f"Planning stopped safely: {exc}")
        if args.print_scene_graph and controller.world_model is not None:
            _print_scene_graph(controller.world_model.scene_graph)
        if args.anchor_debug_dir is not None:
            _save_anchor_templates(controller, args.anchor_debug_dir / "failed")
        return 2
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
