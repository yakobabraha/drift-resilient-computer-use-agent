"""Application-independent reuse of successfully verified semantic plans."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from .models import ActionType
from .planning import Condition, Goal, Plan, PlanStep, Planner
from .scene_graph import SemanticSceneGraph


class PlanTemplateError(ValueError):
    """Raised when a concrete plan cannot be safely parameterized or rebound."""


def _clean_bindings(bindings: Mapping[str, str]) -> dict[str, str]:
    """Normalize task bindings before compiling or reusing a plan template."""
    cleaned = {
        str(key).strip(): str(value)
        for key, value in bindings.items()
        if str(key).strip()
    }
    if not cleaned:
        raise PlanTemplateError("plan-template bindings must not be empty")
    if any(not value.strip() for value in cleaned.values()):
        raise PlanTemplateError("plan-template binding values must not be empty")
    return cleaned


@dataclass(frozen=True)
class VerifiedPlanTemplate:
    """A semantic plan whose task values have been replaced by named slots.

    The template is compiled from a model-generated plan, not authored with
    application knowledge.  Only literal values supplied by the batch adapter
    may become slots, and every TYPE step must map to exactly one such value.
    """

    source_plan: Plan
    step_slots: tuple[tuple[str, str], ...]
    source_values: tuple[tuple[str, str], ...]

    @classmethod
    def compile(
        cls,
        plan: Plan,
        bindings: Mapping[str, str],
    ) -> "VerifiedPlanTemplate":
        """Convert a verified plan into a reusable structure with record-value placeholders."""
        values = _clean_bindings(bindings)
        slots: list[tuple[str, str]] = []
        used_keys: set[str] = set()
        for step in plan.steps:
            if step.action != ActionType.TYPE:
                continue
            matches = [key for key, value in values.items() if value == step.value]
            if len(matches) != 1:
                raise PlanTemplateError(
                    f"TYPE step {step.step_id!r} must match exactly one supplied "
                    "record value"
                )
            key = matches[0]
            slots.append((step.step_id, key))
            used_keys.add(key)
        if not slots:
            raise PlanTemplateError("a reusable plan requires at least one TYPE step")
        return cls(
            source_plan=plan,
            step_slots=tuple(slots),
            source_values=tuple((key, values[key]) for key in sorted(used_keys)),
        )

    @property
    def binding_keys(self) -> tuple[str, ...]:
        return tuple(key for key, _ in self.source_values)

    def _bind_condition(
        self,
        condition: Condition,
        bindings: Mapping[str, str],
    ) -> Condition:
        """Replace one condition placeholder with the current authorized value."""
        source_to_key = {value: key for key, value in self.source_values}
        key = source_to_key.get(condition.expected_value or "")
        if key is None:
            return condition
        return replace(condition, expected_value=bindings[key])

    def bind(self, goal: Goal, bindings: Mapping[str, str]) -> Plan:
        """Bind the current task values into a previously verified plan template."""
        values = _clean_bindings(bindings)
        missing = [key for key in self.binding_keys if key not in values]
        if missing:
            raise PlanTemplateError(
                "record is missing plan-template bindings: " + ", ".join(missing)
            )
        step_slots = dict(self.step_slots)
        rebound_steps: list[PlanStep] = []
        prior_effects: list[Condition] = []
        for step in self.source_plan.steps:
            preconditions = tuple(
                self._bind_condition(condition, values)
                for condition in step.preconditions
            )
            postconditions = tuple(
                self._bind_condition(condition, values)
                for condition in step.postconditions
            )
            if step.action == ActionType.CLICK:
                # Model-authored click guards often paraphrase an earlier TYPE
                # effect (for example "amount is filled") in a different
                # condition shape. On a verified reusable plan, replace only
                # guards addressing such a target with the exact monitored
                # postcondition that produced it. Unrelated safety guards and
                # the click target's own exists/enabled/unblocked guards remain
                # untouched. This is application-independent and strengthens
                # the evidence contract instead of silently dropping a guard.
                canonical: list[Condition] = []
                for condition in preconditions:
                    replacements = tuple(
                        effect
                        for effect in prior_effects
                        if self._same_target(condition, effect)
                    )
                    candidates = replacements or (condition,)
                    for candidate in candidates:
                        if candidate not in canonical:
                            canonical.append(candidate)
                preconditions = tuple(canonical)
            rebound = replace(
                step,
                value=(
                    values[step_slots[step.step_id]]
                    if step.step_id in step_slots
                    else step.value
                ),
                preconditions=preconditions,
                postconditions=postconditions,
            )
            rebound_steps.append(rebound)
            prior_effects.extend(postconditions)
        return Plan(
            goal=goal,
            steps=tuple(rebound_steps),
            planner_name=f"{self.source_plan.planner_name}+verified-template",
            goal_conditions=tuple(
                self._bind_condition(condition, values)
                for condition in self.source_plan.goal_conditions
            ),
        )

    @staticmethod
    def _same_target(left: Condition, right: Condition) -> bool:
        """Whether two guards address the same stable semantic entity."""

        left_query = left.query
        right_query = right.query
        return bool(
            left_query.semantic_name == right_query.semantic_name
            or (
                left_query.entity_id is not None
                and left_query.entity_id == right_query.entity_id
            )
        )


class ReusablePlanTemplatePlanner:
    """Reuse one verified workflow while binding fresh task data per episode.

    The wrapped planner still owns initial planning and exception replanning.
    This adapter never invents targets or steps.  A candidate template is
    promoted only after the coordinator reports successful postcondition and
    goal verification for the complete episode.
    """

    def __init__(self, planner: Planner) -> None:
        self.planner = planner
        self.template: VerifiedPlanTemplate | None = None
        self.template_cache_hits = 0
        self.template_cache_misses = 0
        self.template_invalidations = 0
        self._bindings: dict[str, str] | None = None
        self._candidate: VerifiedPlanTemplate | None = None
        self._used_template = False

    def __getattr__(self, name: str) -> Any:
        # Preserve the wrapped planner's model-call and token metrics.
        return getattr(self.planner, name)

    def set_bindings(self, bindings: Mapping[str, str]) -> None:
        """Supply task data without exposing a domain schema to the planner."""

        self._bindings = _clean_bindings(bindings)

    def _require_bindings(self) -> dict[str, str]:
        """Require task bindings before a reusable template can be selected."""
        if self._bindings is None:
            raise PlanTemplateError(
                "set_bindings() must be called before each template-planner episode"
            )
        return self._bindings

    def start_episode(self, goal: Goal) -> None:
        """Initialize episode-local state while retaining reusable knowledge."""
        self._require_bindings()
        self._candidate = None
        self._used_template = False
        start = getattr(self.planner, "start_episode", None)
        if callable(start):
            start(goal)

    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        """Reuse a validated template when possible and otherwise call the base planner once."""
        bindings = self._require_bindings()
        if self.template is not None:
            try:
                plan = self.template.bind(goal, bindings)
            except PlanTemplateError:
                self.template = None
                self.template_invalidations += 1
            else:
                self.template_cache_hits += 1
                self._used_template = True
                return plan

        self.template_cache_misses += 1
        plan = self.planner.create_plan(goal, graph)
        if plan.steps:
            self._candidate = VerifiedPlanTemplate.compile(plan, bindings)
        return plan

    def observe_outcome(self, trace: Any) -> None:
        observe = getattr(self.planner, "observe_outcome", None)
        if callable(observe):
            observe(trace)

    def replan(
        self,
        goal: Goal,
        graph: SemanticSceneGraph,
        remaining_plan: Plan,
        reason: str,
    ) -> Plan:
        # Replanning is evidence that the cached workflow is no longer valid.
        """Create a corrected remaining plan from the latest failure evidence."""
        if self.template is not None:
            self.template_invalidations += 1
        self.template = None
        self._candidate = None
        self._used_template = False
        replan = getattr(self.planner, "replan", None)
        if callable(replan):
            plan = replan(goal, graph, remaining_plan, reason)
        else:
            plan = self.planner.create_plan(goal, graph)
        # An exception replan normally contains only the unfinished suffix of
        # the workflow. It recovers this episode but is not a complete batch
        # template. Only an initial whole plan may be promoted after end-to-end
        # verification.
        return plan

    def finish_episode(self, goal: Goal, success: bool) -> None:
        """Finalize reusable state after the episode outcome is known."""
        finish = getattr(self.planner, "finish_episode", None)
        if callable(finish):
            finish(goal, success)
        if success and self._candidate is not None:
            self.template = self._candidate
        elif not success:
            if self.template is not None:
                self.template_invalidations += 1
            self.template = None
        self._candidate = None
        self._bindings = None
