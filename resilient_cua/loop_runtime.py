"""Runtime boundary for the three asynchronous control loops.

The desktop/browser adapter remains owned by the calling thread because UI
automation libraries are commonly thread-affine.  Immutable observations are
handed to a structural worker, while high-cost planning and VLM repair are
serialized on a separate supervisor worker.  The calling thread is therefore
the deterministic reflex loop.  Explicit future barriers preserve closed-loop
safety: no task action is accepted until the structural result for the exact
post-action observation has arrived.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .models import Action, Observation
from .world_model import StructuralMediator, StructuralWorldModel


T = TypeVar("T")


@dataclass(frozen=True)
class LoopOperation:
    """One timestamped unit of work performed by a background loop."""

    sequence: int
    operation: str
    submitted_at: float
    started_at: float
    completed_at: float
    thread_name: str
    succeeded: bool

    @property
    def latency_ms(self) -> float:
        return (self.completed_at - self.submitted_at) * 1000.0


@dataclass(frozen=True)
class StructuralSnapshot:
    """Versioned hand-off from the structural loop to the reflex loop."""

    revision: int
    observation: Observation
    world_model: StructuralWorldModel
    submitted_at: float
    completed_at: float
    thread_name: str

    @property
    def latency_ms(self) -> float:
        return (self.completed_at - self.submitted_at) * 1000.0


@dataclass(frozen=True)
class LoopMetrics:
    """Auditable scheduling summary for one coordinator run."""

    reflex_cycles: int
    structural_updates: int
    supervisor_jobs: int
    structural_latency_ms: float
    supervisor_latency_ms: float
    structural_operations: tuple[str, ...]
    supervisor_operations: tuple[str, ...]
    structural_threads: tuple[str, ...]
    supervisor_threads: tuple[str, ...]
    parallel_perception: bool
    perception_sensors: tuple[str, ...]


class StructuralLoop:
    """Asynchronously build hierarchy and scene graph from observations."""

    def __init__(self, mediator: StructuralMediator) -> None:
        self.mediator = mediator
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="cua-structural-loop",
        )
        self._lock = threading.Lock()
        self._next_revision = 0
        self._latest: StructuralSnapshot | None = None
        self._operations: list[LoopOperation] = []

    def submit(self, observation: Observation) -> Future[StructuralSnapshot]:
        """Queue one immutable observation without blocking the reflex loop."""
        with self._lock:
            self._next_revision += 1
            revision = self._next_revision
        submitted = time.perf_counter()

        def build() -> StructuralSnapshot:
            """Build the component output from the supplied normalized inputs."""
            started = time.perf_counter()
            thread_name = threading.current_thread().name
            succeeded = False
            try:
                world = self.mediator.analyze(observation)
                completed = time.perf_counter()
                snapshot = StructuralSnapshot(
                    revision,
                    observation,
                    world,
                    submitted,
                    completed,
                    thread_name,
                )
                with self._lock:
                    if self._latest is None or revision > self._latest.revision:
                        self._latest = snapshot
                succeeded = True
                return snapshot
            finally:
                completed = time.perf_counter()
                with self._lock:
                    self._operations.append(
                        LoopOperation(
                            revision,
                            "perceive-structure-and-update-world-model",
                            submitted,
                            started,
                            completed,
                            thread_name,
                            succeeded,
                        )
                    )

        return self._executor.submit(build)

    @staticmethod
    def resolve(
        future: Future[StructuralSnapshot],
        expected_observation: Observation,
    ) -> StructuralSnapshot:
        """Join at a safety barrier and reject a stale observation hand-off."""
        snapshot = future.result()
        if snapshot.observation is not expected_observation:
            raise RuntimeError("structural loop returned a stale observation")
        if (
            snapshot.world_model.observation_step
            != expected_observation.step_index
            or snapshot.world_model.observation_timestamp
            != expected_observation.timestamp
        ):
            raise RuntimeError("world model version does not match its observation")
        return snapshot

    def analyze(self, observation: Observation) -> StructuralSnapshot:
        return self.resolve(self.submit(observation), observation)

    @property
    def latest(self) -> StructuralSnapshot | None:
        with self._lock:
            return self._latest

    @property
    def operations(self) -> tuple[LoopOperation, ...]:
        with self._lock:
            return tuple(self._operations)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


class SupervisorLoop:
    """Serialize planning, replanning, and VLM repair off the reflex thread."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="cua-supervisor-loop",
        )
        self._lock = threading.Lock()
        self._next_sequence = 0
        self._operations: list[LoopOperation] = []

    def submit(
        self,
        operation: str,
        function: Callable[..., T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[T]:
        """Submit work to the dedicated loop and return its completion handle."""
        with self._lock:
            self._next_sequence += 1
            sequence = self._next_sequence
        submitted = time.perf_counter()

        def invoke() -> T:
            """Execute the supplied operation on this loop."""
            started = time.perf_counter()
            thread_name = threading.current_thread().name
            succeeded = False
            try:
                result = function(*args, **kwargs)
                succeeded = True
                return result
            finally:
                completed = time.perf_counter()
                with self._lock:
                    self._operations.append(
                        LoopOperation(
                            sequence,
                            operation,
                            submitted,
                            started,
                            completed,
                            thread_name,
                            succeeded,
                        )
                    )

        return self._executor.submit(invoke)

    def call(
        self,
        operation: str,
        function: Callable[..., T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Invoke the supervisor loop synchronously from coordinator code."""
        return self.submit(operation, function, *args, **kwargs).result()

    def flush(self) -> None:
        """Wait for previously queued outcome updates without adding metrics."""
        self._executor.submit(lambda: None).result()

    @property
    def operations(self) -> tuple[LoopOperation, ...]:
        with self._lock:
            return tuple(self._operations)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


class ReflexLoop:
    """Thread-affine, deterministic grounding and effect delivery loop."""

    def __init__(self) -> None:
        self.cycles = 0

    def decide(self, function: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        return function(*args, **kwargs)

    def execute(self, environment: Any, action: Action) -> bool:
        self.cycles += 1
        return bool(environment.execute(action))


class AsyncLoopRuntime:
    """Own the three loop schedulers and expose a single lifecycle boundary."""

    def __init__(self, mediator: StructuralMediator) -> None:
        self.reflex = ReflexLoop()
        self.structural = StructuralLoop(mediator)
        self.supervisor = SupervisorLoop()
        integrator = mediator.affordance_integrator
        self._parallel_perception = bool(
            getattr(integrator, "parallel", False)
            and len(getattr(integrator, "sensors", ())) > 1
        )
        self._perception_sensors = tuple(
            sensor.name for sensor in getattr(integrator, "sensors", ())
        )

    def metrics(self) -> LoopMetrics:
        """Return a snapshot of loop activity and latency counters."""
        structural = self.structural.operations
        supervisor = self.supervisor.operations
        return LoopMetrics(
            reflex_cycles=self.reflex.cycles,
            structural_updates=len(structural),
            supervisor_jobs=len(supervisor),
            structural_latency_ms=sum(item.latency_ms for item in structural),
            supervisor_latency_ms=sum(item.latency_ms for item in supervisor),
            structural_operations=tuple(item.operation for item in structural),
            supervisor_operations=tuple(item.operation for item in supervisor),
            structural_threads=tuple(sorted({item.thread_name for item in structural})),
            supervisor_threads=tuple(sorted({item.thread_name for item in supervisor})),
            parallel_perception=self._parallel_perception,
            perception_sensors=self._perception_sensors,
        )

    def close(self) -> None:
        # Finish supervisor state updates before releasing either worker.
        self.supervisor.flush()
        self.structural.close()
        self.supervisor.close()

    def __enter__(self) -> "AsyncLoopRuntime":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
