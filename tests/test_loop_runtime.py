from __future__ import annotations

import threading
import time

import numpy as np

from resilient_cua.affordance_integration import (
    HybridAffordanceIntegrator,
    PerceptModality,
)
from resilient_cua.loop_runtime import AsyncLoopRuntime
from resilient_cua.models import Observation
from resilient_cua.world_model import StructuralMediator


class _BlockingSensor:
    modality = PerceptModality.STRUCTURAL

    def __init__(
        self,
        name: str,
        started_count: list[int],
        count_lock: threading.Lock,
        both_sensors_started: threading.Event,
        release: threading.Event,
    ) -> None:
        self.name = name
        self._started_count = started_count
        self._count_lock = count_lock
        self._both_sensors_started = both_sensors_started
        self._release = release

    def detect(self, observation):
        with self._count_lock:
            self._started_count[0] += 1
            if self._started_count[0] == 2:
                self._both_sensors_started.set()
        if not self._release.wait(timeout=2.0):
            raise TimeoutError("parallel perception test was not released")
        return ()


def _observation() -> Observation:
    return Observation(
        np.zeros((40, 60, 3), dtype=np.uint8),
        (),
        time.time(),
        7,
        {},
    )


def test_three_loops_and_perception_streams_run_concurrently() -> None:
    started_count = [0]
    count_lock = threading.Lock()
    both_sensors_started = threading.Event()
    supervisor_started = threading.Event()
    release = threading.Event()
    sensors = (
        _BlockingSensor(
            "sensor-a",
            started_count,
            count_lock,
            both_sensors_started,
            release,
        ),
        _BlockingSensor(
            "sensor-b",
            started_count,
            count_lock,
            both_sensors_started,
            release,
        ),
    )
    mediator = StructuralMediator(
        affordance_integrator=HybridAffordanceIntegrator(sensors, parallel=True)
    )
    observation = _observation()

    with AsyncLoopRuntime(mediator) as loops:
        structural = loops.structural.submit(observation)

        def supervisor_job() -> str:
            supervisor_started.set()
            if not release.wait(timeout=2.0):
                raise TimeoutError("supervisor test job was not released")
            return threading.current_thread().name

        supervisor = loops.supervisor.submit("test-supervision", supervisor_job)
        try:
            assert both_sensors_started.wait(timeout=1.0)
            assert supervisor_started.wait(timeout=1.0)
        finally:
            release.set()

        snapshot = loops.structural.resolve(structural, observation)
        supervisor_thread = supervisor.result(timeout=2.0)
        metrics = loops.metrics()

    assert snapshot.revision == 1
    assert snapshot.world_model.observation_step == observation.step_index
    assert snapshot.thread_name.startswith("cua-structural-loop")
    assert supervisor_thread.startswith("cua-supervisor-loop")
    assert metrics.structural_updates == 1
    assert metrics.supervisor_jobs == 1
    assert metrics.parallel_perception
    assert metrics.perception_sensors == ("sensor-a", "sensor-b")


def test_structural_loop_versions_successive_immutable_observations() -> None:
    mediator = StructuralMediator(
        affordance_integrator=HybridAffordanceIntegrator(
            (_BlockingFreeSensor("structural"),),
            parallel=True,
        )
    )
    first = _observation()
    second = Observation(
        first.screenshot.copy(),
        (),
        first.timestamp + 1.0,
        first.step_index + 1,
        {},
    )

    with AsyncLoopRuntime(mediator) as loops:
        first_snapshot = loops.structural.analyze(first)
        second_snapshot = loops.structural.analyze(second)
        latest = loops.structural.latest

    assert first_snapshot.revision == 1
    assert second_snapshot.revision == 2
    assert latest is second_snapshot
    assert latest.observation is second


class _BlockingFreeSensor:
    modality = PerceptModality.STRUCTURAL

    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, observation):
        return ()
