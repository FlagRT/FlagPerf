# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""External training-loop observation adapter (zero-overhead when inactive).

Importing this module does not import torch. Use around an existing
``torch.distributed`` / FSDP2 / Megatron / FlagScale training loop::

    from flagprof.training import ObservationSession

    with ObservationSession() as obs:
        for step in range(steps):
            with obs.phase("data", step=step):
                batch = next(loader)
            with obs.phase("forward", step=step):
                loss = loss_fn(model(**batch))
            with obs.phase("backward", step=step):
                loss.backward()
            with obs.phase("optimizer", step=step):
                opt.step()
                opt.zero_grad()
            with obs.phase("step", step=step):
                pass

Observation is enabled only when ``FLAGPROF_TRAIN_OBSERVE`` is set to a
non-empty store root path; otherwise every method is a pure no-op.
"""
from contextlib import nullcontext
import os


class ObservationSession:
    """Context manager attaching FlagPerf training observation to an external loop."""

    def __init__(
        self,
        *,
        task="external",
        device=None,
        diagnostic="flagscale-integration/1",
        report=False,
    ):
        self.enabled = bool(os.environ.get("FLAGPROF_TRAIN_OBSERVE"))
        self.task = task
        self.device = device
        self.diagnostic = diagnostic
        self.report = report
        self.observation = None
        self.handle = None
        self.run = None

    def __enter__(self):
        if not self.enabled:
            return self
        from types import SimpleNamespace
        from flagprof.training.__main__ import observation_start

        self.observation = observation_start(
            SimpleNamespace(task=self.task, device=self.device),
            diagnostic=self.diagnostic,
        )
        self.handle = self.observation["handle"]
        self.run = self.observation["run"]
        return self

    def phase(self, name, *, step, microstep=None, **attrs):
        if not self.enabled:
            return nullcontext()
        from flagprof.training import phase as training_phase

        return training_phase(name, step=step, microstep=microstep, **attrs)

    def register_model(self, model):
        if not self.enabled:
            return model
        from flagprof.training import register_model as training_register_model

        return training_register_model(model)

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled or self.observation is None:
            return False
        from flagprof.training.__main__ import observation_close

        observation = self.observation
        self.observation = None
        observation_close(observation, failed=exc_type is not None, report=self.report)
        return False


__all__ = ["ObservationSession"]
