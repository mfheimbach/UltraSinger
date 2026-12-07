"""Stages for the worker tests (importable by the spawned worker processes)."""

import dataclasses
import os
import time

from pipeline.core import Stage, stage

_HOARD = []


@stage
class _Pid(Stage):
    name = "test.w.pid"
    cache = False
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        pass

    def run(self, ctx, text):
        return {"pid": os.getpid()}


@stage
class _CrashOnce(Stage):
    """Dies hard (no exception) on its first call: the marker file is the memory between workers."""
    name = "test.w.crash_once"
    cache = False
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        marker: str = ""

    def run(self, ctx, text):
        if not os.path.exists(self.params.marker):
            open(self.params.marker, "w").close()
            os._exit(3)
        return {"pid": os.getpid()}


@stage
class _Sleep(Stage):
    name = "test.w.sleep"
    cache = False
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        seconds: float = 0.0

    def run(self, ctx, text):
        time.sleep(self.params.seconds)
        return {"pid": os.getpid()}


@stage
class _Grow(Stage):
    """Keeps 200 MB more per call (a leak)."""
    name = "test.w.grow"
    cache = False
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        pass

    def run(self, ctx, text):
        _HOARD.append(bytearray(200 * 2**20))
        return {"pid": os.getpid()}


@stage
class _Fail(Stage):
    name = "test.w.fail"
    cache = False
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        pass

    def run(self, ctx, text):
        raise ValueError("boom in the stage")


@stage
class _OomOnce(Stage):
    """A GPU stage whose first call runs out of GPU memory (the marker file remembers it across workers)."""
    name = "test.w.oom_once"
    cache = False
    gpu_model = True
    inputs = {"text": "text"}
    outputs = {"pid": "pid"}

    @dataclasses.dataclass
    class Params:
        marker: str = ""
        always: bool = False

    def run(self, ctx, text):
        if self.params.always or not os.path.exists(self.params.marker):
            open(self.params.marker, "w").close()
            raise RuntimeError("CUDA failed with error out of memory")
        return {"pid": os.getpid()}
