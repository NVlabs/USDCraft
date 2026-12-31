# Adapted from PyRUA-Lean's isolated_cells.py (Apache-2.0).
# Copyright 2026 PyRUA-Lean Contributors
# WoI-RUA changes the robot RPC checks and restarts failed workers.
"""Run model Python in a Linux namespace with a JSON-only robot API."""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import math
import os
import resource
import select
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pyrualean
from pyrualean._backend import EpisodeFinished
from pyrualean.arms import ArmResult, ArmToolkit, _blocked_message, _to_png, _trim
from pyrualean.prompt import _public_members, constants_of
from pyrualean.robotwin_xpl import RobotwinXplRobot
from pyrualean.sandbox import audit_source, blocked_names, make_builtins

MAX_LINE = 24 * 1024 * 1024
MEMBERS = _public_members(RobotwinXplRobot)
CONSTANTS = constants_of(RobotwinXplRobot)
RESULTS = {cls.__name__: cls for cls in RobotwinXplRobot.RESULT_TYPES}
ARTIFACTS = ("cam_head.png", "cam_left_wrist.png", "cam_right_wrist.png")


def b64(data):
    return base64.b64encode(data).decode("ascii")


def unb64(text):
    return base64.b64decode(text, validate=True)


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"unsupported array dtype {value.dtype}")
        return {"@array": [value.dtype.str, value.shape, b64(value.tobytes())]}
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, bytes):
        return {"@bytes": b64(value)}
    if is_dataclass(value):
        return {
            "@result": type(value).__name__,
            "fields": {field.name: encode(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, tuple):
        return {"@tuple": list(map(encode, value))}
    if isinstance(value, list):
        return list(map(encode, value))
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def decode(value):
    """Decode trusted robot results in the child only."""
    if isinstance(value, list):
        return list(map(decode, value))
    if not isinstance(value, dict):
        return value
    if "@array" in value:
        dtype, shape, data = value["@array"]
        return np.frombuffer(unb64(data), dtype=np.dtype(dtype)).reshape(shape).copy()
    if "@bytes" in value:
        return unb64(value["@bytes"])
    if "@tuple" in value:
        return tuple(map(decode, value["@tuple"]))
    if "@result" in value:
        return RESULTS[value["@result"]](**decode(value["fields"]))
    return {key: decode(item) for key, item in value.items()}


def plain(value):
    """Only JSON data may become arguments to host robot methods."""
    if isinstance(value, (np.ndarray, np.generic)):
        return plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return list(map(plain, value))
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise TypeError("robot arguments must be finite JSON values")


def write_message(stream, message):
    data = json.dumps(message, separators=(",", ":")).encode()
    if len(data) > MAX_LINE:
        raise ValueError("policy message exceeded size limit")
    stream.write(data + b"\n")
    stream.flush()


def command(worker_python):
    bwrap = shutil.which("bwrap") if sys.platform == "linux" else None
    if not bwrap:
        raise RuntimeError("Linux bubblewrap is required to run policy Python")
    python = Path(worker_python).absolute()
    prefix = python.parent.parent.resolve()
    if not python.is_file() or not python.resolve().is_relative_to("/usr"):
        raise ValueError("worker Python must be /usr Python or a venv symlinked to /usr Python")
    if not prefix.is_relative_to("/usr") and (not (prefix / "pyvenv.cfg").is_file() or prefix == Path.home()):
        raise ValueError("worker venv must have a dedicated Python prefix")
    source = Path(pyrualean.__file__).resolve().parent
    cmd = [
        bwrap,
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "HOME",
        "/workspace",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind-try",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "67108864",
        "--tmpfs",
        "/tmp",
        "--size",
        "134217728",
        "--tmpfs",
        "/workspace",
        "--ro-bind",
        str(source),
        "/opt/pyr/src/pyrualean",
        "--ro-bind",
        str(Path(__file__).resolve()),
        "/opt/pyr/worker.py",
    ]
    if not prefix.is_relative_to("/usr"):
        cmd += ["--ro-bind", str(prefix), str(prefix)]
    return cmd + [
        "--chdir",
        "/workspace",
        "--setenv",
        "PYTHONPATH",
        "/opt/pyr/src",
        "--",
        str(python),
        "-B",
        "/opt/pyr/worker.py",
        "--worker",
    ]


class Worker:
    def __init__(self, worker_python, diagnostic):
        self.worker_python = worker_python
        self.diagnostic = diagnostic
        self.start()

    def start(self):
        diagnostic = self.diagnostic
        with diagnostic.open("ab") as stderr:
            self.process = subprocess.Popen(
                command(self.worker_python),
                env={},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
            )
        self.buffer = bytearray()
        try:
            if self.receive(time.monotonic() + 30) != {"type": "ready"}:
                raise RuntimeError("worker did not report readiness")
        except Exception as exc:
            self.close()
            raise RuntimeError(f"isolated worker startup failed. See {diagnostic}") from exc

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait(timeout=125)

    def send(self, message):
        write_message(self.process.stdin, message)

    def receive(self, deadline):
        fd = self.process.stdout.fileno()
        while b"\n" not in self.buffer:
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError("isolated worker response timed out")
            part = os.read(fd, 65536)
            if not part:
                raise EOFError("isolated worker exited")
            self.buffer.extend(part)
            if len(self.buffer) > MAX_LINE:
                raise ValueError("policy worker response exceeded size limit")
        line, remaining = self.buffer.split(b"\n", 1)
        self.buffer = bytearray(remaining)
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError("policy worker response must be an object")
        return value


class IsolatedArmToolkit(ArmToolkit):
    """Preserve upstream budgets and recording while running cells in the worker."""

    def __init__(self, *args, worker, **kwargs):
        super().__init__(*args, **kwargs)
        self.worker = worker
        self.worker_failed = False

    def _rpc(self, message):
        try:
            name = message["method"]
            args = plain(message["args"])
            kwargs = plain(message["kwargs"])
            if not isinstance(args, list) or not isinstance(kwargs, dict):
                raise TypeError("invalid robot arguments")
            member = MEMBERS.get(name)
            if member is None:
                raise ValueError("unknown robot API member")
            if name == "artifact":
                artifact = args[0] if args else kwargs.get("name")
                if artifact not in ARTIFACTS:
                    raise ValueError("artifact must name a documented camera PNG")
            value = getattr(self.robo, name)
            result = value if isinstance(member, property) else value(*args, **kwargs)
            return {"type": "return", "value": encode(result)}
        except EpisodeFinished as exc:
            return {"type": "return", "episode_finished": str(exc.reason)}
        except Exception as exc:  # noqa: BLE001 - report robot errors to the worker
            return {"type": "return", "error": _trim(f"{type(exc).__name__}: {exc}", 1000)}

    def _python(self, code):
        if not self._budget_left(self._cell_index):
            return ArmResult({"error": "call budget exhausted: call finish", "cell": self._cell_index})
        self._cell_index += 1
        index = self._cell_index
        (self.workspace / f"cell_{index:03d}.py").write_text(code, encoding="utf-8")
        if len(code) > 128 * 1024:
            return self._feedback({"cell": index, "exception": "cell exceeded size limit"})
        self._last_flags = audit_source(code, workspace=self.workspace)
        if self.worker_failed:
            return self._feedback({"cell": index, "exception": "isolated worker unavailable"})
        deadline = time.monotonic() + 125
        try:
            self.worker.send({"type": "cell", "code": code, "index": index})
            for calls in range(257):
                message = self.worker.receive(deadline)
                if message.get("type") == "result":
                    rendered = message.get("result")
                    images = message.get("images")
                    if not isinstance(rendered, dict) or not isinstance(images, list) or len(images) > 8:
                        raise ValueError("malformed isolated worker result")
                    self._displayed = [unb64(item) for item in images]
                    return self._feedback({**rendered, "cell": index})
                if message.get("type") != "call":
                    raise ValueError("unknown isolated worker message")
                if calls == 256:
                    raise RuntimeError("cell exceeded 256 robot calls")
                self.worker.send(self._rpc(message))
        except (EOFError, OSError, TypeError, ValueError, RuntimeError) as exc:
            self.worker_failed = True
            self.worker.close()
            self.worker.start()
            self.worker_failed = False
            note = (
                f"Python worker stopped ({exc}). Each cell has 120 seconds and 256 robot calls. "
                "Python restarted. Earlier variables are gone. The robot stays where it is."
            )
            return self._feedback({"cell": index, "exception": note})


class RobotProxy:
    def __init__(self, request):
        self._request = request

    def __getattr__(self, name):
        if name in CONSTANTS:
            return CONSTANTS[name]
        if name not in MEMBERS:
            raise AttributeError(name)
        if isinstance(MEMBERS[name], property):
            return self._request(name)
        return lambda *args, **kwargs: self._request(name, *args, **kwargs)


def child():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with open("/dev/null", "wb") as sink:
        os.dup2(sink.fileno(), 2)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer

    def request(name, *args, **kwargs):
        write_message(
            stdout,
            {
                "type": "call",
                "method": name,
                "args": plain(args),
                "kwargs": plain(kwargs),
            },
        )
        reply = json.loads(stdin.readline(MAX_LINE + 1))
        if "episode_finished" in reply:
            raise EpisodeFinished(reply["episode_finished"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return decode(reply["value"])

    namespace = {
        "__builtins__": make_builtins(Path.cwd()),
        "robo": RobotProxy(request),
        "np": np,
        "numpy": np,
        "math": math,
        "time": time,
        "log": print,
    }
    write_message(stdout, {"type": "ready"})
    while line := stdin.readline(MAX_LINE + 1):
        message = json.loads(line)
        if message["type"] != "cell":
            raise ValueError("invalid cell message")
        result, images = execute_cell(namespace, message["code"], message["index"])
        write_message(stdout, {"type": "result", "result": result, "images": images})


def execute_cell(namespace, code, index):
    images = []
    output, errors = io.StringIO(), io.StringIO()
    result = {}
    started = time.monotonic()

    def display(item):
        if len(images) >= 8:
            raise ValueError("at most eight images may be displayed in one cell")
        images.append(b64(_to_png(item)))

    namespace["display"] = display
    signal.alarm(120)
    try:
        blocked = blocked_names(code)
        if blocked:
            raise ValueError(_blocked_message(blocked, "cell"))
        filename = f"<cell {index}>"
        tree = ast.parse(code, filename)
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            exec(compile(tree, filename, "exec"), namespace)  # noqa: S102 - runs inside Bubblewrap
            if tail is not None:
                value = eval(compile(ast.Expression(tail.value), filename, "eval"), namespace)
                if value is not None:
                    result["value"] = _trim(repr(value), 4000)
    except EpisodeFinished as exc:
        result["episode_finished"] = exc.reason
    except (Exception, SystemExit):  # noqa: BLE001 - return cell errors to the model
        result["exception"] = _trim(traceback.format_exc(), 4000)
    finally:
        signal.alarm(0)
    result.update(
        stdout=_trim(output.getvalue()),
        stderr=_trim(errors.getvalue()),
        elapsed_s=round(time.monotonic() - started, 2),
    )
    return result, images


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"] or Path.cwd() != Path("/workspace"):
        raise SystemExit("isolated worker must start in its private /workspace mount")
    child()
