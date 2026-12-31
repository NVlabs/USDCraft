#!/usr/bin/env python3
"""Run one RoboTwin episode through an OpenAI-compatible vision and tool-calling API.

PyRUA-Lean provides the robot interface, simulator and prompt. Model-generated
Python runs in an isolated Bubblewrap worker.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

REPLIES, PYTHON_CALLS, MOTIONS, HOURS = 100, 200, 240, 5
LIMITS = f"""# Replies

You have {REPLIES} replies for the whole episode, whatever a reply contains, and `replies_left` in every result counts them down. At 0 the episode is over without your `finish`. \
The episode also ends after {PYTHON_CALLS} `python` calls, after {MOTIONS} motion calls (`move_to`, `set_gripper` and `home` together) or after {HOURS} hours. \
Plan with these numbers, and call `finish` while you still can."""
WAITS = (5, 20, 60, 120)  # seconds before a request is repeated


# Convert PyRUA-Lean tags to OpenAI tool messages.

CALL = re.compile(r"<tool_call>\s*(?:<function=[^>\s]+>.*?</function>|\{.*?\})\s*</tool_call>", re.DOTALL)


def results(content):
    """The parts of every <tool_response> block of one user message."""
    from pyrualean.qwen_layout import TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN

    parts = [{"type": "text", "text": content}] if isinstance(content, str) else [dict(p) for p in content]
    parts[0]["text"] = parts[0]["text"].removeprefix(TOOL_RESPONSE_OPEN)
    parts[-1]["text"] = parts[-1]["text"].removesuffix(TOOL_RESPONSE_CLOSE)
    out = [[]]
    for part in parts:
        if part["type"] != "text":
            out[-1].append(part)
            continue
        for i, text in enumerate(part["text"].split(TOOL_RESPONSE_CLOSE + "\n" + TOOL_RESPONSE_OPEN)):
            if i:
                out.append([])
            if text:
                out[-1].append({"type": "text", "text": text})
    return [block or [{"type": "text", "text": ""}] for block in out]


def native(messages):
    from pyrualean.qwen_layout import parse_tool_calls

    out, waiting = [], []
    for n, message in enumerate(messages):
        content = message.get("content")
        if message["role"] == "assistant":
            calls = parse_tool_calls(content or "")
            waiting = [f"call_{n}_{i}" for i in range(len(calls))]
            if calls:
                first = CALL.search(content)
                message = dict(
                    message,
                    content=content[: first.start()].rstrip() if first else "",
                    tool_calls=[
                        {"id": k, "type": "function", "function": c["function"]}
                        for k, c in zip(waiting, calls)
                    ],
                )
            out.append(message)
        elif n == 0 or message["role"] != "user":
            out.append(message)
        else:
            blocks = results(content)
            if waiting and len(blocks) == len(waiting):
                out += [{"role": "tool", "tool_call_id": k, "content": b} for k, b in zip(waiting, blocks)]
            else:
                out += [{"role": "user", "content": b} for b in blocks]
            waiting = []
    return out


# Recover tool calls from partially formatted replies.

NEEDS = {"python": "code", "finish": "status"}
MARK = re.compile(r"<(?:tool_call|call)>|<function[= ]|<parameter[= ]")
FUNCTION = re.compile(r"""<function(?:=|\s+name=)["']?(python|finish)["']?\s*>""")
NEXT = re.compile(r"</function>|<(?:tool_call|call)>|<function[= ]")
PARAMETER = re.compile(r"""<parameter(?:=|\s+name=)["']?(\w+)["']?[^>]*>\n?(.*?)\n?</parameter>""", re.DOTALL)


def complete(name, arguments):
    value = arguments.get(NEEDS.get(name)) if isinstance(arguments, dict) else None
    if not isinstance(value, str) or not value.strip():
        return False
    if name == "python":
        try:
            compile(value, "reply", "exec")
        except (SyntaxError, ValueError):
            return False
    return True


def structured(call):
    try:
        return complete(call["function"]["name"], json.loads(call["function"]["arguments"]))
    except (KeyError, TypeError, ValueError):
        return False


def read(message, reason):
    """The reply with a call that PyRUA-Lean can run, if there is one."""
    from pyrualean.qwen_layout import parse_tool_calls

    text = message.get("content") or ""
    if reason == "length":  # cut off: never run a part of it
        return {
            "role": "assistant",
            "content": text.split("<tool_call>")[0].rstrip() or "(no answer before the token limit)",
        }
    if parse_tool_calls(text):
        return message
    if message.get("tool_calls"):
        call = next(filter(structured, message["tool_calls"]), None)
        return (
            dict(message, content=text.split("<tool_call>")[0].rstrip(), tool_calls=[call])
            if call
            else message
        )
    mark = MARK.search(text)
    if not mark:
        return message
    body = text[mark.start() :]
    function = FUNCTION.search(body)
    if function:
        name, body = function[1], NEXT.split(body[function.end() :])[0]
    elif re.search(r"<function[= ]", body):
        return message  # a tool that does not exist
    else:
        name = None
    arguments = dict(reversed(PARAMETER.findall(body)))  # Keep the first occurrence of each parameter.
    name = name or next((n for n, need in NEEDS.items() if need in arguments), None)
    if not complete(name, arguments):
        return message
    call = {
        "id": "call_read",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }
    return dict(message, content=text[: mark.start()].rstrip(), tool_calls=[call])


class Api:
    def __init__(self, key, extra, log):
        import httpx

        self.client, self.headers = (
            httpx.Client(trust_env=False),
            {"Authorization": f"Bearer {key}"} if key else {},
        )
        self.extra, self.log, self.replies = extra, log, 0

    def __call__(self, url, body, timeout):
        import httpx

        body = {
            k: body[k]
            for k in ("model", "messages", "tools", "temperature", "top_p", "top_k", "max_tokens")
            if k in body
        }
        body.update(self.extra, messages=native(body["messages"]))
        for wait in (*WAITS, None):
            began = time.time()
            try:
                answer = self.client.post(url, json=body, headers=self.headers, timeout=timeout)
                code, data = (
                    answer.status_code,
                    answer.json() if answer.status_code == 200 else answer.text[:1000],
                )
            except (httpx.HTTPError, ValueError) as error:
                code, data = 0, repr(error)
            ok = code == 200 and bool(data.get("choices"))
            if ok:
                self.replies += 1
            with open(self.log, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "reply": self.replies,
                            "status": code,
                            "seconds": round(time.time() - began, 1),
                            "usage": data.get("usage") if ok else None,
                            "error": None if ok else str(data)[:1000],
                        }
                    )
                    + "\n"
                )
            if ok:
                choice = data["choices"][0]
                print(f"reply {self.replies}: {time.time() - began:.0f} s", flush=True)
                return 200, dict(
                    data, choices=[dict(choice, message=read(choice["message"], choice.get("finish_reason")))]
                )
            if wait is None or 400 <= code < 500 and code not in (408, 429):
                return code or 503, data
            time.sleep(wait)


class Limited:
    """Stop the episode when the robot reaches its motion budget."""

    def __init__(self, backend):
        self.backend, self.motions = backend, 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def execute_tool(self, name, arguments):
        from pyrualean._backend import EpisodeFinished
        from pyrualean.robotwin_xpl import RobotwinXplRobot

        if self.motions >= MOTIONS:
            raise EpisodeFinished("truncated")
        self.motions += name in RobotwinXplRobot.STATEFUL_TOOLS
        return self.backend.execute_tool(name, arguments)

    def episode_over(self):
        return self.motions >= MOTIONS or self.backend.episode_over()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="click_bell", help="name of a RoboTwin task")
    parser.add_argument(
        "--seed",
        type=int,
        default=100006,
        help="RoboTwin scene seed (default: 100006), independent of model sampling",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible API; the key is read from OPENAI_API_KEY",
    )
    parser.add_argument("--model", default="deepseek-v4.1-flash-1214-keep128")
    parser.add_argument(
        "--extra",
        type=json.loads,
        default={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}},
        help="JSON that is added to every request; the default asks serve.py for low reasoning effort",
    )
    parser.add_argument("--gpu", type=int, default=0, help="Simulator GPU index (default: 0)")
    parser.add_argument(
        "--sam3",
        default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT", "127.0.0.1:8455"),
        help="address of the SAM3 service",
    )
    parser.add_argument("--out", type=Path, help="new folder for the records, default runs/TASK-SEED-TIME")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be a nonnegative GPU index")
    if not isinstance(args.extra, dict):
        parser.error("--extra must be a JSON object")
    try:
        from pyrualean import harness, play
        from pyrualean.hosts import xpolicylab_robotwin as host
        from worker import IsolatedArmToolkit, Worker
    except ModuleNotFoundError as error:
        parser.error(f"{error}. In harness/, run ./setup.sh and source env/pyrua-robotwin.env.")

    out = (args.out or Path("runs") / f"{args.task}-{args.seed}-{time.strftime('%m%d-%H%M%S')}").resolve()
    out.mkdir(parents=True)
    api = Api(
        os.environ.pop("OPENAI_API_KEY", None), args.extra, out / "api.jsonl"
    )  # Remove the key from the environment before executing generated code.

    class Toolkit(IsolatedArmToolkit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, worker=worker, **kwargs)

        def _feedback(self, extra):
            return super()._feedback(dict(extra, replies_left=REPLIES - api.replies))

    make_backend, build_prompt = host.make_backend, play.build_prompt
    host.make_backend = lambda toolkit: Limited(make_backend(toolkit))
    play.ArmToolkit = Toolkit
    play.SANDBOX_DESCRIPTION = "Bubblewrap worker with JSON robot calls"
    play.build_prompt = lambda *a, **k: build_prompt(*a, **k).rstrip() + "\n\n" + LIMITS + "\n"
    harness.judging_lines = lambda *a, **k: [
        harness.CODER_SIM_FINISH_LINE
    ]  # Keep simulator success criteria out of the prompt.

    worker_python = Path(__file__).resolve().parent / "env/worker/bin/python"
    with Worker(worker_python, out / "worker.log") as worker:
        result = play.play_episode(
            host.Cell(suite="demo_randomized", task=args.task, seed=args.seed, cuda_device=args.gpu),
            out,
            model=args.model,
            base_url=args.url,
            robot="robotwin_xpl",
            max_turns=PYTHON_CALLS,
            budget_s=HOURS * 3600,
            max_attempts=1,
            boot_options={"sam3_endpoint": args.sam3, "camera_type": "D435"},
            openai_options=dict(
                play.EVAL_OPENAI_OPTIONS,
                thinking=True,
                retries=0,
                max_replies=REPLIES,
                max_tokens=16384,
                transport=api,
            ),
        )
    ending, error = (
        result.get("ending") or {},
        result.get("error") or (result.get("generation") or {}).get("errors"),
    )
    print(
        json.dumps(
            {
                "instruction": result["task_language"],
                "solved": ending.get("solved_within_budget"),
                "solved_at_end": ending.get("solved_at_end"),
                "finish": (result.get("finish") or {}).get("status"),
                "replies": api.replies,
                "error": error or None,
                "records": str(out),
            },
            indent=1,
        )
    )
    raise SystemExit(bool(error))


if __name__ == "__main__":
    main()
