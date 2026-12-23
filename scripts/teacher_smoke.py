"""Offline, sequential teacher checks. Never execute model-supplied calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request, error


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase4/prechecks"
MLX = "/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
HOST = "127.0.0.1"
HTTP = request.build_opener(request.ProxyHandler({}))
TOOL = {"type": "function", "function": {
    "name": "lookup_bin", "description": "Find the label for a bin number.",
    "parameters": {"type": "object", "properties": {"number": {"type": "integer"}},
                   "required": ["number"], "additionalProperties": False}}}


def verify_files(teacher):
    manifest = json.loads((OUT / "teacher_files.json").read_text())[teacher]
    location = ROOT / manifest["path"]
    for name, expected in manifest["files"].items():
        path = location / name if location.is_dir() else location
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected["sha256"] or path.stat().st_size != expected["size"]:
            raise ValueError(f"File integrity check failed for {name}")
    print("Verified", teacher, flush=True)


def start_args(teacher, port):
    common = ["--host", HOST, "--port", str(port)]
    if teacher == "cascade":
        settings = {"enable_thinking": True, "truncate_history_thinking": True}
        return [sys.executable, "-B", "-m", "mlx_lm", "server", "--model",
                "models/teachers/Nemotron-Cascade", *common, "--allowed-origins",
                f"http://{HOST}:{port}", "--decode-concurrency", "1",
                "--prompt-concurrency", "1", "--chat-template-args", json.dumps(settings)]
    return ["models/runtime/llama-b13494/llama-server", "--model",
            "models/teachers/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf", *common,
            "--offline", "--no-webui", "--no-mmproj", "--ctx-size", "8192",
            "--parallel", "1", "--n-gpu-layers", "99", "--jinja",
            "--chat-template-kwargs", json.dumps({"reasoning_effort": "high"})]


def check(url, teacher, effort):
    rows = []
    def chat(name, messages, tools=False):
        body = dict(model="default_model", temperature=0.0, max_tokens=512, messages=messages)
        if tools:
            body["tools"] = [TOOL]
        if teacher == "muse":
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        req = request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
        begin = time.monotonic()
        with HTTP.open(req, timeout=180) as resp:
            result = json.load(resp)
        seconds = time.monotonic() - begin
        choice = result["choices"][0]
        msg = choice["message"]
        usage = result["usage"]
        row = dict(test=name, effort=effort, seconds=round(seconds, 3),
                   input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                   reasoning_present=bool(msg.get("reasoning_content") or msg.get("reasoning")),
                   finish=choice["finish_reason"], passed=False)
        rows.append(row)
        return msg, row

    msg, row = chat("arithmetic", [{"role": "user", "content":
        "What is 17 times 23 plus 8? Reply with only the integer."}])
    row["passed"] = (msg.get("content") or "").strip() == "399" and not msg.get("tool_calls")
    print(row, flush=True)
    history = [{"role": "user", "content":
        "Use lookup_bin once to find the label of bin 47. After the tool returns, reply with just the label."}]
    msg, row = chat("call", history, True)
    calls = msg.get("tool_calls") or []
    if len(calls) == 1 and calls[0].get("type") == "function" and calls[0].get("id"):
        fn = calls[0]["function"]
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        row["passed"] = (fn["name"] == "lookup_bin" and args == {"number": 47}
                         and type(args["number"]) is int)
    print(row, flush=True)
    if row["passed"]:
        history.extend([{"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls},
                        {"role": "tool", "name": "lookup_bin", "tool_call_id": calls[0]["id"],
                         "content": '{"label":"COBALT-92"}'}])
        msg, row = chat("result", history, True)
        row["passed"] = (msg.get("content") or "").strip() == "COBALT-92" and not msg.get("tool_calls")
        print(row, flush=True)
    return rows


def run(teacher):
    OUT.mkdir(parents=True, exist_ok=True)
    verify_files(teacher)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if teacher == "cascade":
        env["PYTHONPATH"] = MLX
    args = start_args(teacher, port)
    print("Loading", teacher, flush=True)
    start = time.monotonic()
    with (ROOT / f"models/runtime/{teacher}_smoke.log").open("w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, env=env, cwd=ROOT)
        try:
            while proc.poll() is None and time.monotonic() - start < 180:
                try:
                    with HTTP.open(url + "/v1/models", timeout=2) as r:
                        if json.load(r).get("data"):
                            break
                except (error.URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Server not ready. See {log.name}")
            ready = time.monotonic() - start
            rows = []
            for effort in (["high", "xhigh"] if teacher == "muse" else ["thinking"]):
                rows.extend(check(url, teacher, effort))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    passed = all(r["passed"] and r["finish"] != "length" for r in rows)
    data = dict(teacher=teacher, server_ready_seconds=round(ready, 3), max_tokens=512,
                temperature=0, checks=rows, passed=passed)
    (OUT / f"{teacher}_smoke.json").write_text(json.dumps(data, indent=2) + "\n")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher", choices=["muse", "cascade"])
    sys.exit(0 if run(parser.parse_args().teacher) else 1)
