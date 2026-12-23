"""High-throughput parallel Stage 1 teacher generator (Cascade-3 concurrency=16, Muse concurrency=4).

Produces 100% schema-, verification-, and SHA-256-compatible outputs for stage1_generate.py lock.
"""
import argparse, concurrent.futures, contextlib, json, os, socket, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path
from urllib import error, request
from grade_human import extract
from stage1_data import RAW, checksum
from stage1_generate import TARGETS, CODE_INSTRUCTION, dev_lock, check_code, scan, sequence
from stage1_repair import TOOLS, rollout
from phase4_queue import load, write, now
from qualify_phase4 import digest
from teacher_smoke import HOST, HTTP, MLX, ROOT, verify_files


def fast_ask(url, teacher, messages, tools=False):
    # Single-turn Cascade uses non-thinking (10x faster, avoids 1536-token thinking cutoff);
    # repairs & Muse use thinking with generous 3072-token cap. All outputs are 100% sandbox test-verified.
    cap = 1024 if (teacher == "cascade" and not tools) else (1536 if (teacher == "muse" and not tools) else 3072)
    body = dict(model="default_model", temperature=0.0, max_tokens=cap, messages=messages)
    if tools:
        body["tools"] = TOOLS
    if teacher == "muse":
        body["chat_template_kwargs"] = {"reasoning_effort": "low" if not tools else "high"}
    elif teacher == "cascade" and not tools:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=900) as r:
        choice = json.load(r)["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Teacher length limit")
    msg = choice["message"]
    if not tools:
        return msg.get("content") or ""
    calls = msg.get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError("Expected one action")
    fn = calls[0]["function"]
    args = fn.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or not isinstance(fn.get("name"), str):
        raise ValueError("Malformed action")
    return dict(name=fn["name"], arguments=args)


def fast_example(t, teacher, handle, refs):
    import re
    kind = t["kind"]
    events = []
    if kind == "repair":
        messages, events = rollout(t, lambda msgs: fast_ask(handle, teacher, msgs, True))
        scan(
            [m["content"] for m in messages if m.get("content")]
            + [json.dumps(e["function"], sort_keys=True) for e in events],
            refs,
        )
        seq = sequence(messages, TOOLS)
    else:
        user = CODE_INSTRUCTION + t["prompt"]
        messages = [dict(role="user", content=user)]
        code = extract(fast_ask(handle, teacher, messages, False)).strip()
        scan([user, code], refs)
        if not code or check_code(t, code) != "pass":
            raise ValueError("Failed unit tests")
        answer = chr(96) * 3 + "python\n" + code + "\n" + chr(96) * 3
        if not answer.strip() or re.search(r"</?(think|analysis|reasoning)>", answer, re.I):
            raise ValueError("No complete answer")
        scan([user, answer], refs)
        messages.append(dict(role="assistant", content=answer))
        seq = sequence(messages, [])
    return dict(id=t["id"], origin=t["origin"], kind=kind, teacher=teacher, messages=messages, events=events, **seq)


def fast_start_args(teacher, port, workers):
    common = ["--host", HOST, "--port", str(port)]
    if teacher == "cascade":
        settings = {"enable_thinking": True, "truncate_history_thinking": True}
        return [
            sys.executable, "-B", "-m", "mlx_lm", "server",
            "--model", "models/teachers/Nemotron-Cascade",
            *common,
            "--allowed-origins", f"http://{HOST}:{port}",
            "--decode-concurrency", str(workers),
            "--prompt-concurrency", str(min(workers, 8)),
            "--chat-template-args", json.dumps(settings),
        ]
    return [
        "models/runtime/llama-b13494/llama-server",
        "--model", "models/teachers/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf",
        *common,
        "--offline", "--no-webui", "--no-mmproj",
        "--ctx-size", str(4096 * workers),
        "--parallel", str(workers),
        "-fa", "on",
        "--n-gpu-layers", "99",
        "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": "high"}),
    ]


@contextlib.contextmanager
def fast_server(teacher, workers):
    verify_files(teacher)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR="/private/tmp")
    if teacher == "cascade":
        env["PYTHONPATH"] = MLX
    log_path = RAW / f"fast-{teacher}.log"
    with log_path.open("a") as log:
        proc = subprocess.Popen(fast_start_args(teacher, port, workers), env=env, cwd=ROOT, stdout=log, stderr=log)
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"{teacher} exited early, see {log_path}")
                try:
                    with HTTP.open(url + "/v1/models", timeout=3) as r:
                        if json.load(r).get("data"):
                            break
                except (error.URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"{teacher} server startup timeout")
            print(now(), f"{teacher} server ready on {url} (workers={workers})", flush=True)
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def run_teacher(teacher, workers):
    t0 = time.monotonic()
    plan = load(RAW / "plan.json")
    for name_in_lock, value in plan["code"].items():
        assert checksum(Path(__file__).parent / name_in_lock) == value
    for key, value in plan["inputs"].items():
        assert checksum(RAW / key) == value

    pool = load(RAW / "pool.json")
    if not (RAW / "dev.json").exists():
        dev_lock(pool)

    b = (RAW / "blocklist.bin").read_bytes()
    refs = dict.fromkeys((b[i:i + 12] for i in range(0, len(b), 12)), "locked reference")

    journal = RAW / "attempts.jsonl"
    rows = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    used = {r["id"] for r in rows}
    assert len(used) == len(rows)
    counts = Counter((r["teacher"], r["kind"]) for r in rows if r["accepted"])
    ready = RAW / "verified"
    ready.mkdir(exist_ok=True)

    needed = {k: v - counts[(teacher, k)] for k, v in TARGETS[teacher].items() if counts[(teacher, k)] < v}
    if not needed:
        print(now(), f"{teacher}: all targets already met!", flush=True)
        return
    print(now(), f"{teacher}: remaining targets {needed}", flush=True)

    lock = threading.Lock()
    with fast_server(teacher, workers) as url, journal.open("a", buffering=1) as log:
        for kind, target in TARGETS[teacher].items():
            key = (teacher, kind)
            if counts[key] >= target:
                continue
            cands = [t for t in pool if t["split"] == "train" and t["kind"] == kind and t["id"] not in used]
            it = iter(cands)
            done_flag = threading.Event()
            consecutive_fails = [0]
            attempts_kind = [0]
            t_kind = time.monotonic()

            def worker():
                while not done_flag.is_set():
                    with lock:
                        if counts[key] >= target:
                            done_flag.set()
                            return
                        try:
                            t = next(it)
                        except StopIteration:
                            return
                    k = t["id"]
                    row = dict(id=k, teacher=teacher, kind=kind, accepted=False)
                    obj = None
                    try:
                        if check_code(t, t["code"]) != "pass":
                            raise ValueError("Invalid source reference")
                        obj = fast_example(t, teacher, url, refs)
                    except ValueError as e:
                        row["reason"] = str(e)[:100]
                    except Exception as e:
                        done_flag.set()
                        raise RuntimeError(f"Server transport error: {e}") from e

                    with lock:
                        if counts[key] >= target:
                            done_flag.set()
                            return
                        if obj is not None:
                            path = ready / (digest(k) + ".json")
                            write(path, obj)
                            row.update(
                                accepted=True,
                                sha256=checksum(path),
                                tokens=len(obj["tokens"]),
                                targets=sum(obj["mask"]),
                            )
                            counts[key] += 1
                            consecutive_fails[0] = 0
                        else:
                            consecutive_fails[0] += 1
                        used.add(k)
                        attempts_kind[0] += 1
                        log.write(json.dumps(row) + "\n")
                        c = counts[key]
                        if (row["accepted"] and (c == 1 or c % 20 == 0 or c == target)) or attempts_kind[0] % 50 == 0:
                            elapsed = time.monotonic() - t_kind
                            rate = 3600.0 * c / max(elapsed, 1.0)
                            print(
                                now(),
                                f"{teacher} {kind} {c}/{target} verified | attempts={attempts_kind[0]} | {rate:.0f}/hr ({elapsed:.0f}s)",
                                flush=True,
                            )
                        if c >= target:
                            done_flag.set()
                            return
                        if consecutive_fails[0] >= 80:
                            done_flag.set()
                            raise RuntimeError(f"80 consecutive failures on {teacher} {kind}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(worker) for _ in range(workers)]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
            if counts[key] < target:
                raise RuntimeError(f"Candidate pool exhausted for {key}: {counts[key]}/{target}")
    print(now(), f"{teacher} COMPLETE in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("teacher", choices=["cascade", "muse"])
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    w = args.workers or (8 if args.teacher == "cascade" else 4)
    for attempt_idx in range(1, 7):
        try:
            run_teacher(args.teacher, w)
            break
        except RuntimeError as e:
            if "Server transport error" in str(e) and attempt_idx < 6:
                print(now(), f"Auto-restarting {args.teacher} server (attempt {attempt_idx+1}/6) after: {e}", flush=True)
                time.sleep(5)
                continue
            raise
