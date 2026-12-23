"""Ingest Colab-generated E4B-IT anchor outputs into models/phase4/stage1/ with full Astra verification."""
import json, re
from pathlib import Path
from stage1_data import RAW, checksum
from stage1_generate import scan, sequence
from phase4_queue import load, write, now
from qualify_phase4 import digest
from score_gate import final_answer

TARGET = 500

def main():
    inp = RAW.parent / "colab_bundles" / "anchor_outputs.jsonl"
    pool = {t["id"]: t for t in load(RAW / "pool.json") if t["kind"] == "anchor"}
    b = (RAW / "blocklist.bin").read_bytes()
    refs = dict.fromkeys((b[i:i + 12] for i in range(0, len(b), 12)), "locked reference")

    journal = RAW / "attempts.jsonl"
    rows = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    used = {r["id"] for r in rows}
    accepted = sum(1 for r in rows if r["accepted"] and r["teacher"] == "it" and r["kind"] == "anchor")
    ready = RAW / "verified"
    ready.mkdir(exist_ok=True)

    added = 0
    with journal.open("a", buffering=1) as log:
        for line in inp.read_text().splitlines():
            if accepted >= TARGET:
                break
            r = json.loads(line)
            k = r["id"]
            if k in used or k not in pool:
                continue
            t = pool[k]
            row = dict(id=k, teacher="it", kind="anchor", accepted=False)
            try:
                answer = final_answer(r["answer"], r["finish"])
                if not answer.strip() or re.search(r"</?(think|analysis|reasoning)>", answer, re.I):
                    raise ValueError("No complete answer")
                user = t["prompt"]
                scan([user, answer], refs)
                messages = [dict(role="user", content=user), dict(role="assistant", content=answer)]
                seq = sequence(messages, [])
                obj = dict(id=k, origin=t["origin"], kind="anchor", teacher="it",
                           messages=messages, events=[], **seq)
            except ValueError as e:
                row["reason"] = str(e)[:100]
            else:
                path = ready / (digest(k) + ".json")
                write(path, obj)
                row.update(accepted=True, sha256=checksum(path),
                           tokens=len(obj["tokens"]), targets=sum(obj["mask"]))
                accepted += 1
                added += 1
            used.add(k)
            log.write(json.dumps(row) + "\n")
    print(now(), f"Ingested +{added} anchors -> total {accepted}/{TARGET}", flush=True)
    if accepted < TARGET:
        raise RuntimeError(f"Still short: {accepted}/{TARGET}")

if __name__ == "__main__":
    main()
