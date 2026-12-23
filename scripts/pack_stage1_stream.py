"""Pack locked 2,500-item Stage 1 stream into a compact JSONL file for Colab GPU training."""
import gzip, json
from pathlib import Path
from stage1_data import RAW, REPORT, checksum
from phase4_queue import load
from qualify_phase4 import digest

def main():
    manifest = load(REPORT)
    assert manifest["status"] == "locked", f"Manifest not locked: {manifest.get('status')}"
    stream = load(RAW / "stream.json")
    assert len(stream) == 2500 and checksum(RAW / "stream.json") == manifest["stream_sha256"]
    out = RAW.parent / "colab_bundles" / "train_stream.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tot_tok = 0
    loss_tok = 0
    with gzip.open(out, "wt") as f:
        for r in stream:
            p = RAW / "verified" / (digest(r["id"]) + ".json")
            assert checksum(p) == r["sha256"]
            sample = load(p)
            assert len(sample["tokens"]) == len(sample["mask"]) == r["tokens"] <= 2048
            assert sum(sample["mask"]) == r["targets"] > 0
            tot_tok += r["tokens"]
            loss_tok += r["targets"]
            f.write(json.dumps({"id": r["id"], "tokens": sample["tokens"], "mask": sample["mask"]}) + "\n")
    print(
        f"Packed {len(stream)} locked samples -> {out.name} ({out.stat().st_size/1e6:.2f} MB) | "
        f"total_tokens={tot_tok:,} (avg={tot_tok/len(stream):.0f}) | loss_tokens={loss_tok:,} (avg={loss_tok/len(stream):.0f})"
    )

if __name__ == "__main__":
    main()
