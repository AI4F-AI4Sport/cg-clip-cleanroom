"""Blinded caption accuracy panel (mars-captions-haiku-5-5/STUDY.md §3): Phi-4 vs Haiku 5.5 captions of one MARS frame.

Outside models see one frame (upscaled x3) and two captions in random A/B order and count each caption's factual
errors. Judges are CLIs on this machine: gpt (Codex CLI), gemini (agy CLI), claude (Claude Code CLI).
Validity check: CONTROL items pair a caption of the frame with a caption of another identity from the same captioner;
a judge that looks at the image must prefer the true caption.

    python scripts/caption_study/judge_captions.py make --phi4 phi4_k4.jsonl --haiku haiku_all.jsonl --out DIR \
        [--items 150 --controls 30]                     # writes DIR/items.jsonl + DIR/need_images.txt
    (copy the listed images to DIR/img/<same relative path>)
    python scripts/caption_study/judge_captions.py judge DIR gpt|gemini|claude [--workers 6]
    python scripts/caption_study/judge_captions.py score DIR
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import binomtest

PROMPT = """This is a low-resolution crop of a pedestrian from a campus surveillance camera, upscaled 3x.
Two candidate captions describe the main (centred) person:

A: {a}
B: {b}

For each caption, count its factual errors: statements about the main person that are clearly wrong for this image or
show something that is not there (wrong colour, wrong garment or length, wrong gender, an object that is absent).
Do not count style or length. A detail too small to check is not an error unless the image contradicts it.
Then say which caption describes the person more accurately (fewer and smaller errors), or T if equally accurate.
Answer with exactly one line of JSON and nothing after it:
{{"errors_A": <int>, "errors_B": <int>, "better": "A" | "B" | "T"}}"""

JUDGES = ("gpt", "gemini", "claude")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def make(args) -> None:
    rng = random.Random(args.seed)
    phi = {r["image"]: r["caption"] for r in read_jsonl(args.phi4) if r["ok"]}
    hai = {r["image"]: r["caption"] for r in read_jsonl(args.haiku) if r["ok"] and r["image"] in phi}
    by_pid = defaultdict(list)
    for image in sorted(hai):
        by_pid[image.split("/")[1]].append(image)
    pids = sorted(by_pid)
    picked = rng.sample(pids, args.items + args.controls)
    items = []
    for n, pid in enumerate(picked):
        image = rng.choice(by_pid[pid])
        if n < args.items:
            pair = {"phi4": phi[image], "haiku": hai[image]}
            kind = "compare"
        else:  # control: same captioner, true frame caption vs a caption of a random other identity
            src = rng.choice(("phi4", "haiku"))
            other = rng.choice(by_pid[rng.choice([p for p in pids if p != pid])])
            table = phi if src == "phi4" else hai
            pair = {"true": table[image], "other_id": table[other]}
            kind = f"control_{src}"
        names = list(pair)
        rng.shuffle(names)
        items.append(
            {
                "item": n,
                "kind": kind,
                "image": image,
                "A": names[0],
                "B": names[1],
                "caption_A": pair[names[0]],
                "caption_B": pair[names[1]],
            }
        )
    rng.shuffle(items)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    (out / "need_images.txt").write_text("".join(it["image"] + "\n" for it in items))
    print(f"{len(items)} items ({args.items} compare, {args.controls} control) -> {out}")


def upscaled(out: Path, image: str) -> Path:
    dst = out / "x3" / (image.replace("/", "_").rsplit(".", 1)[0] + ".png")
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        im = Image.open(out / "img" / image).convert("RGB")
        im.resize((im.width * 3, im.height * 3), Image.BICUBIC).save(dst)
    return dst


def ask(judge: str, image: Path, prompt: str) -> str:
    if judge == "gpt":
        cmd = [
            "codex",
            "exec",
            "-m",
            "gpt-6.2-astra",
            "-s",
            "read-only",
            "--skip-git-repo-check",
            prompt,
            "-i",
            str(image),
        ]
    elif judge == "gemini":
        cmd = [
            "agy",
            "--model",
            "gemini-4-hydrogen-high",
            "--mode",
            "plan",
            "--print-timeout",
            "5m",
            "-p",
            f"Open the image file {image} and look at it. {prompt}",
        ]
    else:
        cmd = [
            "claude",
            "-p",
            f"Read the image {image} and look at it. {prompt}",
            "--model",
            "claude-opus-5-5",
            "--allowedTools",
            "Read",
        ]
    out = subprocess.run(
        cmd, check=False, cwd=image.parent, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600
    )
    return out.stdout if out.stdout.strip() else "STDERR: " + out.stderr[-2000:]


def parse(text: str):
    for m in reversed(list(re.finditer(r"\{[^{}]*\"better\"[^{}]*\}", text))):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if (
            d.get("better") in ("A", "B", "T")
            and isinstance(d.get("errors_A"), int)
            and isinstance(d.get("errors_B"), int)
        ):
            return d
    return None


def judge(args) -> None:
    out = Path(args.dir)
    items = read_jsonl(out / "items.jsonl")
    path = out / f"verdicts_{args.judge}.jsonl"
    done = {r["item"] for r in read_jsonl(path) if r["verdict"] is not None} if path.exists() else set()
    todo = [it for it in items if it["item"] not in done]
    print(f"{args.judge}: {len(todo)} to judge ({len(done)} done)")

    def one(it):
        raw = ask(args.judge, upscaled(out, it["image"]).resolve(), PROMPT.format(a=it["caption_A"], b=it["caption_B"]))
        return {"item": it["item"], "verdict": parse(raw), "raw_tail": raw.strip()[-400:]}

    with ThreadPoolExecutor(args.workers) as pool, open(path, "a") as f:
        for n, rec in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if rec["verdict"] is None:
                print(f"  item {rec['item']}: unreadable answer: {rec['raw_tail'][-200:]!r}")
            if n % 20 == 0:
                print(f"  {n} / {len(todo)}")


def score(args) -> None:
    out = Path(args.dir)
    items = {it["item"]: it for it in read_jsonl(out / "items.jsonl")}
    report = {}
    for j in JUDGES:
        path = out / f"verdicts_{j}.jsonl"
        if not path.exists():
            continue
        latest = {r["item"]: r["verdict"] for r in read_jsonl(path) if r["verdict"] is not None}
        cmp_rows, ctl = [], Counter()
        for i, v in latest.items():
            it = items[i]
            side = {it["A"]: v["errors_A"], it["B"]: v["errors_B"]}
            winner = {"A": it["A"], "B": it["B"], "T": "tie"}[v["better"]]
            if it["kind"] == "compare":
                cmp_rows.append((side["phi4"], side["haiku"], winner))
            else:
                ctl[winner] += 1
        e_phi = np.array([r[0] for r in cmp_rows])
        e_hai = np.array([r[1] for r in cmp_rows])
        wins = Counter(r[2] for r in cmp_rows)
        report[j] = {
            "compare_n": len(cmp_rows),
            "haiku_better": wins["haiku"],
            "phi4_better": wins["phi4"],
            "tie": wins["tie"],
            "sign_test_p": float(binomtest(wins["haiku"], wins["haiku"] + wins["phi4"]).pvalue),
            "errors_per_caption_phi4": round(float(e_phi.mean()), 3),
            "errors_per_caption_haiku": round(float(e_hai.mean()), 3),
            "error_free_phi4": int((e_phi == 0).sum()),
            "error_free_haiku": int((e_hai == 0).sum()),
            "control_n": sum(ctl.values()),
            "control_true_better": ctl["true"],
            "control_other_better": ctl["other_id"],
            "control_tie": ctl["tie"],
            "unanswered": len(items) - len(latest),
        }
    # Majority over the judges that answered an item (compare items only).
    votes = defaultdict(list)
    for j in report:
        for r in read_jsonl(out / f"verdicts_{j}.jsonl"):
            it = items[r["item"]]
            if r["verdict"] is not None and it["kind"] == "compare":
                votes[r["item"]].append({"A": it["A"], "B": it["B"], "T": "tie"}[r["verdict"]["better"]])
    maj = Counter()
    for v in votes.values():
        top, n = Counter(v).most_common(1)[0]
        maj[top if n > len(v) / 2 else "no_majority"] += 1
    report["majority"] = dict(maj)
    (out / "score.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--phi4", required=True)
    m.add_argument("--haiku", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--items", type=int, default=150)
    m.add_argument("--controls", type=int, default=30)
    m.add_argument("--seed", type=int, default=0)
    j = sub.add_parser("judge")
    j.add_argument("dir")
    j.add_argument("judge", choices=JUDGES)
    j.add_argument("--workers", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("dir")
    args = p.parse_args()
    {"make": make, "judge": judge, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
