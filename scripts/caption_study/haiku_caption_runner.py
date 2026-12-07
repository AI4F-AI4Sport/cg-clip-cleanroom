"""MARS bbox_train full captioning queue: Haiku 5.5 workers via headless `claude -p`, resumable, limit-aware.

Produced the released MARS captions (mars-captions-haiku-5-5/STUDY.md) on 2026-10-10 with --workers 24 --batch 24;
the raw output was then cleaned by clean_haiku_captions.py.

    python scripts/caption_study/haiku_caption_runner.py --root MARS_ROOT --out OUT_DIR [--workers 24]

One job = up to --batch consecutive frames of one tracklet, sent as base64 images in ONE user turn (no tools).
Output: captions.jsonl in the cgclip captions format; "image" is relative to the MARS root, which is
how build_text_memory maps captions to labels, so pid/label/tid here are informational.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from cgclip.captions.postprocess import clean_caption

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_ID = "haiku-ped-v2"
MAX_WORDS = 50  # CLIP context is 77 tokens incl. " The person's ID is N." suffix
MAX_ATTEMPTS = 4

SYSTEM_PROMPT = """You write appearance captions for a person re-identification dataset (MARS: low-resolution \
pedestrian crops from campus surveillance cameras). Each caption is later encoded by CLIP to tell people apart, \
so it must describe the person's appearance precisely and only what is visible."""

INSTRUCTIONS = """The images above are consecutive frames of ONE tracklet (the same person, same camera).
Write one caption per image about the main (centred) person only.

Cover, when visible: gender; hair (length, colour, style) or headwear; upper-body garment (type, sleeve length, \
colour, pattern or logo); lower-body garment (type, length, colour); shoes (type, colour); belongings and \
accessories (backpack, shoulder bag, handbag, umbrella, glasses, items carried, bicycle). Do not mention the \
viewing direction (front/back/side), the walking motion or the pose.

Rules:
- One or two plain sentences, 15-45 words, in this style: "A man is wearing a white short-sleeved T-shirt and \
black long pants. His shoes are gray and he has short hair." Do not copy this example.
- Describe what this frame shows. Keep stable attributes (gender, clothing colours) consistent across frames \
unless a frame clearly shows otherwise. Leave out anything you cannot see clearly; never guess text, numbers or \
brands.
- No background, no camera, no image quality remarks, no hedging words like "appears" or "possibly".
- If a frame shows no usable person (blank, mostly cut off), still describe whatever part of the person is visible.

Output exactly {n} lines, one per image, each a JSON object: {{"i": <image number>, "caption": "<caption>"}}. \
Nothing else."""

OBJ_RE = re.compile(r"\{[^{}]*\}")  # captions never contain braces; tolerates arrays, fences, one-line output


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)


# ----------------------------------------------------------------------------------------------- jobs


def build_jobs(root: str, batch: int) -> list[dict]:
    train = os.path.join(root, "bbox_train")
    tracklets: dict[str, list[str]] = {}
    for pid in sorted(os.listdir(train)):
        d = os.path.join(train, pid)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".jpg"):
                tracklets.setdefault(name[:11], []).append(f"bbox_train/{pid}/{name}")
    jobs = []
    for key in sorted(tracklets):
        frames = tracklets[key]
        n_chunks = -(-len(frames) // batch)
        size = -(-len(frames) // n_chunks)  # balanced chunks, all <= batch
        for c in range(n_chunks):
            jobs.append({"job": f"{key}_{c:03d}", "images": frames[c * size : (c + 1) * size]})
    return jobs


# ----------------------------------------------------------------------------------------------- worker


class LimitHit(Exception):
    def __init__(self, text: str, resume_at: float | None):
        super().__init__(text)
        self.resume_at = resume_at


def _resume_at(text: str) -> float | None:
    m = re.search(r"\|(\d{10})\b", text)  # "Claude AI usage limit reached|1760112000"
    return float(m.group(1)) if m else None


def call_haiku(root: str, images: list[str], args) -> tuple[dict[int, str], dict]:
    content = []
    for i, rel in enumerate(images, 1):
        with open(os.path.join(root, rel), "rb") as f:
            data = base64.b64encode(f.read()).decode()
        content.append({"type": "text", "text": f"Image {i}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    content.append({"type": "text", "text": INSTRUCTIONS.format(n=len(images))})
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    cmd = [
        args.claude,
        "-p",
        "--model",
        args.model,
        "--effort",
        args.effort,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--system-prompt",
        SYSTEM_PROMPT,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
    ]
    p = subprocess.run(
        cmd,
        input=msg + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=args.call_timeout,
        cwd=HERE,
    )
    result = None
    for line in p.stdout.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") == "result":
            result = d
    if result is None:
        raise RuntimeError(f"no result (rc={p.returncode}): {p.stderr.strip()[:300]} {p.stdout.strip()[-300:]}")
    text = str(result.get("result") or "")
    if result.get("is_error") or result.get("subtype") != "success":
        low = text.lower()
        status = result.get("api_error_status")
        if status == 429 or "limit" in low or "quota" in low:
            raise LimitHit(text[:300], _resume_at(text))
        raise RuntimeError(f"error result status={status} subtype={result.get('subtype')}: {text[:300]}")
    caps: dict[int, str] = {}
    for obj in OBJ_RE.findall(text):
        try:
            d = json.loads(obj)
            caps[int(d["i"])] = str(d["caption"])
        except (ValueError, KeyError, TypeError):
            continue
    if len(caps) < len(images):
        log(f"parsed {len(caps)}/{len(images)} captions; raw output head: {text[:300]!r}")
    u = result.get("usage") or {}
    usage = {
        "in": int(u.get("input_tokens") or 0)
        + int(u.get("cache_creation_input_tokens") or 0)
        + int(u.get("cache_read_input_tokens") or 0),
        "out": int(u.get("output_tokens") or 0),
        "cost": float(result.get("total_cost_usd") or 0.0),
    }
    return caps, usage


# ----------------------------------------------------------------------------------------------- runner


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = args.root
        self.out = args.out
        os.makedirs(self.out, exist_ok=True)
        self.captions_path = os.path.join(self.out, "captions.jsonl")
        self.progress_path = os.path.join(self.out, "progress.json")
        self.lock = threading.Lock()
        self.go = threading.Event()
        self.go.set()
        self.pause_until = 0.0
        self.limit_streak = 0
        self.stats = {
            "calls": 0,
            "calls_failed": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd_list": 0.0,
            "images_ok": 0,
            "images_failed": 0,
            "limit_hits": 0,
            "last_error": None,
        }
        self.recent = deque()  # (t, n_images_ok) for rate
        self.started = time.time()

    # -- persistence
    def load_done(self) -> set[str]:
        """Images with an ok row. Failed rows are retried on every restart (their later ok row wins)."""

        done = set()
        if os.path.exists(self.captions_path):
            with open(self.captions_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue  # torn last line after a crash
                    if d.get("ok"):
                        done.add(d["image"])
        return done

    def write_rows(self, rows: list[dict]) -> None:
        with self.lock:
            with open(self.captions_path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            ok = sum(r["ok"] for r in rows)
            self.stats["images_ok"] += ok
            self.stats["images_failed"] += len(rows) - ok
            self.recent.append((time.time(), len(rows)))

    def write_progress(self, total: int, done_before: int, state: str) -> None:
        with self.lock:
            now = time.time()
            while self.recent and self.recent[0][0] < now - 900:
                self.recent.popleft()
            window_min = max(min(900.0, now - self.started) / 60.0, 1.0)  # last 15 min, or since start
            rate = sum(n for _, n in self.recent) / window_min
            done = done_before + self.stats["images_ok"] + self.stats["images_failed"]
            left = total - done
            prog = {
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "state": state,
                "pid": os.getpid(),
                "total_images": total,
                "done_images": done,
                "left_images": left,
                "pct": round(100.0 * done / max(total, 1), 2),
                "rate_img_per_min_15m": round(rate, 1),
                "eta_hours_at_rate": round(left / rate / 60, 2) if rate > 0 else None,
                "pause_until": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.pause_until))
                if self.pause_until > now
                else None,
                "workers": self.args.workers,
                "batch": self.args.batch,
                "model": self.args.model,
                "effort": self.args.effort,
                "prompt_id": PROMPT_ID,
                **self.stats,
            }
        tmp = self.progress_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(prog, f, indent=1)
        os.replace(tmp, self.progress_path)

    # -- limits
    def on_limit(self, e: LimitHit) -> None:
        with self.lock:
            self.stats["limit_hits"] += 1
            self.stats["last_error"] = f"LIMIT: {e}"
            if self.pause_until > time.time():
                return  # another worker already paused us
            self.limit_streak += 1
            if e.resume_at and e.resume_at > time.time():
                until = e.resume_at + 60
            else:
                until = time.time() + min(600 * self.limit_streak, 1800)
            self.pause_until = until
            self.go.clear()
        log(f"usage limit hit -> pausing until {time.strftime('%H:%M:%S', time.localtime(until))}: {e}")

    def pauser(self) -> None:
        while True:
            time.sleep(5)
            if not self.go.is_set() and time.time() >= self.pause_until:
                log("pause over, probing")
                self.go.set()

    # -- one job
    def run_job(self, job: dict) -> None:
        images = list(job["images"])
        pending = images
        attempt = 0
        captions: dict[str, str] = {}
        errors: dict[str, str] = {}
        while pending and attempt < MAX_ATTEMPTS:
            self.go.wait()
            attempt += 1
            # retry leftovers in smaller groups so one bad frame cannot sink a whole batch again
            groups = [pending] if attempt == 1 else [pending[i : i + 4] for i in range(0, len(pending), 4)]
            nxt = []
            limited = False
            for g in groups:
                self.go.wait()
                try:
                    caps, usage = call_haiku(self.root, g, self.args)
                except LimitHit as e:
                    self.on_limit(e)
                    limited = True
                    nxt.extend(g)
                    continue
                except Exception as e:  # noqa: BLE001 - logged and retried
                    with self.lock:
                        self.stats["calls"] += 1
                        self.stats["calls_failed"] += 1
                        self.stats["last_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    log(f"{job['job']} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}")
                    time.sleep(random.uniform(5, 20))
                    nxt.extend(g)
                    continue
                with self.lock:
                    self.stats["calls"] += 1
                    self.stats["tokens_in"] += usage["in"]
                    self.stats["tokens_out"] += usage["out"]
                    self.stats["cost_usd_list"] = round(self.stats["cost_usd_list"] + usage["cost"], 4)
                    self.limit_streak = 0
                for k, rel in enumerate(g, 1):
                    cap, err = clean_caption(caps.get(k, ""))
                    if not err and len(cap.split()) > MAX_WORDS:
                        err = f"too long ({len(cap.split())} words)"
                    if err:
                        errors[rel] = err
                        nxt.append(rel)
                    else:
                        captions[rel] = cap
                        errors.pop(rel, None)
            if nxt and not limited:
                log(
                    f"{job['job']} attempt {attempt}: {len(nxt)} frames to retry, "
                    f"e.g. {errors.get(nxt[0], 'call failed')[:160]}"
                )
            pending = nxt
            if limited:
                attempt -= 1  # a usage-limit stop is not a failed attempt
        rows = []
        for rel in images:
            pid = rel.split("/")[1]
            row = {
                "image": rel,
                "pid": pid,
                "label": None,
                "tid": None,
                "tracklet": os.path.basename(rel)[:11],
                "caption": captions.get(rel, ""),
                "prompt_id": PROMPT_ID,
                "model": self.args.model,
                "backend": f"claude-code -p effort={self.args.effort}",
                "ok": rel in captions,
            }
            if rel not in captions:
                row["error"] = errors.get(rel, "no caption after retries")
            rows.append(row)
        self.write_rows(rows)

    def run(self) -> None:
        jobs_path = os.path.join(self.out, f"jobs_b{self.args.batch}.json")
        if os.path.exists(jobs_path):
            with open(jobs_path, encoding="utf-8") as f:
                jobs = json.load(f)
        else:
            log("scanning bbox_train ...")
            jobs = build_jobs(self.root, self.args.batch)
            with open(jobs_path, "w", encoding="utf-8") as f:
                json.dump(jobs, f)
        total = sum(len(j["images"]) for j in jobs)
        done = self.load_done()
        todo = [j for j in jobs if not all(im in done for im in j["images"])]
        # a partly written job (crash mid-write) is redone only for its missing frames
        for j in todo:
            j["images"] = [im for im in j["images"] if im not in done]
        if self.args.shuffle:
            random.Random(0).shuffle(todo)
        if self.args.limit_jobs:
            todo = todo[: self.args.limit_jobs]
        done_before = len(done)
        log(f"{len(jobs)} jobs / {total} images; {done_before} images already done; {len(todo)} jobs to run")
        threading.Thread(target=self.pauser, daemon=True).start()
        it = iter(todo)
        inflight = set()
        last_prog = 0.0
        with ThreadPoolExecutor(max_workers=self.args.workers) as ex:
            while True:
                while len(inflight) < self.args.workers:
                    j = next(it, None)
                    if j is None:
                        break
                    inflight.add(ex.submit(self.run_job, j))
                if not inflight:
                    break
                finished, inflight = wait(inflight, timeout=30, return_when=FIRST_COMPLETED)
                for fut in finished:
                    if fut.exception():
                        log(f"job crashed: {fut.exception()!r}")
                if time.time() - last_prog > 30:
                    self.write_progress(total, done_before, "paused-limit" if not self.go.is_set() else "running")
                    last_prog = time.time()
        self.write_progress(total, done_before, "finished")
        log(f"finished: {self.stats}")


def main() -> None:
    sys.stdout.reconfigure(
        errors="backslashreplace"
    )  # stdout is runner.log in the cp1252 locale; never let a log line raise
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MARS root holding bbox_train/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--claude", default="claude", help="Claude Code CLI executable")
    ap.add_argument("--call-timeout", type=int, default=600)
    ap.add_argument("--limit-jobs", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()
    lock = os.path.join(args.out, "runner.lock")
    os.makedirs(args.out, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(lock) as f:
            other = f.read().strip()
        alive = subprocess.run(["tasklist", "/FI", f"PID eq {other}", "/NH"], capture_output=True, text=True).stdout
        if other and other in alive:
            log(f"runner already running (pid {other}); exiting")
            sys.exit(0)
        os.remove(lock)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        Runner(args).run()
    finally:
        os.remove(lock)


if __name__ == "__main__":
    main()
