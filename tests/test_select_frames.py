"""Caption job selection, plus the backend-free captioner / paraphraser job loops."""

from __future__ import annotations

import json
import os

import pytest
from PIL import Image

from cgclip.captions import captioner, paraphrase
from cgclip.captions.select_frames import select_caption_jobs
from cgclip.types import DatasetIndex, Tracklet

REV = "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
MODEL_ID = f"microsoft/Phi-4-multimodal-instruct@{REV}"


def make_index(root: str, frame_counts: dict[tuple[str, int], int], write_images: bool = False) -> DatasetIndex:
    """Train tracklets (pid, camid) -> number of frames; frames are root/<pid>/c<camid>/<i>.png."""

    pids = sorted({pid for pid, _ in frame_counts})
    train = []
    for tid, ((pid, camid), num) in enumerate(frame_counts.items()):
        frames = tuple(os.path.join(root, pid, f"c{camid}", f"{i:03d}.png") for i in range(num))
        if write_images:
            os.makedirs(os.path.dirname(frames[0]), exist_ok=True)
            for i, fr in enumerate(frames):
                Image.new("RGB", (4, 8), (10 * tid, i, 0)).save(fr)
        train.append(Tracklet(frames=frames, pid=pid, label=pids.index(pid), camid=camid, tid=tid))
    return DatasetIndex(
        dataset="synthetic", root=root, split_id=0, train_pids=pids, num_cams=2, train=train, query=[], gallery=[]
    )


@pytest.fixture
def index(tmp_path) -> DatasetIndex:
    return make_index(str(tmp_path / "data"), {("p1", 0): 16, ("p1", 1): 3, ("p2", 0): 10})


def test_per_tracklet_selection_follows_rrs_test_and_dedups(index):
    jobs = select_caption_jobs(index, 4)
    images = [j["image"] for j in jobs]
    # rrs_test_indices: (16, 4) -> [0, 4, 8, 12]; (3, 4) -> [0, 1, 2, 2] -> dedup [0, 1, 2]; (10, 4) -> [0, 3, 6, 9]
    assert images == (
        [os.path.join("p1", "c0", f"{i:03d}.png") for i in (0, 4, 8, 12)]
        + [os.path.join("p1", "c1", f"{i:03d}.png") for i in (0, 1, 2)]
        + [os.path.join("p2", "c0", f"{i:03d}.png") for i in (0, 3, 6, 9)]
    )
    assert jobs[0] == {"image": os.path.join("p1", "c0", "000.png"), "pid": "p1", "label": 0, "tid": 0}
    assert jobs[-1] == {"image": os.path.join("p2", "c0", "009.png"), "pid": "p2", "label": 1, "tid": 2}
    assert len(set(images)) == len(images)
    assert select_caption_jobs(index, 4) == jobs


def test_all_frames_and_validation(index):
    jobs = select_caption_jobs(index, None)
    assert len(jobs) == 16 + 3 + 10
    assert [j["image"] for j in jobs[:2]] == [os.path.join("p1", "c0", "000.png"), os.path.join("p1", "c0", "001.png")]
    with pytest.raises(ValueError, match="per_tracklet"):
        select_caption_jobs(index, 0)


def test_duplicate_image_across_tracklets_raises(index):
    dup = Tracklet(frames=index.train[0].frames[:1], pid="p2", label=1, camid=1, tid=3)
    index.train.append(dup)
    with pytest.raises(ValueError, match="occurs in train tracklets 0 and 3"):
        select_caption_jobs(index, None)


def test_frame_outside_root_raises(index):
    index.train[0] = Tracklet(frames=("/elsewhere/x.png",), pid="p1", label=0, camid=0, tid=0)
    with pytest.raises(ValueError, match="not under index root"):
        select_caption_jobs(index, 4)


def test_model_id_from_snapshot_path(tmp_path):
    path = tmp_path / "hub" / "models--microsoft--Phi-4-multimodal-instruct" / "snapshots" / REV
    assert captioner.model_id_from_path(str(path)) == MODEL_ID
    assert captioner.model_id_from_path(str(path) + "/") == MODEL_ID
    with pytest.raises(ValueError, match="--model-id"):
        captioner.model_id_from_path(str(tmp_path / "phi4"))


class FakeImageGenerator:
    """Returns the scripted raw outputs in order; records the batch size of every call."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, images):
        assert all(im.mode == "RGB" for im in images)
        self.calls.append(len(images))
        out, self.outputs = self.outputs[: len(images)], self.outputs[len(images) :]
        return out


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_run_captioning_records_and_resume(tmp_path):
    index = make_index(str(tmp_path / "data"), {("p1", 0): 4, ("p2", 0): 4}, write_images=True)
    jobs = select_caption_jobs(index, None)
    out = str(tmp_path / "captions.jsonl")
    good = "• A man is wearing a red shirt."
    gen = FakeImageGenerator([good, good, "too short", good, good])
    failed, total = captioner.run_captioning(
        jobs, index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen, chunk=2, limit=5
    )
    assert (failed, total) == (1, 5)
    assert gen.calls == [2, 2, 1]
    lines = read_lines(out)
    assert [r["image"] for r in lines] == [j["image"] for j in jobs[:5]]
    assert lines[0] == {
        "image": jobs[0]["image"],
        "pid": "p1",
        "label": 0,
        "tid": 0,
        "caption": "A man is wearing a red shirt.",
        "prompt_id": "pedestrian-v1",
        "model": MODEL_ID,
        "backend": "vllm-x",
        "ok": True,
    }
    assert lines[2]["ok"] is False and lines[2]["caption"] == "" and "too short" in lines[2]["error"]

    # Resume over all jobs: only the 3 remaining images are generated; failures are not retried.
    gen2 = FakeImageGenerator([good] * 3)
    failed, total = captioner.run_captioning(jobs, index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen2, chunk=8)
    assert (failed, total) == (1, 8)
    assert gen2.calls == [3]
    assert [r["image"] for r in read_lines(out)] == [j["image"] for j in jobs]
    assert captioner.exceeds_failure_rate(1, 8, "captions")
    assert not captioner.exceeds_failure_rate(1, 100, "captions")
    assert captioner.exceeds_failure_rate(2, 100, "captions")

    # Nothing pending: no generate call.
    gen3 = FakeImageGenerator([])
    assert captioner.run_captioning(jobs, index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen3, 8) == (1, 8)
    assert gen3.calls == []


def test_run_captioning_rejects_inconsistent_existing_output(tmp_path):
    index = make_index(str(tmp_path / "data"), {("p1", 0): 2}, write_images=True)
    jobs = select_caption_jobs(index, None)
    out = str(tmp_path / "captions.jsonl")
    gen = FakeImageGenerator(["A man is wearing a red shirt."] * 2)
    captioner.run_captioning(jobs, index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen, chunk=4)
    with pytest.raises(ValueError, match="prompt_id 'pedestrian-v1' != this run's 'sports-v1'"):
        captioner.run_captioning(jobs, index.root, out, "sports-v1", MODEL_ID, "vllm-x", gen, chunk=4)
    with pytest.raises(ValueError, match="backend"):
        captioner.run_captioning(jobs, index.root, out, "pedestrian-v1", MODEL_ID, "hf-x", gen, chunk=4)
    with pytest.raises(ValueError, match="not a caption job"):
        captioner.run_captioning(jobs[:1], index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen, chunk=4)
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"image": "p1/c0/0')
    with pytest.raises(ValueError, match=r"captions.jsonl:3: malformed JSONL line"):
        captioner.run_captioning(jobs, index.root, out, "pedestrian-v1", MODEL_ID, "vllm-x", gen, chunk=4)


def test_run_captioning_generator_count_mismatch_raises(tmp_path):
    index = make_index(str(tmp_path / "data"), {("p1", 0): 2}, write_images=True)
    jobs = select_caption_jobs(index, None)
    with pytest.raises(RuntimeError, match="1 outputs for 2 images"):
        captioner.run_captioning(
            jobs,
            index.root,
            str(tmp_path / "c.jsonl"),
            "pedestrian-v1",
            MODEL_ID,
            "vllm-x",
            lambda images: ["A man is wearing a red shirt."],
            chunk=4,
        )


def write_captions(path, captions):
    with open(path, "w", encoding="utf-8") as f:
        for i, (caption, ok) in enumerate(captions):
            rec = {
                "image": f"img{i}.png",
                "pid": f"p{i}",
                "label": i,
                "tid": i,
                "caption": caption if ok else "",
                "prompt_id": "pedestrian-v1",
                "model": MODEL_ID,
                "backend": "vllm-x",
                "ok": ok,
            }
            f.write(json.dumps(rec) + "\n")


def test_run_paraphrasing_records_and_resume(tmp_path):
    caps = str(tmp_path / "captions.jsonl")
    write_captions(
        caps,
        [
            ("A man is wearing a red shirt.", True),
            ("", False),
            ("A woman wears a blue coat.", True),
            ("A boy wears green shoes today.", True),
        ],
    )
    out = str(tmp_path / "para.jsonl")
    seen = []

    def gen(captions):
        seen.append(list(captions))
        return [[f"Output: {c} Indeed.", "bad"] for c in captions]

    failed, total = paraphrase.run_paraphrasing(caps, out, 2, gen, chunk=1, limit=2)
    assert (failed, total) == (2, 4)
    assert seen == [["A man is wearing a red shirt."], ["A woman wears a blue coat."]]
    lines = read_lines(out)
    assert lines[0] == {
        "image": "img0.png",
        "pid": "p0",
        "label": 0,
        "k": 0,
        "source_caption": "A man is wearing a red shirt.",
        "paraphrase": "A man is wearing a red shirt. Indeed.",
        "ok": True,
    }
    assert lines[1]["k"] == 1 and lines[1]["ok"] is False and lines[1]["paraphrase"] == ""
    seen.clear()
    assert paraphrase.run_paraphrasing(caps, out, 2, gen, chunk=8) == (3, 6)
    assert seen == [["A boy wears green shoes today."]]
    with pytest.raises(ValueError, match=r"expected \[0, 1, 2\]"):
        paraphrase.run_paraphrasing(caps, out, 3, gen, chunk=8)
    with pytest.raises(RuntimeError, match="expected 2 each"):
        paraphrase.run_paraphrasing(caps, str(tmp_path / "p2.jsonl"), 2, lambda cs: [["x"] for _ in cs], chunk=8)


def test_run_paraphrasing_detects_changed_source_caption(tmp_path):
    caps = str(tmp_path / "captions.jsonl")
    write_captions(caps, [("A man is wearing a red shirt.", True)])
    out = str(tmp_path / "para.jsonl")
    paraphrase.run_paraphrasing(caps, out, 1, lambda cs: [["A person in a red shirt here."] for _ in cs], chunk=4)
    write_captions(caps, [("A man is wearing a blue shirt.", True)])
    with pytest.raises(ValueError, match="source_caption differs"):
        paraphrase.run_paraphrasing(caps, out, 1, lambda cs: [["x"] for _ in cs], chunk=4)
