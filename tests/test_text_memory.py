"""Text memory build and load with a tiny random CLIP text tower."""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cgclip.captions import text_memory as tm
from cgclip.clip.load import build_text
from cgclip.clip.tokenizer import tokenize, tokenize_with_suffix
from cgclip.config import ClipConfig
from cgclip.types import DatasetIndex, Tracklet

TINY_CLIP = ClipConfig(
    random_init=True, weights_path=None, weights_sha256=None, embed_dim=16, text_width=16, text_layers=1, text_heads=2
)
CAPTIONS = {  # relative image -> caption; p1 has two captioned frames, p2 and p3 one each
    "p1/0.png": "A man is wearing a white shirt and black pants.",
    "p1/1.png": "A man in a white shirt walks with a bag.",
    "p2/0.png": "A woman with long hair wears a pink dress.",
    "p3/0.png": "A boy wears a green jacket and blue jeans.",
}


@pytest.fixture
def index(tmp_path) -> DatasetIndex:
    root = str(tmp_path / "data")
    pids = ["p1", "p2", "p3"]
    train = [
        Tracklet(
            frames=tuple(os.path.join(root, pid, f"{i}.png") for i in range(3)),
            pid=pid,
            label=label,
            camid=0,
            tid=label,
        )
        for label, pid in enumerate(pids)
    ]
    query = [Tracklet(frames=(os.path.join(root, "q9", "0.png"),), pid="q9", label=-1, camid=0, tid=0)]
    return DatasetIndex(
        dataset="synthetic", root=root, split_id=3, train_pids=pids, num_cams=1, train=train, query=query, gallery=[]
    )


def write_jsonl(path, records) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return str(path)


def caption_record(image, caption, ok=True, pid="zzz", label=99):
    # pid / label deliberately wrong: the mapping must go through the image path.
    return {
        "image": image,
        "pid": pid,
        "label": label,
        "tid": 0,
        "caption": caption if ok else "",
        "prompt_id": "pedestrian-v1",
        "model": "m",
        "backend": "b",
        "ok": ok,
    }


@pytest.fixture
def captions_path(tmp_path) -> str:
    records = [caption_record(img, cap) for img, cap in CAPTIONS.items()]
    records.append(caption_record("q9/0.png", "A query person who is not a train identity."))  # skipped
    records.append(caption_record("p3/1.png", "", ok=False))  # failed caption
    return write_jsonl(tmp_path / "captions.jsonl", records)


def expected_memory(groups: list[list[torch.Tensor]]) -> torch.Tensor:
    """groups[label] = list of token rows (77,); same weights as build_text_memory via the same seed."""

    torch.manual_seed(0)
    model = build_text(TINY_CLIP).eval()
    rows = []
    with torch.no_grad():
        for tokens in groups:
            _, eos_proj = model(torch.stack(tokens))
            rows.append(F.normalize(F.normalize(eos_proj, dim=-1).mean(0), dim=0))
    return torch.stack(rows)


def build(index, captions, paraphrases, mode, batch_size=256):
    torch.manual_seed(0)
    return tm.build_text_memory(index, captions, paraphrases, mode, TINY_CLIP, "cpu", batch_size=batch_size)


def caption_texts(label_pid):
    return [c for img, c in CAPTIONS.items() if img.startswith(label_pid + "/")]


def test_caption_mode_maps_by_image_path(index, captions_path):
    out = build(index, captions_path, None, "caption", batch_size=3)
    groups = [list(tokenize(caption_texts(pid))) for pid in index.train_pids]
    assert out["memory"].shape == (3, 16) and out["memory"].dtype == torch.float32
    assert torch.allclose(out["memory"], expected_memory(groups), atol=1e-5)
    assert torch.allclose(out["memory"].norm(dim=1), torch.ones(3), atol=1e-5)
    assert out["num_texts"].tolist() == [2, 1, 1] and out["num_texts"].dtype == torch.long
    assert set(out) == tm.TEXTMEM_KEYS
    assert out["format"] == "cgclip-textmem/1" and out["mode"] == "caption"
    assert out["pids"] == ["p1", "p2", "p3"]
    assert out["dataset"] == "synthetic" and out["split_id"] == 3
    assert out["index_sha256"] == index.content_sha256()
    assert out["clip_sha256"] == "random_init"
    with open(captions_path, "rb") as f:
        assert out["captions_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert out["paraphrases_sha256"] is None and out["id_text_template"] is None


def test_caption_idtext_protects_the_id_sentence(index, captions_path):
    out = build(index, captions_path, None, "caption_idtext")
    groups = [
        [tokenize_with_suffix(c, f"The person's ID is {label + 1}.") for c in caption_texts(pid)]
        for label, pid in enumerate(index.train_pids)
    ]
    assert torch.allclose(out["memory"], expected_memory(groups), atol=1e-5)
    assert out["id_text_template"] == "The person's ID is {id}."
    assert out["num_texts"].tolist() == [2, 1, 1]
    assert not torch.allclose(out["memory"], build(index, captions_path, None, "caption")["memory"], atol=1e-3)


def test_paraphrases_add_texts(index, captions_path, tmp_path):
    para = write_jsonl(
        tmp_path / "para.jsonl",
        [
            {
                "image": "p2/0.png",
                "pid": "x",
                "label": 7,
                "k": 0,
                "source_caption": CAPTIONS["p2/0.png"],
                "paraphrase": "Wearing a pink dress, the woman has long hair.",
                "ok": True,
            },
            {
                "image": "p2/0.png",
                "pid": "x",
                "label": 7,
                "k": 1,
                "source_caption": CAPTIONS["p2/0.png"],
                "paraphrase": "",
                "ok": False,
                "error": "too short",
            },
        ],
    )
    out = build(index, captions_path, para, "caption")
    assert out["num_texts"].tolist() == [2, 2, 1]
    groups = [
        list(tokenize(caption_texts("p1"))),
        list(tokenize(caption_texts("p2") + ["Wearing a pink dress, the woman has long hair."])),
        list(tokenize(caption_texts("p3"))),
    ]
    assert torch.allclose(out["memory"], expected_memory(groups), atol=1e-5)
    with open(para, "rb") as f:
        assert out["paraphrases_sha256"] == hashlib.sha256(f.read()).hexdigest()


def test_idtext_is_one_text_per_label(index):
    out = build(index, None, None, "idtext")
    assert out["num_texts"].tolist() == [1, 1, 1]
    groups = [[tokenize([f"The person's ID is {label + 1}."])[0]] for label in range(3)]
    assert torch.allclose(out["memory"], expected_memory(groups), atol=1e-5)
    assert out["captions_sha256"] is None and out["id_text_template"] == "The person's ID is {id}."


def test_input_validation(index, captions_path, tmp_path):
    with pytest.raises(ValueError, match="unknown text memory mode"):
        build(index, captions_path, None, "captions")
    with pytest.raises(ValueError, match="do not pass captions"):
        build(index, captions_path, None, "idtext")
    with pytest.raises(ValueError, match="needs a captions JSONL"):
        build(index, None, None, "caption_idtext")
    only_p1 = write_jsonl(tmp_path / "p1.jsonl", [caption_record("p1/0.png", CAPTIONS["p1/0.png"])])
    with pytest.raises(ValueError, match=r"2 / 3 train identities have no ok caption, e.g. pids \['p2', 'p3'\]"):
        build(index, only_p1, None, "caption")
    dup = write_jsonl(
        tmp_path / "dup.jsonl",
        [caption_record("p1/0.png", "A man in a coat walks."), caption_record("p1/0.png", "A man in a hat walks.")],
    )
    with pytest.raises(ValueError, match="duplicate"):
        build(index, dup, None, "caption")
    unrecorded = ClipConfig(random_init=False, weights_path="/nonexistent/ViT-B-16.pt", weights_sha256=None)
    with pytest.raises(ValueError, match="weights_sha256 is null"):
        tm.build_text_memory(index, None, None, "idtext", unrecorded, "cpu")


def _like(index, pids, **changes):
    """Stand-in for an index with the given train pids (same dataset and split unless changed)."""

    return SimpleNamespace(**{"dataset": index.dataset, "split_id": index.split_id, "train_pids": pids, **changes})


def test_save_load_selects_rows_by_pid(index, captions_path, tmp_path):
    out = build(index, captions_path, None, "caption_idtext")
    path = str(tmp_path / "mem" / "caption_idtext.pt")
    tm.save_text_memory(out, path)
    with pytest.raises(FileExistsError):
        tm.save_text_memory(out, path)
    full = tm.load_text_memory(path, _like(index, ["p1", "p2", "p3"]))
    assert torch.equal(full, out["memory"])
    sub = tm.load_text_memory(path, _like(index, ["p3", "p1"]))
    assert torch.equal(sub, out["memory"][[2, 0]])
    with pytest.raises(KeyError, match=r"2 train pids missing from the text memory: \['p9', 'p0'\]"):
        tm.load_text_memory(path, _like(index, ["p1", "p9", "p0"]))
    with pytest.raises(ValueError, match="built for"):
        tm.load_text_memory(path, _like(index, ["p1"], split_id=index.split_id + 1))
    with pytest.raises(ValueError, match="built for"):
        tm.load_text_memory(path, _like(index, ["p1"], dataset="other"))


def test_load_rejects_bad_files(index, tmp_path):
    good = build(index, None, None, "idtext")

    def save(name, **changes):
        path = str(tmp_path / f"{name}.pt")
        torch.save({**good, **changes}, path)
        return path

    with pytest.raises(ValueError, match="format"):
        tm.load_text_memory(save("fmt", format="cgclip-textmem/0"), _like(index, ["p1"]))
    with pytest.raises(ValueError, match="norm"):
        tm.load_text_memory(save("norm", memory=good["memory"] * 2), _like(index, ["p2"]))
    with pytest.raises(ValueError, match="duplicate pids"):
        tm.load_text_memory(save("dup", pids=["p1", "p1", "p3"]), _like(index, ["p1"]))
    with pytest.raises(ValueError, match="does not match"):
        tm.load_text_memory(save("shape", memory=good["memory"][:2]), _like(index, ["p1"]))
    extra = {**good, "extra": 1}
    torch.save(extra, str(tmp_path / "extra.pt"))
    with pytest.raises(ValueError, match="keys"):
        tm.load_text_memory(str(tmp_path / "extra.pt"), _like(index, ["p1"]))


def test_load_reads_the_conftest_fixture_format(tiny_text_memory, synthetic_index):
    for mode in tm.MODES:
        rows = tm.load_text_memory(os.path.join(tiny_text_memory, f"{mode}.pt"), synthetic_index)
        assert rows.shape == (synthetic_index.num_classes, 16)


def test_cli_refuses_existing_output(tmp_path):
    out = tmp_path / "idtext.pt"
    out.write_bytes(b"")
    with pytest.raises(FileExistsError, match="delete it explicitly"):
        tm.main(["--index", str(tmp_path / "missing.json"), "--mode", "idtext", "--out", str(out)])
