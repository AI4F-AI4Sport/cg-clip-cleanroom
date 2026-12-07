import os

import pytest

from cgclip.config import (
    REQUIRED,
    Config,
    ConfigError,
    config_from_dict,
    config_to_dict,
    expand_path,
    load_config,
    run_dir,
    save_config,
    text_memory_path,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
ABLATION_DIR = os.path.join(CONFIG_DIR, "ablations")
DATASET_YAMLS = ["mars", "ilidsvid", "sportsv", "dancev", "synthetic"]
SYNTHETIC = os.path.join(CONFIG_DIR, "synthetic.yaml")
SYNTHETIC_SET = ["data.index_path=/x/index.json", "memory.text_memory_dir=/x/tm", "run.name=t"]

# The ablation configs, one entry per file.
EXPECTED_FRAGMENTS = sorted(
    ["m1_baseline", "m2_cmr", "m3_tfe", "mem_text", "mem_naive", "fusion_a", "fusion_b"]
    + [f"cmr_blocks_{k}" for k in (1, 2, 3, 4)]
    + [f"nq_{k}" for k in (5, 15, 50, 100, 200)]
    + ["text_caption", "text_idtext", "text_idemb", "text_caption_idemb"]
    + [f"data_frac_{k}" for k in (20, 40, 60, 80)]
    + [
        "kv_batch",
        "out_init_trunc",
        "tfe_detach",
        "tfclip_dot",
        "tfclip_like",
        "sie_off",
        "sie_on",
        "mem_reinit",
        "frame_ce",
        "cls768",
        "gc",
    ]
)


def _dataset(name):
    return os.path.join(CONFIG_DIR, f"{name}.yaml")


def _synthetic(*overrides):
    return load_config([SYNTHETIC], SYNTHETIC_SET + list(overrides))


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return str(path)


@pytest.fixture
def data_env(monkeypatch):
    monkeypatch.setenv("CGCLIP_DATA", "/x")
    monkeypatch.setenv("CGCLIP_RUNS", "/y")


@pytest.mark.parametrize("name", DATASET_YAMLS)
def test_dataset_yaml_loads(name, data_env):
    cfg = load_config([_dataset(name)], ["run.name=r"] + (SYNTHETIC_SET if name == "synthetic" else []))
    assert cfg.data.name == name
    if name != "synthetic":
        assert run_dir(cfg) == "/y/r"
        assert expand_path(cfg.data.index_path, cfg.data.split_id).startswith("/x/")


def test_dataset_yaml_values(data_env):
    mars = load_config([_dataset("mars")], ["run.name=r"])
    assert (mars.model.tfe.num_queries, mars.optim.milestones, mars.train.epochs) == (50, [30, 50, 70], 80)
    assert mars.optim.weight_decay == 1.0e-4 and mars.model.sie and mars.eval.gallery_includes_query
    assert text_memory_path(mars) == "/x/MARS/text_memory/caption_idtext.pt"
    ilids = load_config([_dataset("ilidsvid")], ["run.name=r", "data.split_id=3"])
    assert ilids.train.iters_per_epoch == 150
    assert expand_path(ilids.data.index_path, ilids.data.split_id) == "/x/iLIDS-VID/cgclip_index_split3.json"
    assert text_memory_path(ilids) == "/x/iLIDS-VID/text_memory/split3/caption_idtext.pt"
    sports = load_config([_dataset("sportsv")], ["run.name=r"])
    assert sports.optim.weight_decay == 2.5e-4 and not sports.model.sie and sports.model.tfe.num_queries == 15
    synth = _synthetic()
    assert synth.model.clip.random_init and synth.model.clip.weights_path is None
    assert synth.data.seq_len == 2 and synth.train.batch_size == 4


def test_ablation_fragment_set_matches_spec():
    found = sorted(f[: -len(".yaml")] for f in os.listdir(ABLATION_DIR) if f.endswith(".yaml"))
    assert found == EXPECTED_FRAGMENTS


@pytest.mark.parametrize("fragment", EXPECTED_FRAGMENTS)
@pytest.mark.parametrize("name", DATASET_YAMLS)
def test_fragment_applies_on_every_dataset(name, fragment, data_env):
    extra = SYNTHETIC_SET if name == "synthetic" else ["run.name=r"]
    cfg = load_config([_dataset(name), os.path.join(ABLATION_DIR, f"{fragment}.yaml")], extra)
    assert isinstance(cfg, Config)


def test_fragment_contents(data_env):
    def with_frag(frag):
        return load_config([_dataset("sportsv"), os.path.join(ABLATION_DIR, f"{frag}.yaml")], ["run.name=r"])

    m1 = with_frag("m1_baseline")
    assert (m1.memory.type, m1.memory.text_memory, m1.model.tfe.enabled, m1.eval.feat) == ("image", None, False, "b")
    tl = with_frag("tfclip_like")
    assert (tl.memory.type, tl.memory.update, tl.memory.logits, tl.model.cmr.variant, tl.model.cmr.query) == (
        "refined",
        "none",
        "tfclip_dot",
        "b",
        "image",
    )
    assert tl.model.heads.cls768_branch and tl.model.heads.frame_ce and tl.eval.feat == "cat2048"
    assert (tl.loss.v2m_label_smooth, tl.loss.triplet_distance) == (0.1, "euclidean")
    # fragments merge into the dataset YAML instead of replacing whole sections
    assert tl.model.tfe.num_queries == 15 and tl.memory.cache_dir == "$CGCLIP_DATA/SportsVReID-auto/memory_cache"
    assert with_frag("data_frac_60").data.id_fraction == 0.6
    assert with_frag("nq_200").model.tfe.num_queries == 200
    assert with_frag("cmr_blocks_3").model.cmr.num_blocks == 3


def test_unknown_key_in_yaml(tmp_path):
    bad = _write(tmp_path / "bad.yaml", "model: {tfe: {num_querys: 3}}\n")
    with pytest.raises(ConfigError, match=r"model\.tfe\.num_querys") as exc:
        load_config([SYNTHETIC, bad], SYNTHETIC_SET)
    assert "num_queries" in str(exc.value)  # allowed keys are listed


def test_unknown_key_in_override():
    with pytest.raises(ConfigError, match=r"model\.tfe\.num_querys"):
        _synthetic("model.tfe.num_querys=3")
    with pytest.raises(ConfigError, match=r"is a value, not a section"):
        _synthetic("train.epochs.x=3")
    with pytest.raises(ConfigError, match=r"a\.b\.c=VALUE"):
        _synthetic("train.epochs")


def test_missing_required_lists_every_field(tmp_path):
    only_name = _write(tmp_path / "only_name.yaml", "run: {name: x}\n")
    with pytest.raises(ConfigError) as exc:
        load_config([only_name])
    msg = str(exc.value)
    expected = [
        "model.sie",
        "model.tfe.num_queries",
        "memory.text_memory",
        "memory.text_memory_dir",
        "data.name",
        "data.index_path",
        "optim.weight_decay",
        "optim.weight_decay_bias",
        "optim.milestones",
        "train.epochs",
        "eval.gallery_includes_query",
    ]
    for key in expected:
        assert f"'{key}'" in msg
    assert "run.name" not in msg


def test_missing_run_name(data_env):
    with pytest.raises(ConfigError, match=r"'run\.name'"):
        load_config([_dataset("mars")])


def test_set_parsing():
    cfg = _synthetic(
        "train.epochs=5",
        "optim.lr=1.0e-5",
        "optim.milestones=[1, 3]",
        "train.iters_per_epoch=null",
        "model.sie=false",
        "optim.large_lr_keys=[heads.cls_b_hat, tfe.queries]",
        "optim.gamma=1",
    )
    assert cfg.train.epochs == 5 and isinstance(cfg.train.epochs, int)
    assert cfg.optim.lr == 1.0e-5
    assert cfg.optim.milestones == [1, 3]
    assert cfg.train.iters_per_epoch is None
    assert cfg.model.sie is False
    assert cfg.optim.large_lr_keys == ["heads.cls_b_hat", "tfe.queries"]
    assert cfg.optim.gamma == 1.0 and isinstance(cfg.optim.gamma, float)
    # a value containing '=' keeps everything after the first '='
    assert _synthetic("run.name=a=b").run.name == "a=b"
    # a mapping value deep-merges into the section
    nested = _synthetic("model.tfe={num_queries: 7}")
    assert nested.model.tfe.num_queries == 7 and nested.model.tfe.num_heads == 2


@pytest.mark.parametrize(
    "override, match",
    [
        ("model.sie=1", "expected bool"),
        ("train.epochs=true", "expected int"),
        ("train.epochs=2.0", "expected int"),
        ("optim.lr=1e-5", "1.0e-4"),
        ("optim.milestones=3", "expected a list"),
        ("optim.milestones=[1, x]", r"optim\.milestones\[1\]"),
        ("run.name=null", "expected str"),
        ("model.tfe=3", "expected a mapping"),
    ],
)
def test_type_checks(override, match):
    with pytest.raises(ConfigError, match=match):
        _synthetic(override)


def test_config_from_dict_direct():
    cfg = config_from_dict({"train": {"epochs": 3}})
    assert cfg.train.epochs == 3 and cfg.optim.milestones == REQUIRED
    with pytest.raises(ConfigError, match=r"train\.epoch"):
        config_from_dict({"train": {"epoch": 3}})
    with pytest.raises(ConfigError, match="unknown config key"):
        config_from_dict({"trian": {}})


def test_base_inheritance(tmp_path):
    _write(tmp_path / "base.yaml", f"_base_: {SYNTHETIC}\ntrain: {{epochs: 7}}\n")
    child = _write(tmp_path / "child.yaml", "_base_: [base.yaml]\nmodel: {tfe: {num_queries: 9}}\n")
    cfg = load_config([child], SYNTHETIC_SET)
    assert cfg.train.epochs == 7 and cfg.model.tfe.num_queries == 9
    assert cfg.model.tfe.num_heads == 2 and cfg.data.seq_len == 2  # siblings survive the deep merge
    _write(tmp_path / "loop_a.yaml", "_base_: loop_b.yaml\n")
    _write(tmp_path / "loop_b.yaml", "_base_: loop_a.yaml\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_config([str(tmp_path / "loop_a.yaml")])
    bad = _write(tmp_path / "bad_base.yaml", "_base_: 3\n")
    with pytest.raises(ConfigError, match="_base_"):
        load_config([bad])
    scalar = _write(tmp_path / "scalar.yaml", "3\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config([scalar])


def test_load_config_argument_types():
    with pytest.raises(TypeError):
        load_config(SYNTHETIC)
    with pytest.raises(ConfigError):
        load_config([])


def test_save_roundtrip(tmp_path):
    cfg = _synthetic("optim.lr=5.0e-6", "memory.cache_dir=/c")
    path = str(tmp_path / "config.yaml")
    save_config(cfg, path)
    again = load_config([path])
    assert again == cfg
    assert config_to_dict(again)["model"]["clip"]["embed_dim"] == 16


def test_expand_path(monkeypatch):
    monkeypatch.setenv("CGCLIP_DATA", "/x")
    monkeypatch.delenv("CGCLIP_UNSET_FOR_TEST", raising=False)
    assert expand_path("$CGCLIP_DATA/a/split{split_id}.json", 3) == "/x/a/split3.json"
    assert expand_path("$CGCLIP_DATA/a.json") == "/x/a.json"
    assert expand_path("~/w") == os.path.join(os.path.expanduser("~"), "w")
    with pytest.raises(ConfigError, match="split_id"):
        expand_path("$CGCLIP_DATA/split{split_id}")
    with pytest.raises(ConfigError, match=r"\$"):
        expand_path("$CGCLIP_UNSET_FOR_TEST/a.json")


def test_text_memory_path_and_run_dir(monkeypatch):
    monkeypatch.setenv("CGCLIP_DATA", "/x")
    cfg = _synthetic(
        "memory.text_memory_dir=$CGCLIP_DATA/tm/split{split_id}",
        "data.split_id=4",
        "run.output_root=/out",
        "run.name=abc",
    )
    assert text_memory_path(cfg) == "/x/tm/split4/caption_idtext.pt"
    assert run_dir(cfg) == "/out/abc"
    assert text_memory_path(_synthetic("memory.text_memory=null", "memory.id_embedding=true")) is None
    with pytest.raises(ConfigError, match="text_memory_dir"):
        text_memory_path(_synthetic("memory.text_memory_dir=null"))


# One failing case per validation rule; the error must name the rule that fired.
RULE_CASES = [
    ("V1", ["memory.type=foo"]),
    ("V2", ["memory.text_memory=null"]),
    ("V2", ["memory.type=naive", "memory.text_memory=null"]),
    ("V3", ["memory.type=image"]),
    ("V3", ["memory.type=image", "memory.text_memory=null", "memory.id_embedding=true"]),
    ("V4", ["memory.update=foo"]),
    ("V4", ["memory.type=text", "memory.update=hard"]),
    ("V5", ["memory.logits=foo"]),
    ("V5", ["memory.logits=tfclip_dot"]),
    ("V5", ["memory.logits=tfclip_dot", "memory.update=none", "memory.type=naive"]),
    ("V6", ["memory.denominator=foo"]),
    ("V6", ["memory.denominator=batch"]),
    ("V6", ["memory.denominator=batch", "memory.type=naive", "loss.v2m_label_smooth=0.1"]),
    (
        "V6",
        [
            "memory.denominator=batch",
            "memory.type=image",
            "memory.text_memory=null",
            "memory.update=none",
            "memory.logits=tfclip_dot",
        ],
    ),
    ("V7", ["model.cmr.variant=d"]),
    ("V7", ["model.cmr.num_blocks=0"]),
    ("V7", ["model.cmr.kv_mode=foo"]),
    ("V7", ["model.cmr.out_init=foo"]),
    ("V7", ["model.cmr.num_heads=3"]),
    ("V8", ["model.tfe.num_queries=0"]),
    ("V8", ["model.tfe.num_heads=3"]),
    ("V8", ["model.tfe.num_spatial_blocks=0"]),
    ("V9", ["train.batch_size=5"]),
    ("V9", ["train.batch_size=2"]),
    ("V10", ["model.heads.frame_ce=true", "model.tfe.enabled=false"]),
    ("V11", ["eval.feat=foo"]),
    ("V11", ["eval.feat=b_hat", "model.tfe.enabled=false"]),
    ("V11", ["eval.feat=cat2048", "model.tfe.enabled=false"]),
    ("V12", ["model.clip.random_init=false"]),
    ("V12", ["model.clip.weights_path=/w.pt"]),
    ("V13", ["train.amp_dtype=fp16"]),
    ("V14", ["data.aug.erasing_variant=foo"]),
    ("V14", ["data.aug.norm=foo"]),
    ("V15", ["eval.periodic_mode=foo"]),
    ("V15", ["eval.final_mode=foo"]),
    ("V16", ["data.id_fraction=0"]),
    ("V16", ["data.id_fraction=1.5"]),
    ("V17", ["memory.init_sampling=foo"]),
    ("V18", ["optim.milestones=[1, 1]"]),
    ("V18", ["optim.milestones=[2]"]),
    ("V18", ["optim.warmup_epochs=2"]),
    ("V19", ["data.seq_len=0"]),
    ("V19", ["loss.triplet_distance=foo"]),
    ("V20", ["train.iters_per_epoch=0"]),
    ("V20", ["eval.period=0"]),
    ("V21", ["model.cmr.query=foo"]),
    ("V21", ["model.cmr.query=image"]),
    ("V21", ["model.cmr.query=image", "memory.type=naive"]),
]


@pytest.mark.parametrize("rule, overrides", RULE_CASES, ids=[f"{r}-{'+'.join(o)}" for r, o in RULE_CASES])
def test_validation_rule(rule, overrides):
    with pytest.raises(ConfigError) as exc:
        _synthetic(*overrides)
    assert str(exc.value).startswith(f"{rule}:"), str(exc.value)


def test_every_rule_has_a_failing_case():
    assert sorted({r for r, _ in RULE_CASES}, key=lambda r: int(r[1:])) == [f"V{i}" for i in range(1, 22)]


def test_valid_edge_cases():
    # batch denominator is allowed for non-refined memories and for refined memories in batch kv mode
    assert _synthetic("memory.denominator=batch", "model.cmr.kv_mode=batch").memory.denominator == "batch"
    assert _synthetic("memory.denominator=batch", "memory.type=naive").memory.type == "naive"
    # text-only memory may come from the id embedding alone
    assert _synthetic(
        "memory.type=text", "memory.update=none", "memory.text_memory=null", "memory.id_embedding=true"
    ).memory.id_embedding
    assert _synthetic("data.id_fraction=1").data.id_fraction == 1.0
    assert _synthetic("optim.milestones=[]").optim.milestones == []
