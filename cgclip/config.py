from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import yaml

REQUIRED: Any = "???"  # sentinel: must be provided by a dataset YAML / CLI, else ConfigError


class ConfigError(ValueError):
    """Malformed, unknown, missing or inconsistent configuration."""


@dataclass
class RunConfig:
    name: str = REQUIRED  # run directory name; CLI --name sets it
    output_root: str = "runs"  # set in the dataset YAMLs via $CGCLIP_RUNS
    seed: int = 1234  # TF-CLIP seed
    device: str = "cuda"


@dataclass
class ClipConfig:
    arch: str = "ViT-B-16"
    weights_path: Optional[str] = "~/.cache/clip/ViT-B-16.pt"  # OpenAI TorchScript archive
    weights_sha256: Optional[str] = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
    random_init: bool = False  # tests only; then weights_path must be null
    vision_width: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    patch_size: int = 16
    stride_size: int = 16
    embed_dim: int = 512
    text_width: int = 512
    text_layers: int = 12
    text_heads: int = 8
    context_length: int = 77
    vocab_size: int = 49408
    grad_checkpointing: bool = False


@dataclass
class TFEConfig:
    enabled: bool = True
    num_queries: int = REQUIRED  # 50 MARS, 15 others (paper Tab S.7)
    num_heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    num_spatial_blocks: int = 1
    detach_input: bool = False  # TFE losses also update the encoder
    ln_on_kv: bool = True


@dataclass
class CMRConfig:
    variant: str = "c"  # "a" concat-SA | "b" SA->CA->FFN | "c" CA->SA->FFN
    num_blocks: int = 2
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    kv_mode: str = "tracklet"  # "tracklet" (per-sample F̂, (B,Y,E) bank) | "batch" (shared, (1,Y,E))
    out_init: str = "zero"  # "zero" | "trunc_normal"
    query: str = "text"  # "text" (CG-CLIP: queries = M_T) | "image" (TF-CLIP SSP baseline: queries = M_I)


@dataclass
class HeadsConfig:
    cls768_branch: bool = False  # TF-CLIP extra BNNeck/CE/triplet on cls768
    frame_ce: bool = False  # TF-CLIP per-frame CE on ẑ_l, added as ce_frame / T


@dataclass
class ModelConfig:
    sie: bool = REQUIRED  # camera embedding on CLS
    sie_coe: float = 1.0
    clip: ClipConfig = field(default_factory=ClipConfig)
    tfe: TFEConfig = field(default_factory=TFEConfig)
    cmr: CMRConfig = field(default_factory=CMRConfig)
    heads: HeadsConfig = field(default_factory=HeadsConfig)


@dataclass
class MemoryConfig:
    type: str = "refined"  # "image" | "text" | "naive" | "refined"  (refined => CMR built)
    update: str = "hard"  # "hard" | "mean" | "none"
    momentum: float = 0.2  # weight of the OLD memory value
    logits: str = "cosine"  # "cosine" | "tfclip_dot"
    temperature: float = 0.05
    denominator: str = "memory"  # "memory" (softmax over Y) | "batch" (literal Eq. 2/10)
    init_sampling: str = "dense"  # "dense" | "rrs_test"
    reinit_each_epoch: bool = False
    cache_dir: Optional[str] = None  # image-memory cache dir; null = always recompute
    text_memory: Optional[str] = REQUIRED  # variant file stem, e.g. "caption_idtext"; null = none
    text_memory_dir: Optional[str] = REQUIRED  # dir holding <variant>.pt; may contain {split_id}
    id_embedding: bool = False  # learnable (Y, E) table added to M_T (Tab S.5)


@dataclass
class LossConfig:
    w_v2m: float = 1.0
    w_tri: float = 1.0
    w_ce: float = 0.25
    label_smooth: float = 0.1  # for ID CE heads
    v2m_label_smooth: float = 0.0  # 0.0 in cosine mode; tfclip_dot ablation sets 0.1
    triplet_margin: float = 0.3
    triplet_distance: str = "cosine"  # "cosine" | "euclidean"


@dataclass
class AugConfig:
    flip_p: float = 0.5
    erasing_p: float = 0.5
    erasing_variant: str = "tfclip_fixed"  # "tfclip_fixed" | "zhong"
    norm: str = "imagenet"  # "imagenet" | "clip"


@dataclass
class DataConfig:
    name: str = REQUIRED
    index_path: str = REQUIRED  # may contain $VARS and {split_id}
    root_override: Optional[str] = None
    split_id: int = 0
    seq_len: int = 8
    height: int = 256
    width: int = 128
    num_instances: int = 4  # K
    num_workers: int = 6
    id_fraction: float = 1.0
    id_fraction_seed: int = 0
    aug: AugConfig = field(default_factory=AugConfig)


@dataclass
class OptimConfig:
    lr: float = 5e-6
    weight_decay: float = REQUIRED  # 1e-4 MARS/iLIDS, 2.5e-4 others (paper Tab S.7)
    weight_decay_bias: float = REQUIRED
    bias_lr_factor: float = 2.0
    large_lr_keys: list[str] = field(default_factory=lambda: ["heads.cls_b_hat"])
    large_lr_factor: float = 10.0
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    warmup_epochs: int = 10
    warmup_factor: float = 0.1
    milestones: list[int] = REQUIRED  # [30,50,70] MARS, [30,50] others
    gamma: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = REQUIRED  # 80 MARS, 60 others
    batch_size: int = 32
    amp_dtype: str = "bf16"  # "bf16" | "fp32"
    iters_per_epoch: Optional[int] = None  # null = one standard PK pass
    log_period: int = 50
    ckpt_period: int = 1
    init_from: Optional[str] = None  # training checkpoint to warm-start backbone./tfe./cmr. from


@dataclass
class EvalConfig:
    period: int = 5  # periodic eval every N epochs (and at the last epoch)
    periodic_mode: str = "rrs_test"  # "rrs_test" | "dense"
    final_mode: str = "dense"
    feat: str = "cat"  # "cat" | "b" | "b_hat" | "cat2048"
    log_all_feats: bool = True
    batch_clips: int = 64
    gallery_includes_query: bool = REQUIRED  # True for MARS (TF-CLIP protocol), False otherwise
    max_rank: int = 50
    eval_best: bool = True  # at the end, also dense-evaluate best.pt


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def load_config(paths: Sequence[str], overrides: Sequence[str] = ()) -> Config:
    """1) For each YAML in order: yaml.safe_load; if it has key "_base_" (str or list of str, relative to that
    file's directory) load those first (recursively) and deep-merge this file on top; deep-merge into the
    accumulator (dicts merge recursively, every other value replaces). 2) Apply each override "a.b.c=VALUE"
    (VALUE parsed with yaml.safe_load; the dotted key must already exist in the dataclass schema). 3) Build the
    dataclasses with config_from_dict. 4) Raise ConfigError listing every field still equal to REQUIRED.
    5) validate(cfg). Return cfg."""

    if isinstance(paths, str) or isinstance(overrides, str):
        raise TypeError("load_config takes sequences of config paths / overrides, not a single str")
    if len(paths) == 0:
        raise ConfigError("load_config needs at least one config file")
    tree: dict = {}
    for path in paths:
        tree = _deep_merge(tree, _load_yaml_tree(path, ()))
    for override in overrides:
        _apply_override(tree, override)
    cfg = config_from_dict(tree)
    missing = _missing_required(cfg, "")
    if missing:
        raise ConfigError(
            f"required config fields not set: {missing} (set them in a dataset YAML or with --set key=value)"
        )
    validate(cfg)
    return cfg


def config_from_dict(d: dict) -> Config:
    """Strict recursive construction using typing.get_type_hints. Unknown key -> ConfigError naming the dotted
    path and the allowed keys. Type checks: bool must be bool; int accepts int (not bool); float accepts int/float;
    str; Optional[X] accepts None; list[X] accepts list (elements checked). Nested dataclasses from dicts.
    Values equal to REQUIRED pass through unchecked (load_config reports them)."""

    return _build_dataclass(Config, d, "")


def config_to_dict(cfg: Config) -> dict:
    """dataclasses.asdict(cfg)."""

    return dataclasses.asdict(cfg)


def save_config(cfg: Config, path: str) -> None:
    """yaml.safe_dump(config_to_dict(cfg), sort_keys=False)."""

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)


def expand_path(p: str, split_id: Optional[int] = None) -> str:
    """os.path.expandvars then expanduser; then if '{split_id}' in p: p.format(split_id=split_id) (split_id must
    not be None). Raise ConfigError if a '$' remains (unset env var)."""

    out = os.path.expanduser(os.path.expandvars(p))
    if "{split_id}" in out:
        if split_id is None:
            raise ConfigError(f"path {p!r} contains '{{split_id}}' but split_id is None")
        out = out.format(split_id=split_id)
    if "$" in out:
        raise ConfigError(f"path {p!r} expands to {out!r}, which still contains '$' (unset environment variable?)")
    return out


def text_memory_path(cfg: Config) -> Optional[str]:
    """None if cfg.memory.text_memory is None, else
    expand_path(os.path.join(cfg.memory.text_memory_dir, cfg.memory.text_memory + '.pt'), cfg.data.split_id)."""

    if cfg.memory.text_memory is None:
        return None
    if cfg.memory.text_memory_dir is None:
        raise ConfigError(f"memory.text_memory is {cfg.memory.text_memory!r} but memory.text_memory_dir is null")
    return expand_path(os.path.join(cfg.memory.text_memory_dir, cfg.memory.text_memory + ".pt"), cfg.data.split_id)


def run_dir(cfg: Config) -> str:
    """expand_path(os.path.join(cfg.run.output_root, cfg.run.name))."""

    return expand_path(os.path.join(cfg.run.output_root, cfg.run.name))


def validate(cfg: Config) -> None:
    """Raise ConfigError on the first violated rule V1..V21."""

    m, mo, cmr, tfe, clip = cfg.memory, cfg.model, cfg.model.cmr, cfg.model.tfe, cfg.model.clip
    d, tr, ev = cfg.data, cfg.train, cfg.eval

    _rule(
        "V1",
        m.type in ("image", "text", "naive", "refined"),
        f"memory.type must be one of image|text|naive|refined, got {m.type!r}",
    )
    needs_text = m.type in ("text", "naive") or (m.type == "refined" and cmr.query == "text")
    _rule(
        "V2",
        not needs_text or m.text_memory is not None or m.id_embedding,
        f"memory.type={m.type!r} (model.cmr.query={cmr.query!r}) needs memory.text_memory or memory.id_embedding; "
        f"got text_memory=None, id_embedding=False",
    )
    _rule(
        "V3",
        m.type != "image" or (m.text_memory is None and not m.id_embedding),
        f"memory.type='image' would silently ignore text settings: text_memory={m.text_memory!r}, "
        f"id_embedding={m.id_embedding}",
    )
    _rule("V4", m.update in ("hard", "mean", "none"), f"memory.update must be one of hard|mean|none, got {m.update!r}")
    _rule(
        "V4",
        m.type != "text" or m.update == "none",
        f"memory.type='text' has no image memory to update; memory.update must be 'none', got {m.update!r}",
    )
    _rule("V5", m.logits in ("cosine", "tfclip_dot"), f"memory.logits must be cosine|tfclip_dot, got {m.logits!r}")
    _rule(
        "V5",
        m.logits != "tfclip_dot" or (m.update == "none" and m.type in ("image", "refined")),
        f"memory.logits='tfclip_dot' requires memory.update='none' and memory.type in image|refined; "
        f"got update={m.update!r}, type={m.type!r}",
    )
    _rule("V6", m.denominator in ("memory", "batch"), f"memory.denominator must be memory|batch, got {m.denominator!r}")
    _rule(
        "V6",
        m.denominator != "batch" or m.type != "refined" or cmr.kv_mode == "batch",
        f"memory.denominator='batch' with memory.type='refined' requires model.cmr.kv_mode='batch', "
        f"got {cmr.kv_mode!r}",
    )
    _rule(
        "V6",
        m.denominator != "batch" or (m.logits == "cosine" and cfg.loss.v2m_label_smooth == 0.0),
        f"memory.denominator='batch' is the literal cosine Eq. 2/10: it requires memory.logits='cosine' and "
        f"loss.v2m_label_smooth=0.0, got logits={m.logits!r}, v2m_label_smooth={cfg.loss.v2m_label_smooth}",
    )
    _rule("V7", cmr.variant in ("a", "b", "c"), f"model.cmr.variant must be a|b|c, got {cmr.variant!r}")
    _rule("V7", cmr.num_blocks >= 1, f"model.cmr.num_blocks must be >= 1, got {cmr.num_blocks}")
    _rule("V7", cmr.kv_mode in ("tracklet", "batch"), f"model.cmr.kv_mode must be tracklet|batch, got {cmr.kv_mode!r}")
    _rule(
        "V7",
        cmr.out_init in ("zero", "trunc_normal"),
        f"model.cmr.out_init must be zero|trunc_normal, got {cmr.out_init!r}",
    )
    _rule(
        "V7",
        cmr.num_heads >= 1 and clip.embed_dim % cmr.num_heads == 0,
        f"model.clip.embed_dim={clip.embed_dim} not divisible by model.cmr.num_heads={cmr.num_heads}",
    )
    _rule("V8", tfe.num_queries >= 1, f"model.tfe.num_queries must be >= 1, got {tfe.num_queries}")
    _rule(
        "V8",
        tfe.num_heads >= 1 and clip.vision_width % tfe.num_heads == 0,
        f"model.clip.vision_width={clip.vision_width} not divisible by model.tfe.num_heads={tfe.num_heads}",
    )
    _rule("V8", tfe.num_spatial_blocks >= 1, f"model.tfe.num_spatial_blocks must be >= 1, got {tfe.num_spatial_blocks}")
    _rule(
        "V9",
        d.num_instances >= 1 and tr.batch_size % d.num_instances == 0 and tr.batch_size // d.num_instances >= 2,
        f"train.batch_size={tr.batch_size} must be a multiple of data.num_instances={d.num_instances} "
        f"with at least 2 identities per batch",
    )
    _rule("V10", not mo.heads.frame_ce or tfe.enabled, "model.heads.frame_ce=true requires model.tfe.enabled=true")
    _rule("V11", ev.feat in ("cat", "b", "b_hat", "cat2048"), f"eval.feat must be cat|b|b_hat|cat2048, got {ev.feat!r}")
    _rule(
        "V11",
        ev.feat not in ("b_hat", "cat2048") or tfe.enabled,
        f"eval.feat={ev.feat!r} requires model.tfe.enabled=true",
    )
    _rule(
        "V12",
        clip.random_init == (clip.weights_path is None),
        f"model.clip.random_init={clip.random_init} must be true exactly when model.clip.weights_path is null "
        f"(got weights_path={clip.weights_path!r})",
    )
    _rule("V13", tr.amp_dtype in ("bf16", "fp32"), f"train.amp_dtype must be bf16|fp32, got {tr.amp_dtype!r}")
    _rule(
        "V14",
        d.aug.erasing_variant in ("tfclip_fixed", "zhong"),
        f"data.aug.erasing_variant must be tfclip_fixed|zhong, got {d.aug.erasing_variant!r}",
    )
    _rule("V14", d.aug.norm in ("imagenet", "clip"), f"data.aug.norm must be imagenet|clip, got {d.aug.norm!r}")
    _rule(
        "V15",
        ev.periodic_mode in ("rrs_test", "dense"),
        f"eval.periodic_mode must be rrs_test|dense, got {ev.periodic_mode!r}",
    )
    _rule(
        "V15", ev.final_mode in ("rrs_test", "dense"), f"eval.final_mode must be rrs_test|dense, got {ev.final_mode!r}"
    )
    _rule("V16", 0.0 < d.id_fraction <= 1.0, f"data.id_fraction must be in (0, 1], got {d.id_fraction}")
    _rule(
        "V17",
        m.init_sampling in ("dense", "rrs_test"),
        f"memory.init_sampling must be dense|rrs_test, got {m.init_sampling!r}",
    )
    ms = cfg.optim.milestones
    _rule("V18", all(a < b for a, b in zip(ms, ms[1:])), f"optim.milestones must be strictly increasing, got {ms}")
    _rule("V18", all(x < tr.epochs for x in ms), f"optim.milestones {ms} must all be < train.epochs={tr.epochs}")
    _rule(
        "V18",
        cfg.optim.warmup_epochs < tr.epochs,
        f"optim.warmup_epochs={cfg.optim.warmup_epochs} must be < train.epochs={tr.epochs}",
    )
    _rule("V19", d.seq_len >= 1, f"data.seq_len must be >= 1, got {d.seq_len}")
    _rule(
        "V19",
        cfg.loss.triplet_distance in ("cosine", "euclidean"),
        f"loss.triplet_distance must be cosine|euclidean, got {cfg.loss.triplet_distance!r}",
    )
    _rule(
        "V20",
        tr.iters_per_epoch is None or tr.iters_per_epoch >= 1,
        f"train.iters_per_epoch must be null or >= 1, got {tr.iters_per_epoch}",
    )
    _rule("V20", ev.period >= 1, f"eval.period must be >= 1, got {ev.period}")
    _rule("V21", cmr.query in ("text", "image"), f"model.cmr.query must be text|image, got {cmr.query!r}")
    _rule(
        "V21",
        cmr.query != "image" or (m.type == "refined" and m.text_memory is None and not m.id_embedding),
        f"model.cmr.query='image' requires memory.type='refined', text_memory=null, id_embedding=false; "
        f"got type={m.type!r}, text_memory={m.text_memory!r}, id_embedding={m.id_embedding}",
    )


def _rule(rule: str, ok: bool, msg: str) -> None:
    if not ok:
        raise ConfigError(f"{rule}: {msg}")


def _deep_merge(base: dict, top: dict) -> dict:
    out = dict(base)
    for key, value in top.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml_tree(path: str, chain: tuple[str, ...]) -> dict:
    path = os.path.abspath(path)
    if path in chain:
        raise ConfigError(f"_base_ cycle: {' -> '.join(chain + (path,))}")
    with open(path, "r", encoding="utf-8") as f:
        tree = yaml.safe_load(f)
    if not isinstance(tree, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(tree).__name__}")
    if "_base_" not in tree:
        return tree
    tree = dict(tree)
    bases = tree.pop("_base_")
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(b, str) for b in bases):
        raise ConfigError(f"{path}: _base_ must be a str or a list of str, got {bases!r}")
    acc: dict = {}
    for base in bases:
        acc = _deep_merge(acc, _load_yaml_tree(os.path.join(os.path.dirname(path), base), chain + (path,)))
    return _deep_merge(acc, tree)


def _field_names(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def _apply_override(tree: dict, override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"override {override!r} must have the form a.b.c=VALUE")
    key, raw = override.split("=", 1)
    parts = key.strip().split(".")
    cls: type = Config
    for i, part in enumerate(parts):
        allowed = _field_names(cls)
        if part not in allowed:
            raise ConfigError(
                f"override {override!r}: unknown key '{'.'.join(parts[: i + 1])}'; "
                f"allowed keys under '{'.'.join(parts[:i]) or '<root>'}': {allowed}"
            )
        hint = typing.get_type_hints(cls)[part]
        if i < len(parts) - 1:
            if not dataclasses.is_dataclass(hint):
                raise ConfigError(f"override {override!r}: '{'.'.join(parts[: i + 1])}' is a value, not a section")
            cls = hint
    value = yaml.safe_load(raw)
    node = tree
    for part in parts[:-1]:
        if part not in node:
            node[part] = {}
        elif not isinstance(node[part], dict):
            raise ConfigError(f"override {override!r}: '{part}' is {node[part]!r} in the loaded YAML, not a mapping")
        node = node[part]
    last = parts[-1]
    if last in node and isinstance(node[last], dict) and isinstance(value, dict):
        node[last] = _deep_merge(node[last], value)
    else:
        node[last] = value


def _build_dataclass(cls: type, d: Any, prefix: str) -> Any:
    where = prefix or "<root>"
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}, got {type(d).__name__} {d!r}")
    names = _field_names(cls)
    unknown = [k for k in d if k not in names]
    if unknown:
        dotted = [f"{prefix}.{k}" if prefix else str(k) for k in unknown]
        raise ConfigError(f"unknown config key(s) {dotted}; allowed keys under '{where}': {names}")
    hints = typing.get_type_hints(cls)
    kwargs = {
        name: _coerce(hints[name], d[name], f"{prefix}.{name}" if prefix else name) for name in names if name in d
    }
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, path: str) -> Any:
    if isinstance(value, str) and value == REQUIRED:
        return value
    if dataclasses.is_dataclass(hint):
        return _build_dataclass(hint, value, path)
    origin = typing.get_origin(hint)
    if origin is typing.Union:
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(args) != 1:
            raise TypeError(f"{path}: unsupported annotation {hint!r}")
        return None if value is None else _coerce(args[0], value, path)
    if origin is list:
        (elem,) = typing.get_args(hint)
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__} {value!r}")
        return [_coerce(elem, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected bool, got {type(value).__name__} {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected int, got {type(value).__name__} {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            hint_msg = " (YAML 1.1 floats need a dot: write 1.0e-4, not 1e-4)" if isinstance(value, str) else ""
            raise ConfigError(f"{path}: expected float, got {type(value).__name__} {value!r}{hint_msg}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected str, got {type(value).__name__} {value!r}")
        return value
    raise TypeError(f"{path}: unsupported annotation {hint!r}")


def _missing_required(obj: Any, prefix: str) -> list[str]:
    out: list[str] = []
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        path = f"{prefix}.{f.name}" if prefix else f.name
        if dataclasses.is_dataclass(value):
            out.extend(_missing_required(value, path))
        elif isinstance(value, str) and value == REQUIRED:
            out.append(path)
    return out
