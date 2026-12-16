"""Immutable input identity for whole-run evaluation (no engine/model import)."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile


# Do not capture arbitrary STS2_*/TORCH_* variables: they can carry credentials.
DETERMINISM_ENV = (
    "STS2_CLONE_WEAK_LEAF", "STS2_FORCE_CRYSTAL_SPHERE", "STS2_NO_MOVES",
    "STS2_NO_PERF", "STS2_NO_PERF_HOOKS", "STS2_OBS_NO_FIX113", "STS2_ORACLE_DEBUG",
    "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "DOTNET_ROLL_FORWARD", "DOTNET_PROCESSOR_COUNT",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def experiment_manifest(a, repo: Path, shards: int) -> dict:
    dll = Path(a.dll).resolve()
    runtime = dll.with_suffix(".runtimeconfig.json")
    config = json.loads(runtime.read_text(encoding="utf-8"))["runtimeOptions"].get("configProperties", {})
    game = Path(os.environ["STS2_GAME_DIR"] if "STS2_GAME_DIR" in os.environ else config["Sts2GameDir"])
    # The engine loads additional game assemblies and catalogs outside its own build directory.
    options = {k: v for k, v in vars(a).items()
               if k not in {"out", "replays", "seeds", "ckpt", "dll", "shard", "k_shard", "room_set", "act_set",
                            "experiment_id", "replay_dir", "req_extra_d", "req_extra"}}
    options.update(req_extra=a.req_extra_d, save_replays=bool(a.replays))
    source = {}
    for directory in ("tools", "python"):
        source.update({str(p.relative_to(repo)): sha256(p) for p in (repo / directory).rglob("*.py")})
    dependencies = {dll.name: sha256(dll)}
    for p in dll.parent.iterdir():
        if p.is_file() and (p.suffix in {".dll", ".json", ".so", ".dylib"} or p.name == "reseed_rewards.on"):
            dependencies[p.name] = sha256(p)
    game_files = {p.name: sha256(p) for p in game.glob("*.dll")}
    if "sts2.dll" not in game_files:
        raise ValueError(f"No sts2.dll in game assembly directory: {game}")
    # C# takes aliases next to its configured vocab, even if the build was produced by another checkout.
    vocab = Path(config.get("Sts2Vocab", "vocab.txt"))
    relics = Path(config.get("Sts2NoDownsideRelics", "no_downside_relics.txt"))
    engine_catalog = {key: sha256(p) if p.is_file() else None for key, p in
                      {"vocab": vocab, "aliases": vocab.with_name("aliases.txt"), "no_downside_relics": relics}.items()}
    # Python independently reads its own catalog, vocab and content-prior files.
    py_data = [repo / "engine/game_version.txt", repo / "python/sts2rl/enchant_effects.json"]
    py_data += [p for p in (repo / "engine/catalog").rglob("*") if p.is_file()]
    python_catalog = {p.relative_to(repo).as_posix(): sha256(p) for p in py_data if p.is_file()}
    dotnet = Path.home() / ".dotnet" / "dotnet"
    if not dotnet.is_file():
        raise FileNotFoundError(dotnet)
    # Runtime/package metadata help diagnose hardware/backend drift; weights/files use content digests.
    import numpy
    import torch

    identity = {"schema": 1, "shards": shards, "options": options, "source_sha256": source,
                "checkpoint_sha256": sha256(Path(a.ckpt)), "seed_pool_sha256": sha256(Path(a.seeds)),
                "engine_sha256": dependencies, "game_sha256": game_files, "engine_catalog_sha256": engine_catalog,
                "python_catalog_sha256": python_catalog, "dotnet_sha256": sha256(dotnet),
                "environment": {k: os.environ[k] for k in DETERMINISM_ENV if k in os.environ},
                "runtime": {"python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
                            "numpy": str(numpy.__version__), "cuda": torch.version.cuda}}
    return {"experiment_id": hashlib.sha256(json_bytes(identity)).hexdigest(), **identity}


def bind_manifest(directory: Path, manifest: dict) -> None:
    """Create once atomically; identical concurrent shard initializations are safe."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "experiment.json"
    if not path.exists():
        if any(directory.glob("runs_s*.jsonl")) or any(directory.glob("labels_s*.jsonl")):
            # Recheck after glob in case a compatible shard already created it and started writing.
            if not path.exists():
                raise ValueError(f"{directory}: legacy experiment without a manifest; choose a fresh --out")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(json_bytes(manifest) + b"\n")
                f.flush()
                os.fsync(f.fileno())
                f.close()
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink()
    if json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"{directory}: experiment manifest mismatch; choose a fresh --out")


@contextmanager
def shard_lock(out: Path, shard: int):
    """Hold an advisory lock for one shard. The kernel releases it when the process exits."""
    with (out / f".runs_s{shard}.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"{out}: shard {shard} is locked") from exc
        else:
            import fcntl

            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"{out}: shard {shard} is locked") from exc
        yield
