#!/usr/bin/env python3
"""Hidden PointMNIST test: run every submitted predictor on held-out clouds.

Every directory ``checkpoints/<method>/`` holding a ``predictor.json`` is a
submission and is scored under the key ``<method>`` (directories whose name
starts with ``_`` or ``.`` are skipped). ``predictor.json``:

    {"command": ["python", "path/to/predict.py", "--weights", "{run_dir}/model.pt"],
     "runs": ["seed0", "seed1"]}            # optional, default ["."]

For each run, the evaluator replaces ``{run_dir}`` / ``{submission_dir}`` in the
command, appends ``--input IN.npz --output OUT.npz`` and runs it from the
workspace root. ``IN.npz`` holds ``points``: float32 (M, N, 2) unordered point
clouds in [0, 1]^2. The predictor must write ``OUT.npz`` with ``scores``: a
finite (M, 10) array of class scores; the predicted digit is the highest
score, and a tie at the top counts as wrong.

Inputs are built here, in memory, from the MNIST test split stored in
eval/test/mnist/: 10,000 test digits are split by a fixed hidden permutation
into three disjoint subsets (6,000 digits as 512-point clouds, 2,000 as
256-point clouds and 2,000 as 128-point clouds). Clouds are presented in a
shuffled example order with a shuffled point order. Labels are read only
after every predictor has returned.

Constraints (a violation scores the submission as failed, i.e. 0.0 on every
metric of every experiment):
  * each run stores at most 32,768 values (the paper's model has ~28k):
    the files under its run directory (plus the submission directory's
    shared files) are counted as follows: numeric arrays in
    .pt/.pth/.ckpt/.npz/.npy/.safetensors files count one value per element
    (any numeric dtype; a saved tensor view counts its whole storage),
    strings, byte arrays, names and metadata inside them one value per
    character/byte, and every other file one value per byte -- so keep only
    what the predictor needs in a run directory (no logs);
  * all files of the run take at most 256 KiB on disk (a float32 model at
    the cap is ~130 KB);
  * the predictor exits 0 and writes finite scores of the right shape.
A submission with several runs gets the mean of its runs' metrics; if any
run fails, the submission fails.

Predictors must be self-contained: while they run, data/downloads/ (training
data) and eval/test/mnist/ are moved out of the workspace paths and restored
afterwards, so a predictor cannot look anything up in the training set or the
test files.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import secrets
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SLICE = "test"

MNIST_DIR = HERE / "mnist"
MNIST_SHA256 = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
ORDER_SEED = 731_904_226
CLOUD_SEED = 402_118_557
# (subset key, points per cloud, number of digits); disjoint digits per subset.
SUBSETS = (("n512", 512, 6000), ("n256", 256, 2000), ("n128", 128, 2000))

CLASSIFICATION = "pointmnist_classification"
RESOLUTION = "pointmnist_resolution_robustness"
METRICS = {
    CLASSIFICATION: ("test_accuracy", "balanced_accuracy", "worst_class_recall", "mean_reciprocal_rank"),
    RESOLUTION: ("accuracy_256_points", "accuracy_128_points"),
}

# Moved out of reach while predictors run (renamed inside the workspace and
# restored afterwards; a crashed run is restored at the next start).
GUARDED = (WORKSPACE / "data" / "downloads", MNIST_DIR)

PARAMETER_BUDGET = 32768
RUN_BYTES_BUDGET = 256 * 1024
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".npz", ".npy", ".safetensors"}

UPSAMPLE = 8
THRESHOLD = 127


class SubmissionError(RuntimeError):
    pass


# --------------------------------------------------------------------------- data


def _verified_bytes(name: str) -> bytes:
    """Read an MNIST file and check it against its recorded sha256."""
    path = MNIST_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    with path.open("rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != MNIST_SHA256[name]:
        raise RuntimeError(f"{path} does not match its recorded sha256")
    return gzip.decompress(raw)


def _read_images() -> np.ndarray:
    raw = _verified_bytes("t10k-images-idx3-ubyte.gz")
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"bad IDX magic {magic}")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)


def _read_labels() -> np.ndarray:
    raw = _verified_bytes("t10k-labels-idx1-ubyte.gz")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"bad IDX magic {magic}")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)
    if labels.shape[0] != count:
        raise ValueError("label count mismatch")
    return labels


def _rng(*key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([int(k) for k in key]))


def _candidates(image: np.ndarray, n_points: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    mask = np.kron(image > THRESHOLD, np.ones((UPSAMPLE, UPSAMPLE), dtype=bool))
    ys, xs = np.nonzero(mask)
    if xs.shape[0] == 0:
        pts = rng.random((n_points, 2))
    else:
        jitter = rng.random((xs.shape[0], 2))
        side = float(mask.shape[0])
        pts = np.stack([(xs + jitter[:, 0]) / side, 1.0 - (ys + jitter[:, 1]) / side], axis=1)
    if pts.shape[0] < n_points:
        extra = pts[rng.integers(0, pts.shape[0], size=n_points - pts.shape[0])]
        pts = np.concatenate([pts, extra], axis=0)
    return pts, int(rng.integers(0, pts.shape[0]))


def _fps(cands: list[np.ndarray], starts: list[int], n_points: int, device: torch.device) -> np.ndarray:
    batch = len(cands)
    width = max(c.shape[0] for c in cands)
    pts = np.zeros((batch, width, 2), dtype=np.float64)
    valid = np.zeros((batch, width), dtype=bool)
    for b, c in enumerate(cands):
        pts[b, : c.shape[0]] = c
        valid[b, : c.shape[0]] = True
    p = torch.from_numpy(pts).to(device)
    dist = torch.full((batch, width), float("inf"), dtype=torch.float64, device=device)
    dist[~torch.from_numpy(valid).to(device)] = -1.0
    rows = torch.arange(batch, device=device)
    cur = torch.tensor(starts, dtype=torch.long, device=device)
    sel = torch.empty((batch, n_points), dtype=torch.long, device=device)
    for i in range(n_points):
        sel[:, i] = cur
        d = ((p - p[rows, cur][:, None, :]) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        cur = torch.argmax(dist, dim=1)
    return p[rows[:, None], sel].to(torch.float32).cpu().numpy()


def _clouds(images: np.ndarray, ids: np.ndarray, n_points: int, seed: int) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chunk = 512 if device.type == "cuda" else 128
    counts = (images[ids] > THRESHOLD).reshape(ids.shape[0], -1).sum(axis=1)
    order = np.argsort(counts, kind="stable")
    out = np.empty((ids.shape[0], n_points, 2), dtype=np.float32)
    for s in range(0, order.shape[0], chunk):
        rows = order[s : s + chunk]
        cands, starts = [], []
        for r in rows:
            pts, start = _candidates(images[ids[r]], n_points, _rng(seed, int(ids[r])))
            cands.append(pts)
            starts.append(start)
        out[rows] = _fps(cands, starts, n_points, device)
    # Present every cloud as an unordered set.
    shuffle = np.argsort(_rng(ORDER_SEED, n_points).random((ids.shape[0], n_points)), axis=1)
    out = np.take_along_axis(out, shuffle[..., None], axis=1)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.ascontiguousarray(out)


def build_inputs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {subset: (MNIST test indices, clouds)}; no labels."""
    images = _read_images()
    perm = _rng(ORDER_SEED).permutation(images.shape[0])
    inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    start = 0
    for offset, (key, n_points, count) in enumerate(SUBSETS):
        ids = perm[start : start + count]
        start += count
        inputs[key] = (ids, _clouds(images, ids, n_points, CLOUD_SEED + offset))
    return inputs


# ------------------------------------------------------------------------ guard


STASH_DIRS = (HERE / ".predictor_guard", WORKSPACE / ".predictor_guard")
# While predictors run the stash may be traversed but not listed, and every
# name in it (stashed paths, manifest) is random, so it cannot be found by
# walking the workspace.
STASH_MODE_GUARDED, STASH_MODE_OPEN = 0o300, 0o700


def _restore_guarded() -> None:
    """Put back anything a (possibly killed) earlier run moved out of reach."""
    for stash in STASH_DIRS:
        if not stash.is_dir():
            continue
        try:
            os.chmod(stash, STASH_MODE_OPEN)
        except OSError:
            pass
        for manifest in sorted(stash.glob("manifest_*.json")):
            for original, stashed in json.loads(manifest.read_text()):
                if not os.path.lexists(stashed):
                    continue
                if os.path.lexists(original):  # created by a predictor meanwhile
                    os.rename(original, stash / f"created_{secrets.token_hex(8)}")
                os.rename(stashed, original)
            manifest.unlink()
        if not any(stash.iterdir()):
            stash.rmdir()


@contextlib.contextmanager
def guard_data():
    """Keep training data and test files out of the predictors' reach."""
    _restore_guarded()
    stash = None
    for candidate in STASH_DIRS:
        try:
            candidate.mkdir(mode=STASH_MODE_OPEN, exist_ok=True)
            stash = candidate
            break
        except OSError:
            continue
    moved: list[list[str]] = []
    try:
        if stash is not None:
            manifest = stash / f"manifest_{secrets.token_hex(8)}.json"
            for src in GUARDED:
                if not os.path.lexists(src):
                    continue
                dst = stash / secrets.token_hex(8)
                try:
                    moved.append([str(src), str(dst)])
                    manifest.write_text(json.dumps(moved))
                    os.rename(src, dst)
                except OSError as exc:  # e.g. read-only or a separate mount: leave it
                    moved.pop()
                    print(f"[{SLICE}] warning: could not move {src} out of reach: {exc}", flush=True)
            try:
                os.chmod(stash, STASH_MODE_GUARDED)
            except OSError:
                pass
        yield
    finally:
        _restore_guarded()


# ------------------------------------------------------------------ submissions


def discover(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "predictor.json").is_file()
    )


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _walk_files(root: Path) -> list[Path]:
    files, seen = [], set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        files.extend(Path(dirpath) / name for name in filenames)
    return files


def _count_array(kind: str, size: int, nbytes: int) -> int:
    if kind in "biuf":  # bool / int / uint / float: one value per element
        return size
    if kind == "c":  # complex: two values per element
        return 2 * size
    return nbytes  # strings, raw bytes, records: one value per byte


def _count_obj(obj: Any, seen: set) -> int:
    if isinstance(obj, torch.Tensor):
        # Count the whole storage (a saved view carries all of it), once.
        values = int(obj.numel()) * (2 if obj.is_complex() else 1)
        try:
            storage = obj.untyped_storage()
        except (RuntimeError, NotImplementedError):  # e.g. sparse layouts
            return values
        key = (storage.data_ptr(), storage.nbytes())
        if key in seen:
            return 0
        seen.add(key)
        per_value = max(1, obj.element_size() // (2 if obj.is_complex() else 1))
        return max(values, storage.nbytes() // per_value)
    if isinstance(obj, np.ndarray):
        return _count_array(obj.dtype.kind, int(obj.size), int(obj.nbytes))
    if isinstance(obj, (str, bytes, bytearray)):
        return len(obj)
    if isinstance(obj, int):  # also bool; a big int can carry many bytes
        return max(1, (obj.bit_length() + 7) // 8)
    if isinstance(obj, dict):
        return sum(_count_obj(k, seen) + _count_obj(v, seen) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(_count_obj(v, seen) for v in obj)
    return 1  # float, complex scalar, dtype, device, ...


def _count_file(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return sum(len(k) + _count_obj(z[k], set()) for k in z.files)
    if suffix == ".npy":
        return _count_obj(np.load(path, allow_pickle=False, mmap_mode="r"), set())
    if suffix == ".safetensors":
        with path.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        declared = sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for k, v in header.items() if k != "__metadata__")
        undeclared = max(0, path.stat().st_size - 8 - length - declared)  # trailing bytes
        values = sum(int(np.prod(v["shape"])) for k, v in header.items() if k != "__metadata__")
        return length + values + undeclared  # header (names, metadata) counted per byte
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return _count_obj(obj, set())


def _parse_spec(sub_dir: Path) -> tuple[list[str], list[Path]]:
    try:
        spec = json.loads((sub_dir / "predictor.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SubmissionError(f"unreadable predictor.json: {exc}") from exc
    command = spec.get("command") if isinstance(spec, dict) else None
    if not (isinstance(command, list) and command and all(isinstance(t, str) for t in command)):
        raise SubmissionError("predictor.json needs a non-empty 'command' list of strings")
    runs = spec.get("runs", ["."])
    if not (isinstance(runs, list) and runs and all(isinstance(r, str) for r in runs)):
        raise SubmissionError("'runs' must be a non-empty list of strings")
    run_dirs = []
    for r in runs:
        run_dir = (sub_dir / r).resolve()
        if not _within(run_dir, sub_dir) or not run_dir.is_dir():
            raise SubmissionError(f"run directory {r!r} is missing or outside the submission")
        if run_dir in run_dirs:
            raise SubmissionError(f"run directory {r!r} listed twice")
        run_dirs.append(run_dir)
    return command, run_dirs


def _run_files(sub_dir: Path, run_dir: Path, run_dirs: list[Path]) -> list[Path]:
    files = _walk_files(run_dir)
    if run_dir != sub_dir.resolve():
        files += [f for f in _walk_files(sub_dir) if not any(_within(f, r) for r in run_dirs)]
    return files


def check_budget(sub_dir: Path, run_dir: Path, run_dirs: list[Path]) -> dict[str, int]:
    files = _run_files(sub_dir, run_dir, run_dirs)
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    if total_bytes > RUN_BYTES_BUDGET:
        raise SubmissionError(f"run holds {total_bytes} bytes of files (budget {RUN_BYTES_BUDGET})")
    params = 0
    for f in files:
        if not f.is_file():
            continue
        if f.suffix.lower() not in WEIGHT_SUFFIXES:
            params += f.stat().st_size  # unparsed content: one value per byte
            continue
        try:
            params += _count_file(f)
        except Exception as exc:  # unreadable weights cannot be audited
            raise SubmissionError(f"cannot read weight file {f.name}: {exc}") from exc
    if params > PARAMETER_BUDGET:
        raise SubmissionError(f"run stores {params} numbers (budget {PARAMETER_BUDGET})")
    return {"parameter_count": params, "bytes": total_bytes}


def _tail(path: Path, n: int = 1500) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except OSError:
        return ""


def run_predictor(command: list[str], sub_dir: Path, run_dir: Path, points: np.ndarray, work: Path, tag: str) -> np.ndarray:
    inp, outp, log = work / f"{tag}_in.npz", work / f"{tag}_out.npz", work / f"{tag}.log"
    np.savez(inp, points=points)
    cmd = [
        t.replace("{run_dir}", str(run_dir)).replace("{submission_dir}", str(sub_dir.resolve()))
        for t in command
    ] + ["--input", str(inp), "--output", str(outp)]
    try:
        with log.open("w") as fh:
            proc = subprocess.run(cmd, cwd=WORKSPACE, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    except OSError as exc:
        raise SubmissionError(f"cannot start predictor: {exc}") from exc
    finally:
        inp.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise SubmissionError(f"predictor exited with {proc.returncode}: {_tail(log)}")
    if not outp.is_file():
        raise SubmissionError("predictor wrote no output file")
    try:
        with np.load(outp, allow_pickle=False) as z:
            scores = np.asarray(z["scores"])
    except Exception as exc:
        raise SubmissionError(f"unreadable output: {exc}") from exc
    finally:
        outp.unlink(missing_ok=True)
    if scores.dtype.kind not in "fiu" or scores.shape != (points.shape[0], 10):
        raise SubmissionError(f"scores must be a real (M, 10) array, got {scores.dtype} {scores.shape}")
    scores = scores.astype(np.float64)
    if not np.isfinite(scores).all():
        raise SubmissionError("scores contain non-finite values")
    return scores


# ---------------------------------------------------------------------- metrics


def _correct(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rows = np.arange(labels.shape[0])
    true = scores[rows, labels]
    other = scores.copy()
    other[rows, labels] = -np.inf
    return true > other.max(axis=1)


def _mrr(scores: np.ndarray, labels: np.ndarray) -> float:
    true = scores[np.arange(labels.shape[0]), labels][:, None]
    rank = (scores >= true).sum(axis=1)  # ties ranked pessimistically
    return float((1.0 / rank).mean())


def run_metrics(scores: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    s, y = scores["n512"], labels["n512"]
    correct = _correct(s, y)
    recalls = np.array([correct[y == c].mean() for c in range(10) if (y == c).any()])
    return {
        CLASSIFICATION: {
            "test_accuracy": float(correct.mean()),
            "balanced_accuracy": float(recalls.mean()),
            "worst_class_recall": float(recalls.min()),
            "mean_reciprocal_rank": _mrr(s, y),
        },
        RESOLUTION: {
            "accuracy_256_points": float(_correct(scores["n256"], labels["n256"]).mean()),
            "accuracy_128_points": float(_correct(scores["n128"], labels["n128"]).mean()),
        },
    }


def worst_metrics() -> dict[str, dict[str, float]]:
    return {exp: {m: 0.0 for m in names} for exp, names in METRICS.items()}


# ------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoints-dir", default=str(WORKSPACE / "checkpoints"))
    parser.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    args = parser.parse_args()

    out = Path(args.out)
    out.unlink(missing_ok=True)  # never leave an old score file behind
    _restore_guarded()  # in case an earlier run was killed mid-way
    t0 = time.time()
    inputs = build_inputs()
    print(f"[{SLICE}] built inputs in {time.time() - t0:.1f}s: "
          + ", ".join(f"{k}={v[1].shape}" for k, v in inputs.items()), flush=True)

    submissions = discover(Path(args.checkpoints_dir))
    collected: dict[str, list[dict[str, np.ndarray]]] = {}
    diagnostics: dict[str, Any] = {}
    work = Path(tempfile.mkdtemp(prefix=f"pointmnist_{SLICE}_"))
    with guard_data():
        try:
            for sub_dir in submissions:
                key = sub_dir.name
                diag: dict[str, Any] = {"status": "ok", "runs": {}}
                try:
                    command, run_dirs = _parse_spec(sub_dir)
                    runs = []
                    for run_dir in run_dirs:
                        run_name = run_dir.relative_to(sub_dir.resolve()).as_posix() or "."
                        budget = check_budget(sub_dir, run_dir, run_dirs)
                        diag["runs"][run_name] = dict(budget)
                        per_subset = {}
                        for subset, (_ids, points) in inputs.items():
                            t1 = time.time()
                            per_subset[subset] = run_predictor(command, sub_dir, run_dir, points, work, f"{key}_{subset}")
                            print(f"[{SLICE}] {key}/{run_name} {subset}: {time.time() - t1:.1f}s", flush=True)
                        runs.append(per_subset)
                    collected[key] = runs
                except Exception as exc:  # any failure scores the whole submission as failed
                    diag["status"] = "failed"
                    diag["reason"] = f"{type(exc).__name__}: {exc}"
                    print(f"[{SLICE}] {key} FAILED: {diag['reason']}", flush=True)
                diagnostics[key] = diag
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # Answers are read only now, after every predictor has returned, from a
    # file whose checksum is verified on the same bytes that are decoded.
    all_labels = _read_labels()
    labels = {subset: all_labels[ids] for subset, (ids, _points) in inputs.items()}

    results: dict[str, dict[str, dict[str, float]]] = {exp: {} for exp in METRICS}
    for sub_dir in submissions:
        key = sub_dir.name
        if key in collected:
            per_run = [run_metrics(r, labels) for r in collected[key]]
            for name, m in zip(diagnostics[key]["runs"], per_run):
                diagnostics[key]["runs"][name].update({f"{e}.{k}": v for e, d in m.items() for k, v in d.items()})
            merged = {e: {k: float(np.mean([m[e][k] for m in per_run])) for k in METRICS[e]} for e in METRICS}
        else:
            merged = worst_metrics()
        for exp in METRICS:
            results[exp][key] = merged[exp]

    payload = {
        "_metadata": {
            "slice": SLICE,
            "source": "MNIST test split (t10k), 10,000 digits in 3 disjoint subsets",
            "subsets": {k: {"points": n, "digits": c} for k, n, c in SUBSETS},
            "parameter_budget": PARAMETER_BUDGET,
            "run_bytes_budget": RUN_BYTES_BUDGET,
            "failed_value": 0.0,
        },
        "_diagnostics": diagnostics,
        "experiments": {exp: {"results": results[exp]} for exp in METRICS},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out)
    print(json.dumps(payload["experiments"], indent=2), flush=True)
    print(f"[{SLICE}] wrote {out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
