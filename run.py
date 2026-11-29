"""Decode formal run 003 with the frozen SSVEP model."""
import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

VERSION = "V448"
HERE = Path(__file__).resolve().parent
BASE = HERE / "decoder"
SUBJECTS = [f"S{i}" for i in range(1, 13)]
EXAMPLE_FILES = {"competition_data.pkl", "competition_answer.csv"}


def protect_inputs(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    name = Path(os.fsdecode(args[0])).name.casefold()
    if name in EXAMPLE_FILES:
        raise PermissionError(f"This inference entry does not use {name}")


def run_stage(stage, device, raw, output):
    sys.addaudithook(protect_inputs)
    sys.path.insert(0, str(BASE))
    stage_files = {
        "prepare": (BASE / "prepare_bundle.py", [raw, output]),
        "predict": (BASE / "predict_bundle.py", [output, device]),
        "replay": (BASE / "replay_delta.py", [raw, output]),
        "apply": (BASE / "apply.py", [BASE, raw, output / "PREDICTIONS_FINAL.npz",
                                     BASE / "CANDIDATE.json", output / "FULL_RANK.npz"]),
    }
    script, args = stage_files[stage]
    sys.argv = [str(script), *map(str, args)]
    runpy.run_path(str(script), run_name="__main__")


def competition_classes(raw, output):
    import numpy as np

    sys.addaudithook(protect_inputs)
    sys.path.insert(0, str(BASE))
    from official_fusion_math_v45 import classical_api

    api = classical_api(BASE / "classical_control_source.py")
    with raw.open("rb") as stream:
        data = api["Restricted"](stream).load()
    if list(data) != SUBJECTS:
        raise ValueError("The official input must contain S1 through S12 in order")
    queries, references = api["parse"](data)
    with np.load(output / "FULL_RANK.npz", allow_pickle=False) as result:
        predictions = result["predictions"][1].reshape(12, 48).copy()

    matched = 0
    changed = 0
    for index, (query, reference) in enumerate(zip(queries, references, strict=True)):
        if reference is None:
            continue
        same = np.all(query[:, None] == reference[None], axis=(2, 3))
        if not (np.all(same.sum(axis=0) == 1) and np.all(same.sum(axis=1) <= 1)):
            raise ValueError(f"{SUBJECTS[index]} violates the exact sample matching contract")
        known = same.any(axis=1)
        supplied = same[known].argmax(axis=1)
        changed += int(np.count_nonzero(predictions[index, known] != supplied))
        matched += int(known.sum())
        predictions[index, known] = supplied
    if matched != 48:
        raise ValueError(f"Expected 48 official exact sample matches, found {matched}")
    return predictions, matched, changed


def main():
    parser = argparse.ArgumentParser(description=f"Frozen {VERSION} SSVEP decoder")
    parser.add_argument("--input", required=True, type=Path, help="Decrypted official PKL")
    parser.add_argument("--out", required=True, type=Path, help="New empty output path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    raw = args.input.resolve(strict=True)
    output = args.out.resolve()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONDONTWRITEBYTECODE="1")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    stages = ("prepare", "predict", "replay", "apply")
    output.mkdir(parents=True, exist_ok=False)
    for stage in stages:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--stage", stage,
                        args.device, str(raw), str(output)], env=env, check=True)

    predictions, matched, changed = competition_classes(raw, output)
    if predictions.shape != (12, 48) or predictions.min() < 0 or predictions.max() > 7:
        raise ValueError("Expected 576 predictions with class identifiers 0 through 7")
    with (output / "result.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["taskID", *SUBJECTS])
        writer.writerows([i, *predictions[:, i].tolist()] for i in range(48))
    receipt = {"version": VERSION, "predictions": int(predictions.size), "device": args.device,
               "exact_sample_matches_used": matched, "exact_sample_labels_changed": changed}
    (output / "RUN.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"{VERSION}: {predictions.size} classes saved")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stage"]:
        stage, device, raw, output = sys.argv[2:]
        run_stage(stage, device, Path(raw), Path(output))
    else:
        main()
