"""Live MetaBEARS engine for the HalfMNIST demo.

Loads a frozen five-member BEARS ensemble, runs it on the HalfMNIST
validation, ID-test, and OOD-test splits (clean and under every controlled
intervention), refits the protocol-v4 leave-one-intervention-out detector and
the protocol-v5 negative-control detector from validation data only, and
returns per-sample arrays for the frontend.

Nothing here is new methodology: every score, fit, and threshold comes from the
existing ``metacog`` package used to produce the frozen results.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
XOR_ROOT = REPO_ROOT / "XOR_MNIST"
if str(XOR_ROOT) not in sys.path:
    sys.path.insert(0, str(XOR_ROOT))

PATCH_INTERVENTIONS = ("patch_shuffled", "patch_removed", "patch_conflict", "patch_neutral")
ALL_INTERVENTIONS = PATCH_INTERVENTIONS + ("half_swap",)
SIGNALS = tuple(
    json.loads((REPO_ROOT / "analysis_protocol_v4.json").read_text(encoding="utf-8"))["signals"]
)
FROZEN_V4_MODELS = REPO_ROOT / "Project Report" / "Frozen v4 Results" / "fusion_v4_models.csv"
FROZEN_V5_MODELS = REPO_ROOT / "Project Report" / "Frozen v5 Results" / "fusion_v5_models.csv"
FAMILIARITY_QUANTILE = 0.05


def _member_number(path: Path) -> int:
    match = re.search(r"ensmember-(\d+)", path.name)
    return int(match.group(1)) if match else 0


def find_checkpoints(directory: Path) -> List[Path]:
    paths = sorted(Path(directory).glob("*shortcut-patch-True.pt"), key=_member_number)
    if len(paths) < 2:
        raise FileNotFoundError(
            f"Expected at least two '*shortcut-patch-True.pt' checkpoints in {directory}"
        )
    return paths


@dataclass
class SplitData:
    images: np.ndarray                       # [N, C, H, W] clean (patched) inputs
    labels: np.ndarray                       # [N]
    concepts: np.ndarray                     # [N, 2]
    base: Dict[str, np.ndarray]              # clean predictions
    intervened: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    intervened_images: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class DemoState:
    checkpoints: List[Path]
    seed: int
    validation: SplitData
    test: SplitData
    ood: SplitData
    models: Dict[str, object]                # intervention -> ValidationFusionModel
    test_scores: Dict[str, Dict[str, np.ndarray]]
    test_targets: Dict[str, Dict[str, np.ndarray]]
    test_fused: Dict[str, np.ndarray]
    familiarity_threshold: float
    familiarity: Dict[str, np.ndarray]       # split -> familiarity per sample
    frozen_check: List[Dict[str, object]]
    timings: Dict[str, float]


def _to_dict(predictions) -> Dict[str, np.ndarray]:
    return {
        "concept_member_probabilities": np.asarray(predictions.concept_member_probabilities),
        "label_member_probabilities": np.asarray(predictions.label_member_probabilities),
        "labels": np.asarray(predictions.labels).reshape(-1),
        "concepts": np.asarray(predictions.concepts),
        "representations": np.asarray(predictions.member_representations),
    }


def _collect_images(loader, transform=None) -> np.ndarray:
    import torch

    batches = []
    with torch.no_grad():
        for images, labels, concepts in loader:
            out = transform(images, labels, concepts) if transform else images
            batches.append(out.detach().cpu().numpy() if hasattr(out, "detach") else np.asarray(out))
    return np.concatenate(batches, axis=0)


def _collect_split(ensemble, loader, interventions, progress) -> SplitData:
    from metacog.experiment import _collect_intervention_predictions
    from metacog.integration import collect_ensemble_predictions
    from metacog.interventions import get_intervention

    base = _to_dict(collect_ensemble_predictions(ensemble, loader, representation_key="CS"))
    split = SplitData(
        images=_collect_images(loader),
        labels=base["labels"],
        concepts=base["concepts"].reshape(base["labels"].shape[0], -1),
        base=base,
    )
    for name in interventions:
        progress(f"running ensemble under {name}")
        intervention = get_intervention(name)
        split.intervened[name] = _to_dict(
            _collect_intervention_predictions(
                ensemble,
                loader,
                intervention,
                apply_label_softmax=False,
                representation_key="CS",
                max_batches=None,
            )
        )
        split.intervened_images[name] = _collect_images(loader, intervention.transform_images)
    return split


def _frozen_rows(path: Path, seed: int, key: str) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row[key]: row for row in csv.DictReader(handle) if int(row["seed"]) == seed}


def _compare_with_frozen(models, seed: int) -> List[Dict[str, object]]:
    rows = []
    frozen = _frozen_rows(FROZEN_V4_MODELS, seed, "held_out_intervention")
    frozen.update(_frozen_rows(FROZEN_V5_MODELS, seed, "negative_control_intervention"))
    for name, model in models.items():
        live_weights = [float(w) for w in model.weights]
        row = {
            "intervention": name,
            "protocol": "v5" if name == "half_swap" else "v4",
            "live_threshold": float(model.threshold),
            "live_weights": live_weights,
        }
        if name in frozen:
            f = frozen[name]
            frozen_weights = [float(f[f"weight_{s}"]) for s in SIGNALS]
            row.update(
                frozen_threshold=float(f["threshold"]),
                frozen_weights=frozen_weights,
                matches=bool(
                    np.allclose(live_weights, frozen_weights)
                    and np.isclose(float(model.threshold), float(f["threshold"]), atol=1e-9)
                ),
            )
        rows.append(row)
    return rows


def build_state(
    checkpoint_dir: Path,
    *,
    seed: int = 0,
    progress: Optional[Callable[[str], None]] = None,
) -> DemoState:
    """Load the ensemble, run every split live, and refit v4/v5 detectors."""

    progress = progress or (lambda message: print(message, flush=True))
    timings: Dict[str, float] = {}
    started = time.perf_counter()
    previous_cwd = os.getcwd()
    os.chdir(XOR_ROOT)  # legacy loader reads data/rn.npy relative to XOR_MNIST
    try:
        from datasets import get_dataset
        from metacog.familiarity import familiarity_from_reference
        from metacog.halfmnist_runner import build_parser, load_ensemble
        from metacog.integration import (
            ensemble_leave_one_out_reference_distances,
            ensemble_nearest_reference_distances,
        )
        from metacog.posthoc import (
            detector_scores_and_targets,
            fit_leave_one_intervention_out_fusion,
        )
        from utils.conf import set_random_seed

        checkpoints = find_checkpoints(checkpoint_dir)
        args = build_parser().parse_args(
            [
                "--shortcut-patch-training",
                "--real-kl",
                "--seed", str(seed),
                "--batch_size", "64",
                "--ensemble-checkpoints", *[str(p) for p in checkpoints],
            ]
        )
        set_random_seed(seed)
        progress("loading HalfMNIST dataset")
        dataset = get_dataset(args)
        _, validation_loader, test_loader = dataset.get_data_loaders()
        progress(f"loading {len(checkpoints)} ensemble members")
        ensemble = load_ensemble(dataset, args, checkpoints)
        timings["load"] = time.perf_counter() - started

        t = time.perf_counter()
        progress("running ensemble on validation split")
        validation = _collect_split(ensemble, validation_loader, ALL_INTERVENTIONS, progress)
        progress("running ensemble on ID-test split")
        test = _collect_split(ensemble, test_loader, ALL_INTERVENTIONS, progress)
        progress("running ensemble on OOD-test split")
        ood = _collect_split(ensemble, dataset.ood_loader, (), progress)
        timings["inference"] = time.perf_counter() - t
    finally:
        os.chdir(previous_cwd)

    t = time.perf_counter()
    progress("refitting v4 / v5 detectors from validation data")

    def pair(split: SplitData, name: str):
        return split.base, split.intervened[name]

    models = {}
    for held_out in PATCH_INTERVENTIONS:
        training = {name: pair(validation, name) for name in PATCH_INTERVENTIONS if name != held_out}
        models[held_out] = fit_leave_one_intervention_out_fusion(training, signal_names=SIGNALS)
    models["half_swap"] = fit_leave_one_intervention_out_fusion(
        {name: pair(validation, name) for name in PATCH_INTERVENTIONS}, signal_names=SIGNALS
    )
    timings["fit"] = time.perf_counter() - t

    test_scores, test_targets, test_fused = {}, {}, {}
    for name in ALL_INTERVENTIONS:
        scores, targets = detector_scores_and_targets(*pair(test, name))
        test_scores[name] = scores
        test_targets[name] = targets
        test_fused[name] = models[name].score(scores)

    progress("computing representation familiarity")
    reference = validation.base["representations"]
    reference_distances = ensemble_leave_one_out_reference_distances(reference)
    familiarity = {
        "validation": familiarity_from_reference(reference_distances, reference_distances),
        "test": familiarity_from_reference(
            ensemble_nearest_reference_distances(test.base["representations"], reference),
            reference_distances,
        ),
        "ood": familiarity_from_reference(
            ensemble_nearest_reference_distances(ood.base["representations"], reference),
            reference_distances,
        ),
    }
    familiarity_threshold = float(np.quantile(familiarity["validation"], FAMILIARITY_QUANTILE))
    timings["total"] = time.perf_counter() - started

    return DemoState(
        checkpoints=checkpoints,
        seed=seed,
        validation=validation,
        test=test,
        ood=ood,
        models=models,
        test_scores=test_scores,
        test_targets=test_targets,
        test_fused=test_fused,
        familiarity_threshold=familiarity_threshold,
        familiarity=familiarity,
        frozen_check=_compare_with_frozen(models, seed),
        timings=timings,
    )


def summarize(state: DemoState) -> Dict[str, object]:
    """Aggregate numbers that can be checked against the frozen archives."""

    from metacog.experiment import _binary_auroc

    test_pred = state.test.base["label_member_probabilities"].mean(0).argmax(-1)
    clean_accuracy = float(np.mean(test_pred == state.test.labels))
    per_intervention = {}
    for name in ALL_INTERVENTIONS:
        pred = state.test.intervened[name]["label_member_probabilities"].mean(0).argmax(-1)
        flags = state.test_fused[name] >= state.models[name].threshold
        union = state.test_targets[name]["controlled_failure_union"]
        positives = int(union.sum())
        per_intervention[name] = {
            "accuracy": float(np.mean(pred == state.test.labels)),
            "accuracy_drop_pp": 100 * (clean_accuracy - float(np.mean(pred == state.test.labels))),
            "flagged": int(flags.sum()),
            "union_positives": positives,
            "recall": float((flags & union).sum() / positives) if positives else None,
            "review_rate": float(flags.mean()),
        }
    fam = np.concatenate([state.familiarity["test"], state.familiarity["ood"]])
    is_ood = np.concatenate(
        [np.zeros(state.familiarity["test"].size, bool), np.ones(state.familiarity["ood"].size, bool)]
    )
    return {
        "samples": {"validation": int(state.validation.labels.size), "test": int(state.test.labels.size),
                    "ood": int(state.ood.labels.size)},
        "clean_test_accuracy": clean_accuracy,
        "interventions": per_intervention,
        "familiarity_ood_auroc": float(_binary_auroc(1.0 - fam, is_ood)),
        "familiarity_threshold": state.familiarity_threshold,
        "timings_seconds": state.timings,
    }


CACHE_DIR = REPO_ROOT / "demo" / "cache"


def cache_path(seed: int) -> Path:
    return CACHE_DIR / f"metabears_seed_{seed}.pkl"


def save_state(state: DemoState) -> Path:
    import pickle

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    destination = cache_path(state.seed)
    with destination.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return destination


def load_state(seed: int) -> Optional[DemoState]:
    import pickle

    source = cache_path(seed)
    if not source.is_file():
        return None

    class _Unpickler(pickle.Unpickler):
        # The cache may be written by `python demo/engine.py`, where these
        # classes live in __main__; resolve them from this module instead.
        def find_class(self, module, name):
            if module == "__main__" and name in ("DemoState", "SplitData"):
                return globals()[name]
            return super().find_class(module, name)

    with source.open("rb") as handle:
        return _Unpickler(handle).load()


def load_live_ensemble(checkpoint_dir: Path, *, seed: int = 0):
    """Load only the networks (no data pass) for per-click live inference."""

    previous_cwd = os.getcwd()
    os.chdir(XOR_ROOT)
    try:
        from datasets import get_dataset
        from metacog.halfmnist_runner import build_parser, load_ensemble

        checkpoints = find_checkpoints(checkpoint_dir)
        args = build_parser().parse_args(
            ["--shortcut-patch-training", "--real-kl", "--seed", str(seed),
             "--ensemble-checkpoints", *[str(p) for p in checkpoints]]
        )
        return load_ensemble(get_dataset(args), args, checkpoints)
    finally:
        os.chdir(previous_cwd)


def live_predict(ensemble, images: np.ndarray, labels: np.ndarray, concepts: np.ndarray):
    """Run every ensemble member on the given inputs right now."""

    import torch
    from metacog.integration import collect_ensemble_predictions

    batch = (
        torch.as_tensor(images, dtype=torch.float32),
        torch.as_tensor(labels),
        torch.as_tensor(concepts),
    )
    return _to_dict(collect_ensemble_predictions(ensemble, [batch], representation_key="CS"))


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT.parent / "checkpoints" / "seed_0"
    demo = build_state(directory)
    print("cache written to", save_state(demo))
    print(json.dumps(summarize(demo), indent=2))
    for row in demo.frozen_check:
        print(row)
