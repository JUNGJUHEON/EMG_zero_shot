"""Fit and evaluate the whole-repetition Meta-Temporal ESZSL protocol."""
import argparse
import csv
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import data
import model

SEED = 42
SUBJECTS = tuple(f"s{i}" for i in range(1, 11))
GRID = tuple(10.0 ** exponent for exponent in range(-3, 4))
STEPS = 300


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    code_dir = Path(__file__).resolve().parent
    return {path.name: digest(path) for path in sorted(code_dir.glob("*.py"))}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encoder():
    return model.MetaTemporalESZSLModel(400, 256, 64, 10, 2, 0.0)


def embed(network, contexts):
    # Preserve the training RNG when the DataLoader initializes its iterator.
    with torch.random.fork_rng(devices=[]):
        return model.encode_sequences(network, contexts, batch_size=256, l2_normalize=True)


def train_encoder(contexts, labels, attributes, raw_signatures):
    if np.bincount(labels, minlength=12).min() < 24:
        raise ValueError("Each seen class must have at least 24 training contexts.")
    rng = np.random.default_rng(SEED)
    episodes = [model.sample_disjoint_episode(labels, 8, 4, 24, 24, rng) for _ in range(STEPS)]
    model.set_seed(SEED)
    network = encoder()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=0.0001)
    contexts = torch.from_numpy(contexts)
    attributes = torch.from_numpy(attributes)
    signatures = torch.from_numpy(raw_signatures.astype(np.float32))
    support_labels = torch.arange(8).repeat_interleave(24)
    query_labels = torch.arange(4).repeat_interleave(24)
    network.train()
    for support, query, support_classes, query_classes in episodes:
        optimizer.zero_grad()
        zs, support_attributes = network(contexts[support])
        zq, query_attributes = network(contexts[query])
        zs = F.normalize(zs, p=2, dim=1)
        zq = F.normalize(zq, p=2, dim=1)
        readout = model.eszsl_fit_torch(zs.T, support_labels, signatures[:, support_classes], 0.01, 0.01)
        scores = model.eszsl_scores_torch(zq.T, readout, signatures[:, query_classes])
        query_loss = F.cross_entropy(scores, query_labels)
        attribute_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(support_attributes, attributes[support])
            + F.binary_cross_entropy_with_logits(query_attributes, attributes[query])
        )
        loss = query_loss + 0.25 * attribute_loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite episodic loss.")
        loss.backward()
        optimizer.step()
    return network


def mean_by_repetition(values, records, keys):
    indices = {}
    for i, row in enumerate(records):
        key = (row["exercise"], row["class_id"], row["repetition"])
        indices.setdefault(key, []).append(i)
    if set(indices) != set(keys):
        raise ValueError("Incomplete or unexpected class/repetition panel.")
    return np.stack([values[indices[key]].mean(axis=0) for key in keys])


def select_readout(train, labels, signatures, validation, truth):
    train = train.astype(np.float64)
    validation = validation.astype(np.float64)
    eigen_x, basis_x = np.linalg.eigh(train.T @ train)
    eigen_s, basis_s = np.linalg.eigh(signatures @ signatures.T)
    rhs = train.T @ model.one_hot(labels, signatures.shape[1]) @ signatures.T
    projected = basis_x.T @ rhs @ basis_s
    val_x, val_s = validation @ basis_x, basis_s.T @ signatures
    grid = []
    for gi, gamma in enumerate(GRID):
        partial = val_x @ (projected / (eigen_x.clip(0) + gamma)[:, None])
        for li, lam in enumerate(GRID):
            scores = (partial / (eigen_s.clip(0) + lam)) @ val_s
            correct = int(np.count_nonzero(scores.argmax(1) == truth))
            grid.append(dict(gamma=gamma, lambda_=lam, correct=correct, trials=len(truth),
                             tie_distance=abs(gi - 1) + abs(li - 1)))
    best_index = min(range(len(grid)), key=lambda i: (-grid[i]["correct"], grid[i]["tie_distance"], i))
    selected = grid[best_index]
    replay = model.eszsl_fit(train.T, labels, signatures, selected["gamma"], selected["lambda_"])
    correct = np.count_nonzero((validation @ replay @ signatures).argmax(1) == truth)
    if correct != selected["correct"]:
        raise ValueError("Direct solve did not reproduce validation accuracy.")
    return selected, grid


def raw_hashes(root, subject):
    return {f"{exercise}": digest(root / subject / f"{subject.upper()}_{exercise}_A1.mat")
            for exercise in ("E1", "E2")}


def fit_subject(args):
    root, output, subject = args
    torch.set_num_threads(2)
    checksums = raw_hashes(root, subject)
    seen = data.load_segments(root, subject, "seen")
    observed = [(s.exercise, s.class_id, s.repetition) for s in seen]
    expected = [(ex, c, rep) for ex, c in data.SEEN_PAIRS for rep in data.ALL_REPS]
    if sorted(observed) != sorted(expected):
        raise ValueError(f"{subject}: expected one contiguous segment for every seen repetition.")
    rep = int(np.random.default_rng([SEED, int(subject[1:])]).integers(1, 7))
    inner_fit = []
    inner_val = []
    # Preserve class-grouped fit order from the archived whole-repetition run.
    for ex, c in data.SEEN_PAIRS:
        rows = [s for s in seen if (s.exercise, s.class_id) == (ex, c)]
        inner_fit.extend(s for s in rows if s.repetition != rep)
        inner_val.extend(s for s in rows if s.repetition == rep)
    data.assert_disjoint(inner_fit, inner_val)
    raw, signatures, unseen = data.semantic_matrices()

    offset = data.fit_offset(inner_fit)
    train, labels, attributes, _ = data.build_sequences(inner_fit, data.SEEN_PAIRS, offset)
    validation, _, _, records = data.build_sequences(inner_val, data.SEEN_PAIRS, offset)
    (train, validation), _, _ = model.zscore_train_only_seq(train, [validation])
    inner_network = train_encoder(train, labels, attributes, raw)
    train_z = embed(inner_network, train)
    validation_z = embed(inner_network, validation)
    keys = [(ex, c, rep) for ex, c in data.SEEN_PAIRS]
    pooled = mean_by_repetition(validation_z.astype(np.float64), records, keys)
    choice, grid = select_readout(train_z, labels, signatures, pooled, np.arange(len(keys)))

    offset = data.fit_offset(seen)
    train, labels, attributes, _ = data.build_sequences(seen, data.SEEN_PAIRS, offset)
    (train,), mean, scale = model.zscore_train_only_seq(train, [])
    final_network = train_encoder(train, labels, attributes, raw)
    final_z = embed(final_network, train).astype(np.float64)
    readout = model.eszsl_fit(final_z.T, labels, signatures, choice["gamma"], choice["lambda_"])
    if checksums != raw_hashes(root, subject):
        raise ValueError(f"{subject}: DB5 input changed during fitting.")

    folder = output / subject
    folder.mkdir()
    torch.save(final_network.state_dict(), folder / "encoder.pt")
    np.savez_compressed(folder / "readout.npz", offset=offset, mean=mean, scale=scale,
                        readout=readout, unseen_signatures=unseen)
    write_csv(folder / "validation_grid.csv", grid)
    result = dict(subject=subject, validation_repetition=rep, raw_hashes=checksums, **choice)
    result["files"] = {path.name: digest(path) for path in folder.iterdir()}
    print(f"{subject}: held repetition {rep}, gamma={choice['gamma']:g}, "
          f"lambda={choice['lambda_']:g}, validation {choice['correct']}/{choice['trials']}", flush=True)
    return result


def fit(root, output, subjects, workers):
    output.mkdir(parents=True, exist_ok=False)
    args = [(root, output, subject) for subject in subjects]
    if workers == 1:
        results = list(map(fit_subject, args))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(fit_subject, args))
    write_json(output / "fit_manifest.json", dict(seed=SEED, source_hashes=source_hashes(), participants=results))


def evaluate(root, output):
    manifest = json.loads((output / "fit_manifest.json").read_text())
    if manifest["source_hashes"] != source_hashes():
        raise ValueError("Source files changed after fitting.")
    # Verify every fit before opening any final-test feature segments.
    for result in manifest["participants"]:
        subject = result["subject"]
        if raw_hashes(root, subject) != result["raw_hashes"]:
            raise ValueError(f"{subject}: DB5 input differs from fitting.")
        for name, expected in result["files"].items():
            if digest(output / subject / name) != expected:
                raise ValueError(f"{subject}: fit artifact changed: {name}")
    destination = output / "evaluation"
    destination.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    predictions, metrics = [], []
    keys = [(ex, c, rep) for ex, c in data.UNSEEN_PAIRS for rep in data.ALL_REPS]
    for result in manifest["participants"]:
        subject = result["subject"]
        folder = output / subject
        network = encoder()
        network.load_state_dict(torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True))
        seen = data.load_segments(root, subject, "seen")
        test = data.validate_test_segments(data.load_segments(root, subject, "test"))
        data.assert_disjoint(seen, test)
        with np.load(folder / "readout.npz", allow_pickle=False) as arrays:
            contexts, _, _, records = data.build_sequences(test, data.UNSEEN_PAIRS, arrays["offset"])
            contexts = ((contexts - arrays["mean"]) / arrays["scale"]).astype(np.float32)
            scores = embed(network, contexts) @ arrays["readout"] @ arrays["unseen_signatures"]
        pooled = mean_by_repetition(scores, records, keys)
        classes = [data.UNSEEN_B[i] for i in pooled.argmax(1)]
        correct = sum(actual == predicted for (_, actual, _), predicted in zip(keys, classes))
        metrics.append(dict(subject=subject, correct=correct, trials=len(keys), accuracy=correct / len(keys)))
        for (_, actual, rep), predicted, scores in zip(keys, classes, pooled):
            predictions.append(dict(subject=subject, true_B=actual, pred_B=predicted, repetition=rep,
                                    **{f"score_B{label}": float(score)
                                       for label, score in zip(data.UNSEEN_B, scores)}))
    write_csv(destination / "trial_predictions.csv", predictions)
    write_csv(destination / "subject_metrics.csv", metrics)
    correct = sum(row["correct"] for row in metrics)
    trials = len(predictions)
    summary = dict(correct=correct, trials=trials, accuracy=correct / trials)
    write_json(destination / "summary.json", summary)
    print(f"{correct}/{trials} correct ({100 * correct / trials:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--data-root", type=Path, required=True,
                        help="DB5 directory containing s1/ through s10/.")
    parser.add_argument("--output", type=Path, required=True, help="Run directory for local artifacts.")
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS,
                        help="Fit subset for local checks. Evaluation uses the fitted participants.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or len(args.subjects) != len(set(args.subjects)):
        parser.error("workers must be positive and subjects must be unique")
    if args.stage == "fit":
        fit(args.data_root.resolve(), args.output.resolve(), args.subjects, args.workers)
    else:
        evaluate(args.data_root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
