"""Replay the public fine-grained mechanism analyses with frozen ReSID models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .analysis import trace_beam
from .cli import new_output
from .data import DEFAULT_ROOT, frequency, groups, read_rows
from .decoding import guided_beam
from .engine import Retriever
from .metrics import evaluate


def minimum_distance(paths, scores, target_codes):
    distances = (paths != target_codes[:, None, :]).sum(axis=-1)
    return np.where(np.isfinite(scores), distances, target_codes.shape[1] + 1).min(axis=1)


def hit_breakdown(ranks, guided_distance, raw_distance, tail, tolerance):
    table5 = {}
    for cutoff in (50, 100, 200):
        hits = tail & (ranks > 0) & (ranks <= cutoff)
        total = int(hits.sum())
        partial = int((hits & (guided_distance > 0)).sum())
        table5[str(cutoff)] = dict(total=total, partial_only=partial, partial_share=partial / total if total else None)
    rescued = tail & (ranks > 0) & (ranks <= 200) & (raw_distance > tolerance)
    total = int(rescued.sum())
    exact = int((rescued & (guided_distance == 0)).sum())
    table6 = dict(total=total, exact=exact, partial=total - exact,
                  partial_share=(total - exact) / total if total else None)
    return table5, table6


@torch.no_grad()
def prior_competition(retriever, history, raw, targets, prefix_nodes):
    """Compare the best dropped recoverable expansion with the retained beam."""
    memory, padding = retriever.model.encode(history)
    target_codes = retriever.codes_array[targets]
    result = {}
    for step in (4, 5, 6):
        # A prefix is recoverable when at least one legal full SID is within tolerance.
        former_paths = raw[f"paths{step - 1}"]
        former_scores = raw[f"scores{step - 1}"]
        retained = raw[f"paths{step}"]
        retained_scores = raw[f"scores{step}"]
        counts = dict(pairs=0, higher_prior=0, overtaken=0)
        for row, target_code in enumerate(target_codes):
            nearby = retriever.codes_array[(retriever.codes_array != target_code).sum(axis=1) <= retriever.max_mask]
            valid_prefixes = set(map(tuple, nearby[:, :step - 1]))
            if not any(tuple(p) in valid_prefixes for p in former_paths[row][np.isfinite(former_scores[row])]):
                continue
            valid_children = set(map(tuple, nearby[:, :step]))
            keep = np.isfinite(retained_scores[row])
            if any(tuple(p) in valid_children for p in retained[row][keep]):
                continue
            active = np.flatnonzero(np.isfinite(former_scores[row]))
            prefixes = former_paths[row, active]
            nodes = torch.tensor([prefix_nodes[step - 1][tuple(p)] for p in prefixes])
            tokens = torch.as_tensor(prefixes, dtype=torch.long)
            logits = retriever.model.decode(
                memory[row:row + 1].expand(len(active), -1, -1),
                padding[row:row + 1].expand(len(active), -1), tokens,
            )[:, -1]
            priors = retriever.priors[step - 1][nodes]
            raw_scores = logits.log_softmax(-1) + torch.from_numpy(former_scores[row, active])[:, None]
            corrected = (logits - retriever.prior * priors).log_softmax(-1)
            corrected = corrected + torch.from_numpy(former_scores[row, active])[:, None]
            parent_index = {tuple(p): i for i, p in enumerate(prefixes)}
            candidates = [(parent_index[p[:-1]], p[-1]) for p in valid_children if p[:-1] in parent_index]
            parent, token = max(candidates, key=lambda pair: float(raw_scores[pair]))
            for rival in retained[row][keep]:
                rp, rt = parent_index[tuple(rival[:-1])], rival[-1]
                counts["pairs"] += 1
                counts["higher_prior"] += int(priors[rp, rt] > priors[parent, token])
                counts["overtaken"] += int(corrected[parent, token] > corrected[rp, rt])
        result[str(step)] = counts
    return result


def shuffled_query_sources(rows):
    """Use the paper run's cyclic permutation within capped history lengths."""
    rng = np.random.default_rng(42)
    lengths = np.array([min(len(row[1]), 10) for row in rows])
    permutation = np.arange(len(rows))
    for length in np.unique(lengths):
        indices = np.flatnonzero(lengths == length)
        rng.shuffle(indices)
        if len(indices) > 1:
            permutation[indices] = np.roll(indices, 1)
        else:
            permutation[indices] = (indices + 1) % len(rows)
    if np.any(permutation == np.arange(len(rows))):
        raise ValueError("Query swapping requires at least two requests")
    return permutation


@torch.no_grad()
def dataset_results(root, dataset):
    retriever = Retriever(root, dataset)
    rows = read_rows(root, dataset, "test")
    histories = retriever.history_tensor([row[1] for row in rows])
    targets = np.array([row[2] for row in rows])
    users = np.array([row[0] for row in rows])
    catalog_groups = groups(frequency(root, dataset, len(retriever.codes)))
    tail = catalog_groups[targets] == "tail"
    prefix_nodes = {
        depth: {tuple(path): node for node, path in enumerate(np.unique(retriever.codes_array[:, :depth], axis=0))}
        for depth in (3, 4, 5)
    }
    query_batches = []
    for batch in histories.split(64):
        memory, padding = retriever.model.encode(batch)
        weights = (~padding).float()
        query_batches.append(retriever.projection((memory * weights[:, :, None]).sum(1) / weights.sum(1)[:, None]))
    queries = torch.cat(query_batches)
    permutation = shuffled_query_sources(rows)
    true_items, swapped_items, guided_distance, raw_distance = [], [], [], []
    pair_totals = {str(step): dict(pairs=0, higher_prior=0, overtaken=0) for step in (4, 5, 6)}
    for start in range(0, len(rows), 64):
        end = start + 64
        batch = histories[start:end]
        raw = trace_beam(retriever.model, batch, retriever.trie)
        paths, scores = retriever.generate(batch)
        true_items.append(retriever.rank(paths, scores))
        wanted = retriever.codes_array[targets[start:end]]
        guided_distance.extend(minimum_distance(paths, scores, wanted))
        depth = retriever.trie.levels
        raw_distance.extend(minimum_distance(raw[f"paths{depth}"], raw[f"scores{depth}"], wanted))
        swap_paths, swap_scores = guided_beam(
            retriever.model, retriever.projection, retriever.text, batch,
            retriever.trie, retriever.priors, retriever.inverse, retriever.counts,
            retriever.semantic, retriever.prior, retriever.beam, query=queries[permutation[start:end]],
        )
        swapped_items.append(retriever.rank(swap_paths.numpy(), swap_scores.numpy()))
        keep = tail[start:end]
        pairs = prior_competition(retriever, batch[keep], {k: v[keep] for k, v in raw.items()},
                                  targets[start:end][keep], prefix_nodes)
        for step, counts in pairs.items():
            for key, count in counts.items():
                pair_totals[step][key] += count
    table7 = {}
    for name, items in (("swapped", swapped_items), ("true", true_items)):
        record, ranks = evaluate(np.concatenate(items), targets, catalog_groups[targets], catalog_groups, users)
        coverage = record["coverage"]["tail"]["200"]
        table7[name] = {key: record["metrics"]["tail"][key] for key in ("Recall@50", "Recall@100", "Recall@200")}
        table7[name].update(EffCov=coverage["effective_hit_coverage"], ExpCov=coverage["exposure_catalogue_coverage"])
    table5, table6 = hit_breakdown(ranks, np.array(guided_distance), np.array(raw_distance), tail, retriever.max_mask)
    for counts in pair_totals.values():
        counts["higher_prior_share"] = counts["higher_prior"] / counts["pairs"] if counts["pairs"] else None
        counts["overtaken_share"] = counts["overtaken"] / counts["pairs"] if counts["pairs"] else None
    figure6 = {
        "partial_share_at_200": table5["200"]["partial_share"],
        "rescued_partial_share": table6["partial_share"],
        "swapped_recall_at_200": table7["swapped"]["Recall@200"],
        "true_recall_at_200": table7["true"]["Recall@200"],
    }
    for key in ("higher_prior_share", "overtaken_share"):
        shares = [counts[key] for counts in pair_totals.values() if counts[key] is not None]
        figure6[key + "_range"] = [min(shares), max(shares)] if shares else None
    return {"table5": table5, "table6": table6, "table7": table7, "table8": pair_totals, "figure6": figure6}


def plot_figure6(results, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    grid = figure.add_gridspec(2, 2)
    recovery = figure.add_subplot(grid[0, :])
    semantics = figure.add_subplot(grid[1, 0])
    priors = figure.add_subplot(grid[1, 1], sharey=semantics)
    recovery.set(title="(a) Partial matching and joint recovery", xlabel="Partial-hit share at K=200 (%)")
    semantics.set(title="(b) User semantics", xlabel="Tail Recall@200 (%)")
    priors.set(title="Popularity calibration", xlabel="Competing branches (%)")
    datasets = list(results)
    for ax in (recovery, semantics, priors):
        ax.set_yticks(range(len(datasets)), [dataset.title() for dataset in datasets])
        ax.set_ylim(len(datasets) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    for row, dataset in enumerate(datasets):
        values = results[dataset]["figure6"]
        for key, marker, label in (
            ("partial_share_at_200", "o", "All hits"),
            ("rescued_partial_share", "D", "Rescued hits"),
        ):
            recovery.scatter(100 * values[key], row, marker=marker, label=label if row == 0 else None)
        swapped, true = (100 * values[key] for key in ("swapped_recall_at_200", "true_recall_at_200"))
        semantics.plot([swapped, true], [row, row], color="C0")
        semantics.scatter([swapped], [row], facecolors="white", edgecolors="C0",
                          label="Swapped" if row == 0 else None, zorder=3)
        semantics.scatter([true], [row], color="C0", label="True" if row == 0 else None, zorder=3)
        for key, offset, color, label in (
            ("higher_prior_share_range", -0.13, "C0", "Higher prior"),
            ("overtaken_share_range", 0.13, "C1", "Overtaken"),
        ):
            lo, hi = values[key]
            priors.plot([100 * lo, 100 * hi], [row + offset] * 2, marker="|", color=color,
                        label=label if row == 0 else None)
    for ax in (recovery, semantics, priors):
        ax.legend(loc="best")
    figure.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=("all", "industrial", "office"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Write figure-06.svg (requires matplotlib)")
    args = parser.parse_args()
    if torch.get_num_threads() != 2:
        torch.set_num_threads(2)
    torch.manual_seed(42)
    output = new_output(args.output)
    results = {}
    datasets = ("industrial", "office") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        print(f"Replaying {dataset} test requests", flush=True)
        results[dataset] = dataset_results(args.root, dataset)
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.plot:
        plot_figure6(results, output / "figure-06.svg")


if __name__ == "__main__":
    main()
