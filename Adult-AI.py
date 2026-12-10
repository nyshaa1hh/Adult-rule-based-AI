# Rule-Based AI on the UCI Adult dataset: predict whether income is >50K.
# Compares two rule-based classifiers written from scratch:
#   Algorithm A - Sequential covering (learns one IF-THEN rule at a time)
#   Algorithm B - Associative classifier / CBA (mines candidate rules, keeps key ones)
# scikit-learn is only used for train/val/test splitting, CV splits, and metrics.
#
# AI disclosure: drafted with help from Claude (Anthropic, 2026), then run,
# checked and adapted by me. Parts drafted with AI are marked [AI-ASSISTED].
#
# How to run:
#   Kaggle: Add "Adult Census Income" under Input, paste this into a cell, and run.
#   Local : Put adult.data (or adult.csv) in a "data" folder and run this script.
# Outputs are saved in the "results" folder.

import glob
import itertools
import math
import os
import time
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
OUT_DIR = "results"
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
           "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
           "hours-per-week", "native-country", "income"]
UCI_ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"


# --- Data loading and binning [AI-ASSISTED] ---

def load_adult():
    # Check your exact Kaggle path first, then local data folder and other matches.
    found = []
    if os.path.exists("/kaggle/input"):
        found = [
            os.path.join(root, f)
            for root, _, files in os.walk("/kaggle/input")
            for f in files
            if "adult" in f.lower() and f.lower().endswith((".csv", ".data"))
        ]

    candidates = (
        ["/kaggle/input/datasets/uciml/adult-census-income/adult.csv",
         "/kaggle/input/adult-census-income/adult.csv",
         os.path.join("data", "adult.csv"),
         os.path.join("data", "adult.data")]
        + found
        + glob.glob("adult*.csv")
        + glob.glob("adult*.data")
    )

    # Deduplicate while preserving priority order
    seen = set()
    ordered_candidates = [p for p in candidates if not (p in seen or seen.add(p))]
    path = next((p for p in ordered_candidates if os.path.exists(p)), None)

    # If running locally and not found yet, download adult.data into ./data/adult.data
    if path is None and not os.path.exists("/kaggle/input"):
        os.makedirs("data", exist_ok=True)
        fallback_path = os.path.join("data", "adult.data")
        try:
            print("Dataset not found locally; downloading from UCI Adult repository...")
            urllib.request.urlretrieve(UCI_ADULT_URL, fallback_path)
            path = fallback_path
        except Exception as exc:
            raise FileNotFoundError(
                "Could not find adult.data or adult.csv. Add 'Adult Census Income' "
                "under Kaggle Input or place adult.data / adult.csv in ./data/."
            ) from exc

    if path is None:
        raise FileNotFoundError(
            "Could not find adult.data or adult.csv. Add 'Adult Census Income' "
            "under Kaggle Input or place adult.data / adult.csv in ./data/."
        )

    print("Loading:", path)

    # Detect whether the file starts with a header row.
    with open(path, encoding="utf-8") as f:
        has_header = "age" in f.readline().lower()[:6]
    if has_header:
        df = pd.read_csv(path, skipinitialspace=True)
        df.columns = [c.strip().replace(".", "-").replace("_", "-") for c in df.columns]
    else:
        df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True)

    df = df.replace("?", "Unknown")
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")
    for col in ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]:
        df[col] = pd.to_numeric(df[col])
    return df[COLUMNS]


def discretise(df):
    # Use fixed cut-points so no target/test info leaks into rule learning.
    # fnlwgt and education are left out (education-num already captures level).
    d = pd.DataFrame(index=df.index)
    d["age"] = pd.cut(df["age"], [0, 24, 34, 44, 54, 64, 200],
                      labels=["<=24", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str)
    d["education-band"] = pd.cut(df["education-num"], [0, 8, 9, 10, 12, 13, 20],
                                 labels=["below-HS", "HS-grad", "some-college",
                                         "assoc-degree", "bachelors", "postgrad"]).astype(str)
    d["hours-per-week"] = pd.cut(df["hours-per-week"], [0, 34, 39, 40, 49, 200],
                                 labels=["<=34", "35-39", "exactly-40", "41-49", "50+"]).astype(str)
    d["capital-gain"] = pd.cut(df["capital-gain"], [-1, 0, 4999, 10**7],
                               labels=["none", "low(<5000)", "high(>=5000)"]).astype(str)
    d["capital-loss"] = np.where(df["capital-loss"] > 0, "some", "none")
    d["native-country"] = np.where(df["native-country"] == "United-States", "US", "non-US")
    for col in ["workclass", "marital-status", "occupation", "relationship", "race", "sex"]:
        d[col] = df[col].astype(str)
    y = (df["income"] == ">50K").astype(int).values
    return d, y


# --- Bitset helpers for faster matching [AI-ASSISTED] ---
# Store each condition as a big integer bitmask so AND (&) and .bit_count() run fast.

def to_bits(bool_array):
    return int.from_bytes(np.packbits(bool_array.astype(np.uint8)).tobytes(), "big")


def from_bits(bits, n):
    arr = np.frombuffer(bits.to_bytes((n + 7) // 8, "big"), dtype=np.uint8)
    return np.unpackbits(arr)[:n].astype(bool)


class ItemSpace:
    def __init__(self, d_train):
        # Build all (attribute, value) pairs present in the training set.
        self.items = [(c, v) for c in d_train.columns for v in sorted(d_train[c].unique())]
        self.attr_of = [a for a, _ in self.items]

    def bitsets(self, d):
        return [to_bits((d[a] == v).values) for a, v in self.items]

    def describe(self, idxs):
        return " AND ".join(f"{self.items[i][0]} = {self.items[i][1]}" for i in idxs)


def predict_with_rule_list(rules, default, item_bits, n):
    # Apply rules in order; the first matching rule sets the prediction.
    preds = np.full(n, default, dtype=int)
    remaining = to_bits(np.ones(n, dtype=bool))
    for r in rules:
        matched = remaining
        for i in r["items"]:
            matched &= item_bits[i]
        if matched:
            preds[from_bits(matched, n)] = r["cls"]
            remaining &= ~matched
        if not remaining:
            break
    return preds


# Algorithm A: Sequential covering

class SequentialCovering:
    def __init__(self, target_precision=0.80, min_precision=0.60, min_cover=30,
                 max_len=5, max_rules=60):
        self.target_precision = target_precision
        self.min_precision = min_precision
        self.min_cover = min_cover
        self.max_len = max_len
        self.max_rules = max_rules

    @staticmethod
    def _foil(p0, n0, p1, n1):
        # FOIL gain measures how much adding a condition improves positive purity.
        if p1 == 0:
            return -1.0
        return p1 * (math.log2(p1 / (p1 + n1)) - math.log2(p0 / (p0 + n0)))

    def fit(self, d, y):
        self.space = ItemSpace(d)
        bits = self.space.bitsets(d)
        pos, neg = to_bits(y == 1), to_bits(y == 0)
        self.rules = []

        # Learn one >50K rule at a time, then remove rows covered by that rule.
        while len(self.rules) < self.max_rules and pos.bit_count() >= self.min_cover:
            cover_p, cover_n = pos, neg
            chosen, used = [], set()
            while len(chosen) < self.max_len:
                p0, n0 = cover_p.bit_count(), cover_n.bit_count()
                if n0 == 0 or p0 / (p0 + n0) >= self.target_precision:
                    break
                best, best_gain = None, 0.0
                for i, b in enumerate(bits):
                    if self.space.attr_of[i] in used:
                        continue
                    p1 = (cover_p & b).bit_count()
                    if p1 < self.min_cover:
                        continue
                    gain = self._foil(p0, n0, p1, (cover_n & b).bit_count())
                    if gain > best_gain:
                        best, best_gain = i, gain
                if best is None:
                    break
                chosen.append(best)
                used.add(self.space.attr_of[best])
                cover_p &= bits[best]
                cover_n &= bits[best]

            p, wrong = cover_p.bit_count(), cover_n.bit_count()
            if not chosen or p < self.min_cover or p / (p + wrong) < self.min_precision:
                break
            self.rules.append({"items": chosen, "cls": 1, "precision": p / (p + wrong),
                               "cover_pos": p, "cover_neg": wrong})
            covered = cover_p | cover_n
            pos &= ~covered
            neg &= ~covered

        self.default = 0
        return self

    def predict(self, d):
        return predict_with_rule_list(self.rules, self.default, self.space.bitsets(d), len(d))

    def rule_strings(self):
        lines = [f"IF {self.space.describe(r['items'])} THEN income >50K "
                 f"[train prec={r['precision']:.2f}, +{r['cover_pos']}/-{r['cover_neg']}]"
                 for r in self.rules]
        return lines + ["ELSE income <=50K (default)"]


# Algorithm B: Associative classifier

class AssociativeClassifier:
    def __init__(self, min_support=0.01, min_conf=0.70, max_len=3):
        self.min_support = min_support
        self.min_conf = min_conf
        self.max_len = max_len

    def fit(self, d, y):
        self.space = ItemSpace(d)
        bits = self.space.bitsets(d)
        n = len(y)
        ybits = {0: to_bits(y == 0), 1: to_bits(y == 1)}
        min_count = max(1, int(math.ceil(self.min_support * n)))
        attr = self.space.attr_of
        rules = []

        def emit(itemset, b):
            sup = b.bit_count()
            for c in (0, 1):
                cnt = (b & ybits[c]).bit_count()
                if cnt >= min_count and cnt / sup >= self.min_conf:
                    rules.append({"items": list(itemset), "cls": c, "conf": cnt / sup, "sup": cnt})

        # Mine frequent itemsets up to max_len using an Apriori-style join.
        level = {}
        for i, b in enumerate(bits):
            if b.bit_count() >= min_count:
                level[(i,)] = b
                emit((i,), b)
        k = 1
        while level and k < self.max_len:
            groups = defaultdict(list)
            for s in level:
                groups[s[:-1]].append(s)
            next_level = {}
            for members in groups.values():
                for s1, s2 in itertools.combinations(sorted(members), 2):
                    if attr[s1[-1]] == attr[s2[-1]]:
                        continue
                    b = level[s1] & level[s2]
                    if b.bit_count() >= min_count:
                        next_level[s1 + (s2[-1],)] = b
                        emit(s1 + (s2[-1],), b)
            level = next_level
            k += 1

        # Rank rules, then keep only rules that correctly cover at least one uncovered row.
        rules.sort(key=lambda r: (-r["conf"], -r["sup"], len(r["items"])))
        remaining = to_bits(np.ones(n, dtype=bool))
        self.rules = []
        for r in rules:
            matched = remaining
            for i in r["items"]:
                matched &= bits[i]
            if matched and (matched & ybits[r["cls"]]):
                self.rules.append(r)
                remaining &= ~matched
            if not remaining:
                break

        # Set default class from whichever label is more common among leftover rows.
        if remaining:
            self.default = int((remaining & ybits[1]).bit_count() > (remaining & ybits[0]).bit_count())
        else:
            self.default = int(y.mean() >= 0.5)
        return self

    def predict(self, d):
        return predict_with_rule_list(self.rules, self.default, self.space.bitsets(d), len(d))

    def rule_strings(self):
        label = {0: "<=50K", 1: ">50K"}
        lines = [f"IF {self.space.describe(r['items'])} THEN income {label[r['cls']]} "
                 f"[conf={r['conf']:.2f}, sup={r['sup']}]" for r in self.rules]
        return lines + [f"ELSE income {label[self.default]} (default)"]


# --- Metrics and summary output [AI-ASSISTED] ---

def evaluate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "balanced_acc": balanced_accuracy_score(y_true, y_pred),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def complexity(model):
    n = len(model.rules)
    return n, (float(np.mean([len(r["items"]) for r in model.rules])) if n else 0.0)


def parity_gap(sex, pred):
    # Compare positive (>50K) prediction rates across Male and Female rows.
    sex = np.asarray(sex)
    male, female = pred[sex == "Male"].mean(), pred[sex == "Female"].mean()
    return male, female, male - female


def write_paper_numbers(cfg_a, cfg_b, res, cv_sum, raw):
    f = lambda v: f"{v:.3f}"
    lines = ["NUMBERS FOR PAPER", "=" * 50, "",
             f"Rows: {len(raw)} | >50K share: {(raw['income'] == '>50K').mean():.3f}", "",
             "Chosen settings", f"  A: {cfg_a}", f"  B: {cfg_b}", "",
             "Test set (Acc, Prec, Rec, F1, BalAcc, MCC)"]
    for _, r in res.iterrows():
        lines.append(f"  {r['model']}: " + " | ".join(
            f(r[k]) for k in ("accuracy", "precision", "recall", "f1", "balanced_acc", "mcc")))
    lines += ["", "5-fold CV mean +- std (Acc, Prec, Rec, F1, MCC)"]
    for name in cv_sum.index:
        lines.append(f"  {name}: " + " | ".join(
            f"{f(cv_sum.loc[name, (m, 'mean')])} +- {f(cv_sum.loc[name, (m, 'std')])}"
            for m in ("accuracy", "precision", "recall", "f1", "mcc")))
    lines += ["", "Complexity & fairness (Rules, AvgLen, FitSecs, Male>50K, Female>50K, Gap)"]
    for _, r in res.iloc[1:].iterrows():
        lines.append(f"  {r['model']}: {int(r['n_rules'])} | {r['avg_len']:.2f} | {r['fit_secs']:.2f} | "
                     f"{f(r['pred_pos_rate_male'])} | {f(r['pred_pos_rate_female'])} | {f(r['parity_gap'])}")
    lines += ["", "Saved files: rules_A.txt, rules_B.txt, fig1_metrics.png, fig2_confusion.png, fig3_fairness.png, fig4_crossval.png"]
    with open(os.path.join(OUT_DIR, "paper_numbers.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# Plotting functions (matplotlib is only imported if plotting is requested).

def make_figures(res, cv_sum):
    # Use Agg backend so charts save directly without needing a display window.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = res.iloc[1:]
    colours = ["#2E5EAA", "#E07B39"]
    metrics = ["accuracy", "precision", "recall", "f1", "mcc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "MCC"]
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for j, (_, r) in enumerate(models.iterrows()):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=r["model"], color=colours[j])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(res.iloc[0]["accuracy"], ls="--", color="grey", lw=1)
    ax.text(4.45, res.iloc[0]["accuracy"] + 0.012, "baseline acc", ha="right", fontsize=8, color="grey")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test score")
    ax.set_title("Test performance of rule-based models")
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_metrics.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, (_, r) in zip(axes, models.iterrows()):
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["<=50K", ">50K"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["<=50K", ">50K"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(r["model"], fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_confusion.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for j, (_, r) in enumerate(models.iterrows()):
        vals = [r["pred_pos_rate_male"] * 100, r["pred_pos_rate_female"] * 100]
        bars = ax.bar(np.arange(2) + (j - 0.5) * 0.38, vals, 0.38, label=r["model"], color=colours[j])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Men", "Women"])
    ax.set_ylim(0, models["pred_pos_rate_male"].max() * 100 * 1.2)
    ax.set_ylabel("Predicted >50K (%)")
    ax.set_title("Predicted >50K rate by sex")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_fairness.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for j, name in enumerate(cv_sum.index):
        means = [cv_sum.loc[name, (m, "mean")] for m in metrics]
        stds = [cv_sum.loc[name, (m, "std")] for m in metrics]
        ax.bar(x + (j - 0.5) * 0.38, means, 0.38, yerr=stds, capsize=3, label=name, color=colours[j])
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.15)
    ax.set_ylabel("5-fold CV (mean +- std)"); ax.set_title("Cross-validation scores")
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_crossval.png"), dpi=200)
    plt.close(fig)


# --- Main run [AI-ASSISTED] ---

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = load_adult()
    print(f"Rows: {len(raw)} | >50K share: {(raw['income'] == '>50K').mean():.3f}")
    d, y = discretise(raw)

    # Hold out 30% for final testing; tune hyperparameters on a split from the training set.
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=SEED)
    d_tr, y_tr = d.iloc[tr].reset_index(drop=True), y[tr]
    d_te, y_te = d.iloc[te].reset_index(drop=True), y[te]

    fi, vi = train_test_split(np.arange(len(y_tr)), test_size=0.25, stratify=y_tr, random_state=SEED)
    d_fit, y_fit = d_tr.iloc[fi].reset_index(drop=True), y_tr[fi]
    d_val, y_val = d_tr.iloc[vi].reset_index(drop=True), y_tr[vi]

    grids = {"A: Sequential covering": (SequentialCovering,
                [dict(target_precision=tp, min_precision=mp, max_len=ml)
                 for tp in (0.70, 0.80, 0.90) for mp in (0.55, 0.65) for ml in (3, 5)]),
             "B: Associative (CBA)": (AssociativeClassifier,
                [dict(min_support=ms, min_conf=mc, max_len=ml)
                 for ms in (0.005, 0.01, 0.02) for mc in (0.60, 0.70, 0.80) for ml in (2, 3)])}
    tuning, best = [], {}
    for name, (algo, grid) in grids.items():
        for cfg in grid:
            t = time.time()
            model = algo(**cfg).fit(d_fit, y_fit)
            ev = evaluate(y_val, model.predict(d_val))
            n_rules, avg_len = complexity(model)
            tuning.append({"algorithm": name, **cfg, "val_f1": ev["f1"], "val_acc": ev["accuracy"],
                           "val_mcc": ev["mcc"], "n_rules": n_rules, "avg_len": avg_len,
                           "secs": time.time() - t})
        top = max([r for r in tuning if r["algorithm"] == name], key=lambda r: r["val_f1"])
        best[name] = {k: top[k] for k in grid[0]}
    pd.DataFrame(tuning).to_csv(os.path.join(OUT_DIR, "sensitivity_validation.csv"), index=False)
    cfg_a, cfg_b = best["A: Sequential covering"], best["B: Associative (CBA)"]
    print("Best A:", cfg_a, "\nBest B:", cfg_b)

    def new_models():
        return {"A: Sequential covering": SequentialCovering(**cfg_a),
                "B: Associative (CBA)": AssociativeClassifier(**cfg_b)}

    # Fit on full training data, evaluate once on the held-out test set.
    rows = [{"model": "Majority-class baseline", **evaluate(y_te, np.zeros(len(y_te), dtype=int)),
             "n_rules": 0, "avg_len": 0.0, "fit_secs": 0.0}]
    for name, model in new_models().items():
        t = time.time()
        model.fit(d_tr, y_tr)
        fit_secs = time.time() - t
        pred = model.predict(d_te)
        n_rules, avg_len = complexity(model)
        male, female, gap = parity_gap(d_te["sex"], pred)
        rows.append({"model": name, **evaluate(y_te, pred), "n_rules": n_rules, "avg_len": avg_len,
                     "fit_secs": fit_secs, "pred_pos_rate_male": male,
                     "pred_pos_rate_female": female, "parity_gap": gap})
        with open(os.path.join(OUT_DIR, f"rules_{name[0]}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(model.rule_strings()))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "test_results.csv"), index=False)
    print("\nTEST RESULTS\n", res.round(3).to_string(index=False))

    # Run 5-fold stratified cross-validation across the full dataset.
    cv_rows = []
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y), 1):
        for name, model in new_models().items():
            model.fit(d.iloc[a].reset_index(drop=True), y[a])
            e = evaluate(y[b], model.predict(d.iloc[b].reset_index(drop=True)))
            cv_rows.append({"fold": fold, "model": name,
                            **{k: e[k] for k in ("accuracy", "precision", "recall", "f1", "mcc")}})
    cv_sum = (pd.DataFrame(cv_rows).groupby("model")[["accuracy", "precision", "recall", "f1", "mcc"]]
              .agg(["mean", "std"]))
    cv_sum.to_csv(os.path.join(OUT_DIR, "cv_summary.csv"))
    print("\n5-FOLD CV (mean, std)\n", cv_sum.round(3).to_string())

    write_paper_numbers(cfg_a, cfg_b, res, cv_sum, raw)
    for letter in ("A", "B"):
        with open(os.path.join(OUT_DIR, f"rules_{letter}.txt"), encoding="utf-8") as fh:
            print(f"\nFIRST 3 RULES - {letter}\n" + "\n".join(fh.read().splitlines()[:3]))

    try:
        make_figures(res, cv_sum)
    except Exception as exc:
        print("Charts skipped:", exc)
    print(f"\nDone. Check '{OUT_DIR}/paper_numbers.txt'.")


if __name__ == "__main__":
    main()