
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

FULL_BENCHMARK = DATA_DIR / "benchmark_200_unlabeled.csv"
OLD_BENCHMARK = DATA_DIR / "benchmark_100_unlabeled.csv"
NEW_BENCHMARK = DATA_DIR / "benchmark_100_new_unlabeled.csv"

GOLD_FILE = DATA_DIR / "manual_labels_200.csv"

LABELS = ["negative", "neutral", "positive"]

MODELS = {
    "llama": {
        "ollama_name": "llama3.1:8b",
        "processed": (
            "benchmark100_llama3_1_8b_v1.csv",
            "benchmark200_new100_llama_processed.csv"
        ),
        "original": (
            "benchmark100_llama3_1_8b_original_v1.csv",
            "benchmark200_new100_llama_original.csv"
        )
    },
    "gemma": {
        "ollama_name": "gemma3:4b",
        "processed": (
            "benchmark100_gemma3_4b_v1.csv",
            "benchmark200_new100_gemma_processed.csv"
        ),
        "original": (
            "benchmark100_gemma3_4b_original_v1.csv",
            "benchmark200_new100_gemma_original.csv"
        )
    },
    "domestic_yak": {
        "ollama_name": "domestic-yak:8b-q4",
        "processed": (
            "benchmark100_domestic_yak_v1.csv",
            "benchmark200_new100_domestic_yak_processed.csv"
        ),
        "original": (
            "benchmark100_domestic_yak_original_v1.csv",
            "benchmark200_new100_domestic_yak_original.csv"
        )
    }
}

PROMPT_VERSION = "sentiment_3class_v1"


# --------------------------------------------------
# 2. CSV HELPERS
# --------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(filename, rows, fields):
    path = RESULTS_DIR / filename

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path.name)


def unique_ids(rows, name):
    ids = [row["comment_id"] for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate comment IDs in {name}")

    return set(ids)


# --------------------------------------------------
# 3. LOAD AND VALIDATE BENCHMARK
# --------------------------------------------------

full_comments = read_csv(FULL_BENCHMARK)
old_comments = read_csv(OLD_BENCHMARK)
new_comments = read_csv(NEW_BENCHMARK)
gold_rows = read_csv(GOLD_FILE)

old_ids = unique_ids(old_comments, "old benchmark")
new_ids = unique_ids(new_comments, "new benchmark")
full_ids = unique_ids(full_comments, "full benchmark")

if len(old_ids) != 100 or len(new_ids) != 100:
    raise ValueError("Expected 100 old and 100 new comments.")

if old_ids & new_ids:
    raise ValueError("Old and new comments overlap.")

if len(full_ids) != 200 or full_ids != old_ids | new_ids:
    raise ValueError("Invalid combined 200-comment benchmark.")

gold = {}

for row in gold_rows:
    cid = row["comment_id"]
    label = row["sentiment_name"].strip().lower()

    if cid in gold:
        raise ValueError(f"Duplicate gold label: {cid}")

    if label not in LABELS:
        raise ValueError(f"Invalid gold label: {label}")

    gold[cid] = label

if len(gold) != 200 or set(gold) != full_ids:
    raise ValueError("Human labels do not match benchmark.")

comment_lookup = {
    row["comment_id"]: row for row in full_comments
}

comment_ids = [
    row["comment_id"] for row in full_comments
]

y_true = [gold[cid] for cid in comment_ids]

print("\nBENCHMARK 200")
print("Total comments:", len(comment_ids))
print("Human labels:", Counter(y_true))


# --------------------------------------------------
# 4. LOAD PREDICTIONS
# --------------------------------------------------

def load_predictions(filename, expected_ids, model_name, version):
    rows = read_csv(RESULTS_DIR / filename)

    if len(rows) != len(expected_ids):
        raise ValueError(
            f"{filename}: expected {len(expected_ids)} rows, "
            f"found {len(rows)}"
        )

    if unique_ids(rows, filename) != expected_ids:
        raise ValueError(f"{filename}: comment IDs do not match.")

    predictions = {}

    text_column = (
        "text" if version == "original" else "text_mk"
    )

    for row in rows:
        cid = row["comment_id"]
        prediction = row["sentiment_predicted"].strip().lower()

        if prediction not in LABELS:
            raise ValueError(
                f"{filename}: invalid prediction for {cid}"
            )

        if row.get("model") != model_name:
            raise ValueError(
                f"{filename}: model mismatch for {cid}"
            )

        if row.get("prompt_version") != PROMPT_VERSION:
            raise ValueError(
                f"{filename}: prompt version mismatch for {cid}"
            )

        if row.get("input_representation"):
            if row["input_representation"] != version:
                raise ValueError(
                    f"{filename}: representation mismatch for {cid}"
                )

        # Older original-text files may have a misleading
        # 'text_mk' column name. Validate its contents instead.
        saved_text = row.get("input_text")

        if saved_text is None:
            saved_text = row.get("text")

        if saved_text is None:
            saved_text = row.get("text_mk")

        expected_text = comment_lookup[cid][text_column]

        if saved_text is not None:
            if saved_text.strip() != expected_text.strip():
                raise ValueError(
                    f"{filename}: input text mismatch for {cid}"
                )

        predictions[cid] = prediction

    return predictions


all_predictions = {}

for model, config in MODELS.items():
    all_predictions[model] = {}

    for version in ["processed", "original"]:
        old_file, new_file = config[version]

        old_preds = load_predictions(
            old_file,
            old_ids,
            config["ollama_name"],
            version
        )

        new_preds = load_predictions(
            new_file,
            new_ids,
            config["ollama_name"],
            version
        )

        combined = {**old_preds, **new_preds}

        if len(combined) != 200:
            raise ValueError(
                f"Expected 200 predictions for {model}/{version}"
            )

        all_predictions[model][version] = combined

print("\nAll six prediction sets validated successfully.")


# --------------------------------------------------
# 5. MODEL PERFORMANCE AND KAPPA
# --------------------------------------------------

summary_rows = []
per_class_rows = []
confusion_rows = []

for model, versions in all_predictions.items():
    for version, predictions in versions.items():

        y_pred = [
            predictions[cid] for cid in comment_ids
        ]

        accuracy = accuracy_score(y_true, y_pred)

        macro_f1 = f1_score(
            y_true, y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        balanced = balanced_accuracy_score(y_true, y_pred)

        kappa = cohen_kappa_score(
            y_true, y_pred, labels=LABELS
        )

        neutral_predicted = y_pred.count("neutral")

        neutral_correct = sum(
            actual == "neutral" and predicted == "neutral"
            for actual, predicted in zip(y_true, y_pred)
        )

        summary_rows.append({
            "model": model,
            "representation": version,
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "balanced_accuracy": round(balanced, 4),
            "cohens_kappa": round(kappa, 4),
            "predicted_neutral": neutral_predicted,
            "correct_neutral": neutral_correct,
            "neutral_total": y_true.count("neutral")
        })

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                zero_division=0
            )
        )

        for i, label in enumerate(LABELS):
            per_class_rows.append({
                "model": model,
                "representation": version,
                "label": label,
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i])
            })

        matrix = confusion_matrix(
            y_true, y_pred, labels=LABELS
        )

        for i, actual in enumerate(LABELS):
            for j, predicted in enumerate(LABELS):
                confusion_rows.append({
                    "model": model,
                    "representation": version,
                    "actual": actual,
                    "predicted": predicted,
                    "count": int(matrix[i, j])
                })

        print(f"\n{model.upper()} — {version.upper()}")
        print("Accuracy:", round(accuracy, 4))
        print("Macro-F1:", round(macro_f1, 4))
        print("Balanced accuracy:", round(balanced, 4))
        print("Cohen's kappa:", round(kappa, 4))
        print(
            "Correct neutral:",
            f"{neutral_correct}/{y_true.count('neutral')}"
        )


# --------------------------------------------------
# 6. PAIRWISE MODEL AGREEMENT
# --------------------------------------------------

agreement_rows = []

for version in ["processed", "original"]:
    for model_a, model_b in combinations(MODELS, 2):

        predictions_a = [
            all_predictions[model_a][version][cid]
            for cid in comment_ids
        ]

        predictions_b = [
            all_predictions[model_b][version][cid]
            for cid in comment_ids
        ]

        agreements = sum(
            a == b
            for a, b in zip(predictions_a, predictions_b)
        )

        kappa = cohen_kappa_score(
            predictions_a,
            predictions_b,
            labels=LABELS
        )

        agreement_rows.append({
            "representation": version,
            "model_a": model_a,
            "model_b": model_b,
            "agreements": agreements,
            "agreement_rate": round(agreements / 200, 4),
            "cohens_kappa": round(kappa, 4)
        })


# --------------------------------------------------
# 7. ORIGINAL VS PROCESSED TEXT
# --------------------------------------------------

change_rows = []

for model, versions in all_predictions.items():

    processed = versions["processed"]
    original = versions["original"]

    changed = 0
    improved = 0
    worsened = 0
    still_incorrect = 0

    for cid in comment_ids:
        before = processed[cid]
        after = original[cid]
        actual = gold[cid]

        if before == after:
            continue

        changed += 1

        if before != actual and after == actual:
            improved += 1
        elif before == actual and after != actual:
            worsened += 1
        else:
            still_incorrect += 1

    change_rows.append({
        "model": model,
        "changed": changed,
        "unchanged": 200 - changed,
        "incorrect_to_correct": improved,
        "correct_to_incorrect": worsened,
        "incorrect_to_incorrect": still_incorrect
    })


# --------------------------------------------------
# 8. COMMENT-LEVEL ERROR ANALYSIS
# --------------------------------------------------

review_rows = []

for cid in comment_ids:

    comment = comment_lookup[cid]
    actual = gold[cid]

    row = {
        "sample_id": comment["sample_id"],
        "comment_id": cid,
        "dataset_part": (
            "original_100" if cid in old_ids else "new_100"
        ),
        "original_text": comment["text"],
        "text_mk": comment["text_mk"],
        "human_label": actual
    }

    for version in ["processed", "original"]:

        predictions = {
            model: all_predictions[model][version][cid]
            for model in MODELS
        }

        correct = sum(
            prediction == actual
            for prediction in predictions.values()
        )

        for model, prediction in predictions.items():
            row[f"{model}_{version}"] = prediction

        row[f"correct_models_{version}"] = correct

        row[f"all_agree_{version}"] = (
            len(set(predictions.values())) == 1
        )

        row[f"all_wrong_{version}"] = (correct == 0)

        row[f"all_same_wrong_{version}"] = (
            correct == 0
            and len(set(predictions.values())) == 1
        )

    review_rows.append(row)


# Put the most difficult original-text cases first
review_rows.sort(
    key=lambda row: (
        row["correct_models_original"],
        not row["all_same_wrong_original"],
        row["sample_id"]
    )
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

RESULTS_DIR.mkdir(exist_ok=True)

save_csv(
    "benchmark200_summary.csv",
    summary_rows,
    [
        "model", "representation", "accuracy", "macro_f1",
        "balanced_accuracy", "cohens_kappa",
        "predicted_neutral", "correct_neutral", "neutral_total"
    ]
)

save_csv(
    "benchmark200_per_class.csv",
    per_class_rows,
    [
        "model", "representation", "label",
        "precision", "recall", "f1", "support"
    ]
)

save_csv(
    "benchmark200_confusion.csv",
    confusion_rows,
    [
        "model", "representation",
        "actual", "predicted", "count"
    ]
)

save_csv(
    "benchmark200_pairwise_kappa.csv",
    agreement_rows,
    [
        "representation", "model_a", "model_b",
        "agreements", "agreement_rate", "cohens_kappa"
    ]
)

save_csv(
    "benchmark200_representation_changes.csv",
    change_rows,
    [
        "model", "changed", "unchanged",
        "incorrect_to_correct",
        "correct_to_incorrect",
        "incorrect_to_incorrect"
    ]
)

review_fields = [
    "sample_id",
    "comment_id",
    "dataset_part",
    "original_text",
    "text_mk",
    "human_label",
    "llama_original",
    "gemma_original",
    "domestic_yak_original",
    "correct_models_original",
    "all_agree_original",
    "all_wrong_original",
    "all_same_wrong_original",
    "llama_processed",
    "gemma_processed",
    "domestic_yak_processed",
    "correct_models_processed",
    "all_agree_processed",
    "all_wrong_processed",
    "all_same_wrong_processed"
]

save_csv(
    "benchmark200_disagreement_review.csv",
    review_rows,
    review_fields
)


# --------------------------------------------------
# 10. AGREEMENT SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("MODEL AGREEMENT SUMMARY")
print("=" * 55)

for version in ["original", "processed"]:

    print(f"\n{version.upper()} TEXT")

    subset = [
        row for row in review_rows
        if row[f"correct_models_{version}"] >= 0
    ]

    correctness = Counter(
        row[f"correct_models_{version}"]
        for row in subset
    )

    print("All 3 correct:", correctness[3])
    print("Exactly 2 correct:", correctness[2])
    print("Exactly 1 correct:", correctness[1])
    print("All 3 incorrect:", correctness[0])

    print(
        "All 3 agree:",
        sum(row[f"all_agree_{version}"] for row in subset)
    )

    print(
        "All 3 agree but are incorrect:",
        sum(row[f"all_same_wrong_{version}"] for row in subset)
    )


# --------------------------------------------------
# 11. MAJORITY BASELINE
# --------------------------------------------------

majority_label = Counter(y_true).most_common(1)[0][0]
baseline = [majority_label] * len(y_true)

print("\nMAJORITY BASELINE")
print("Class:", majority_label)
print("Accuracy:", round(accuracy_score(y_true, baseline), 4))
print(
    "Macro-F1:",
    round(
        f1_score(
            y_true, baseline,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),
        4
    )
)

print("\nBENCHMARK 200 EVALUATION COMPLETED!")
