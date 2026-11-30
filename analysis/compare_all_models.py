import csv
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

MY_RESULTS_DIR = (
    RESULTS_DIR / "two_prompts_experiment" / "my_models"
)

OUTPUT_DIR = RESULTS_DIR / "final_comparison"
FIGURES_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILE = DATA_DIR / "benchmark_200_latin_unlabeled.csv"

REFERENCE_FILE = (
    RESULTS_DIR / "benchmark200_disagreement_review.csv"
)

LABELS = ["negative", "neutral", "positive"]

MODELS = [
    "Llama 3.1 8B",
    "Domestic-yak 8B",
    "Gemma 4 E4B",
    "MKLLM-7B-Instruct"
]

LANGUAGES = ["cyrillic", "latin"]
PROMPTS = ["guide", "system_prompt"]

MY_MODELS = {
    "Llama 3.1 8B": ("llama", "llama3.1:8b"),
    "Domestic-yak 8B": ("domestic_yak", "domestic-yak:8b-q4")
}

CONDITIONS = [
    ("cyrillic", "guide"),
    ("cyrillic", "system_prompt"),
    ("latin", "guide"),
    ("latin", "system_prompt")
]

CONDITION_NAMES = [
    "Cyrillic / Guide",
    "Cyrillic / System",
    "Latin / Guide",
    "Latin / System"
]


# ============================================================
# 2. TEAMMATE'S CONFUSION MATRICES
# ============================================================

# Copied from teammate's completed experiment logs.
#
# Original order in those logs:
# rows = actual, columns = predicted
# negative, positive, neutral
#
# We will reorder matrices to:
# negative, neutral, positive

TEAMMATE_ORDER = ["negative", "positive", "neutral"]

TEAMMATE_MATRICES = {

    ("Gemma 4 E4B", "cyrillic", "guide"): [
        [95, 7, 24],
        [1, 34, 2],
        [17, 4, 16]
    ],

    ("Gemma 4 E4B", "cyrillic", "system_prompt"): [
        [106, 1, 19],
        [2, 30, 5],
        [16, 4, 17]
    ],

    ("Gemma 4 E4B", "latin", "guide"): [
        [95, 9, 22],
        [3, 30, 4],
        [17, 6, 14]
    ],

    ("Gemma 4 E4B", "latin", "system_prompt"): [
        [96, 4, 26],
        [4, 29, 4],
        [20, 3, 14]
    ],

    ("MKLLM-7B-Instruct", "cyrillic", "guide"): [
        [108, 2, 16],
        [4, 25, 8],
        [19, 6, 12]
    ],

    ("MKLLM-7B-Instruct", "cyrillic", "system_prompt"): [
        [124, 1, 1],
        [22, 12, 3],
        [32, 1, 4]
    ],

    ("MKLLM-7B-Instruct", "latin", "guide"): [
        [105, 1, 20],
        [9, 21, 7],
        [18, 2, 17]
    ],

    ("MKLLM-7B-Instruct", "latin", "system_prompt"): [
        [123, 0, 3],
        [23, 9, 5],
        [33, 0, 4]
    ]
}


# ============================================================
# 3. HELPERS
# ============================================================

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"comment_id": str},
        keep_default_na=False
    )


def check_ids(df, name, expected_ids):
    if "comment_id" not in df.columns:
        raise ValueError(
            f"{name}: missing comment_id column"
        )

    ids = df["comment_id"].tolist()

    if len(ids) != 200:
        raise ValueError(
            f"{name}: expected 200 rows, got {len(ids)}"
        )

    if len(set(ids)) != 200:
        raise ValueError(
            f"{name}: duplicate comment IDs"
        )

    if set(ids) != set(expected_ids):
        raise ValueError(
            f"{name}: comment IDs do not match benchmark"
        )


def validate_predictions(predictions, name):
    invalid = set(predictions) - set(LABELS)

    if invalid:
        raise ValueError(
            f"{name}: invalid labels {invalid}"
        )


def make_confusion(y_true, y_pred):
    matrix = np.zeros((3, 3), dtype=int)

    label_index = {
        label: i for i, label in enumerate(LABELS)
    }

    for actual, predicted in zip(y_true, y_pred):
        matrix[
            label_index[actual],
            label_index[predicted]
        ] += 1

    return matrix


def reorder_teammate_matrix(values):
    matrix = np.array(values, dtype=int)

    indices = [
        TEAMMATE_ORDER.index(label)
        for label in LABELS
    ]

    return matrix[np.ix_(indices, indices)]


def evaluate_matrix(matrix):
    matrix = np.asarray(matrix, dtype=float)

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diag(matrix)
    total = matrix.sum()

    precision = np.divide(
        tp, predicted,
        out=np.zeros(3),
        where=predicted != 0
    )

    recall = np.divide(
        tp, support,
        out=np.zeros(3),
        where=support != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3),
        where=(precision + recall) != 0
    )

    accuracy = tp.sum() / total

    expected_agreement = (
        support @ predicted
    ) / (total ** 2)

    kappa = (
        (accuracy - expected_agreement)
        / (1 - expected_agreement)
        if expected_agreement != 1
        else np.nan
    )

    overall = {
        "total_comments": int(total),
        "correct": int(tp.sum()),
        "accuracy": accuracy,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "balanced_accuracy": recall.mean(),
        "cohen_kappa": kappa
    }

    per_class = []

    for i, label in enumerate(LABELS):
        per_class.append({
            "class": label,
            "support": int(support[i]),
            "correct": int(tp[i]),
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i]
        })

    return overall, per_class


# ============================================================
# 4. LOAD BENCHMARK AND HUMAN LABELS
# ============================================================

print("\nLoading datasets...")

dataset = read_csv(DATASET_FILE)
reference = read_csv(REFERENCE_FILE)

if len(dataset) != 200:
    raise ValueError("Expected 200 benchmark comments.")

if dataset["comment_id"].duplicated().any():
    raise ValueError("Duplicate IDs in dataset.")

ids = dataset["comment_id"].tolist()

check_ids(reference, "Reference labels", ids)

dataset = dataset.set_index("comment_id")
reference = reference.set_index("comment_id")

gold = (
    reference.loc[ids, "human_label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

validate_predictions(gold.tolist(), "Human labels")

expected_counts = {
    "negative": 126,
    "neutral": 37,
    "positive": 37
}

if gold.value_counts().to_dict() != expected_counts:
    raise ValueError(
        "Human label distribution differs from "
        "the teammate's 200-comment evaluation."
    )

for column in ["text_mk", "text_mk_latin"]:
    if column not in dataset.columns:
        raise ValueError(f"Missing dataset column: {column}")

    if (dataset[column].astype(str).str.strip() == "").any():
        raise ValueError(f"Empty text found in {column}")

print("Matched comments:", len(ids))
print("\nHuman label distribution:")
print(gold.value_counts())


# ============================================================
# 5. LOAD ALL EIGHT OF OUR MODEL CONDITIONS
# ============================================================

all_predictions = {}


def load_our_predictions(model_name, prefix, model_tag):
    for language, prompt in CONDITIONS:
        key = (model_name, language, prompt)

        if language == "cyrillic" and prompt == "system_prompt":

            # Reuse the previous completed 200-comment
            # Cyrillic experiment with the original prompt.
            column = f"{prefix}_processed"

            if column not in reference.columns:
                raise ValueError(
                    f"Missing previous predictions: {column}"
                )

            values = (
                reference.loc[ids, column]
                .astype(str)
                .str.strip()
                .str.lower()
                .tolist()
            )

        else:
            filename = (
                f"{prefix}_{language}_{prompt}.csv"
            )

            path = MY_RESULTS_DIR / filename
            df = read_csv(path)

            check_ids(df, filename, ids)

            required = [
                "model", "language", "prompt_name",
                "input_text", "sentiment_predicted"
            ]

            for field in required:
                if field not in df.columns:
                    raise ValueError(
                        f"{filename}: missing column {field}"
                    )

            if not (df["model"] == model_tag).all():
                raise ValueError(
                    f"{filename}: model mismatch"
                )

            if not (df["language"] == language).all():
                raise ValueError(
                    f"{filename}: language mismatch"
                )

            if not (df["prompt_name"] == prompt).all():
                raise ValueError(
                    f"{filename}: prompt mismatch"
                )

            df = df.set_index("comment_id").loc[ids]

            text_column = (
                "text_mk"
                if language == "cyrillic"
                else "text_mk_latin"
            )

            if not (
                df["input_text"]
                == dataset.loc[ids, text_column]
            ).all():
                raise ValueError(
                    f"{filename}: input texts do not match"
                )

            values = (
                df["sentiment_predicted"]
                .astype(str)
                .str.strip()
                .str.lower()
                .tolist()
            )

        validate_predictions(values, str(key))
        all_predictions[key] = values

        print("Loaded:", key)


for model_name, (prefix, model_tag) in MY_MODELS.items():
    load_our_predictions(model_name, prefix, model_tag)


# ============================================================
# 6. COMPUTE ALL 16 EXPERIMENTS
# ============================================================

summary_rows = []
class_rows = []
confusion_matrices = {}


def register_result(model, language, prompt, matrix, source):
    key = (model, language, prompt)

    if matrix.shape != (3, 3):
        raise ValueError(f"Invalid confusion matrix: {key}")

    if matrix.sum() != 200:
        raise ValueError(f"Expected 200 predictions: {key}")

    if not np.array_equal(
        matrix.sum(axis=1),
        [126, 37, 37]
    ):
        raise ValueError(
            f"Reference distribution mismatch: {key}"
        )

    overall, classes = evaluate_matrix(matrix)

    summary_rows.append({
        "model": model,
        "language": language,
        "prompt": prompt,
        "source": source,
        **overall
    })

    for entry in classes:
        class_rows.append({
            "model": model,
            "language": language,
            "prompt": prompt,
            **entry
        })

    confusion_matrices[key] = matrix


# Our individual predictions
for key, predictions in all_predictions.items():
    model, language, prompt = key

    matrix = make_confusion(
        gold.tolist(),
        predictions
    )

    register_result(
        model, language, prompt,
        matrix, "individual_predictions"
    )


# Teammate's aggregated results
for key, values in TEAMMATE_MATRICES.items():
    model, language, prompt = key

    matrix = reorder_teammate_matrix(values)

    register_result(
        model, language, prompt,
        matrix, "teammate_confusion_matrix"
    )


summary = pd.DataFrame(summary_rows)
per_class = pd.DataFrame(class_rows)

if len(summary) != 16:
    raise ValueError(
        f"Expected 16 conditions, found {len(summary)}"
    )

summary["model"] = pd.Categorical(
    summary["model"],
    categories=MODELS,
    ordered=True
)

summary["condition"] = (
    summary["language"] + " / " + summary["prompt"]
)

summary = summary.sort_values(
    ["model", "language", "prompt"]
).reset_index(drop=True)

summary.to_csv(
    OUTPUT_DIR / "metrics_all_16.csv",
    index=False,
    encoding="utf-8-sig"
)

per_class.to_csv(
    OUTPUT_DIR / "per_class_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. PROMPT AND WRITING-SYSTEM COMPARISONS
# ============================================================

metric_lookup = {
    (row["model"], row["language"], row["prompt"]): row
    for _, row in summary.iterrows()
}


def compare_conditions(key_a, key_b, comparison_type):
    a = metric_lookup[key_a]
    b = metric_lookup[key_b]

    return {
        "model": key_a[0],
        "comparison": comparison_type,
        "from": f"{key_a[1]} / {key_a[2]}",
        "to": f"{key_b[1]} / {key_b[2]}",
        "accuracy_change_pp": (
            b["accuracy"] - a["accuracy"]
        ) * 100,
        "macro_f1_change": (
            b["macro_f1"] - a["macro_f1"]
        ),
        "kappa_change": (
            b["cohen_kappa"] - a["cohen_kappa"]
        )
    }


prompt_comparisons = []

for model in MODELS:
    for language in LANGUAGES:
        prompt_comparisons.append(
            compare_conditions(
                (model, language, "guide"),
                (model, language, "system_prompt"),
                "guide_to_system"
            )
        )

prompt_df = pd.DataFrame(prompt_comparisons)

prompt_df.to_csv(
    OUTPUT_DIR / "prompt_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


script_comparisons = []

for model in MODELS:
    for prompt in PROMPTS:
        script_comparisons.append(
            compare_conditions(
                (model, "cyrillic", prompt),
                (model, "latin", prompt),
                "cyrillic_to_latin"
            )
        )

script_df = pd.DataFrame(script_comparisons)

script_df.to_csv(
    OUTPUT_DIR / "writing_system_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. PAIRED ANALYSIS FOR LLAMA AND DOMESTIC-YAK
# ============================================================

paired_rows = []
changed_comment_rows = []


def paired_comparison(key_a, key_b, comparison):
    a = all_predictions[key_a]
    b = all_predictions[key_b]

    changed = 0
    improved = 0
    worsened = 0
    both_wrong_changed = 0

    for cid, true_label, pred_a, pred_b in zip(
        ids, gold.tolist(), a, b
    ):
        if pred_a == pred_b:
            continue

        changed += 1

        if pred_a != true_label and pred_b == true_label:
            outcome = "improved"
            improved += 1

        elif pred_a == true_label and pred_b != true_label:
            outcome = "worsened"
            worsened += 1

        else:
            outcome = "wrong_to_wrong"
            both_wrong_changed += 1

        changed_comment_rows.append({
            "model": key_a[0],
            "comparison": comparison,
            "from_condition": f"{key_a[1]}/{key_a[2]}",
            "to_condition": f"{key_b[1]}/{key_b[2]}",
            "comment_id": cid,
            "human_label": true_label,
            "prediction_before": pred_a,
            "prediction_after": pred_b,
            "outcome": outcome
        })

    paired_rows.append({
        "model": key_a[0],
        "comparison": comparison,
        "from_condition": f"{key_a[1]}/{key_a[2]}",
        "to_condition": f"{key_b[1]}/{key_b[2]}",
        "changed_predictions": changed,
        "improved": improved,
        "worsened": worsened,
        "wrong_to_wrong": both_wrong_changed
    })


for model in MY_MODELS:

    for language in LANGUAGES:
        paired_comparison(
            (model, language, "guide"),
            (model, language, "system_prompt"),
            "prompt_change"
        )

    for prompt in PROMPTS:
        paired_comparison(
            (model, "cyrillic", prompt),
            (model, "latin", prompt),
            "writing_system_change"
        )


pd.DataFrame(paired_rows).to_csv(
    OUTPUT_DIR / "paired_changes_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(changed_comment_rows).to_csv(
    OUTPUT_DIR / "paired_changed_comments.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. VISUALIZATION SETTINGS
# ============================================================

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


def save_figure(name):
    plt.savefig(
        FIGURES_DIR / name,
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()


def plot_heatmap(metric, filename, title, percent=False):
    values = np.array([
        [
            metric_lookup[(model, lang, prompt)][metric]
            for lang, prompt in CONDITIONS
        ]
        for model in MODELS
    ])

    fig, ax = plt.subplots(figsize=(11, 5))

    image = ax.imshow(
        values,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(4))
    ax.set_xticklabels(CONDITION_NAMES)

    ax.set_yticks(range(4))
    ax.set_yticklabels(MODELS)

    ax.set_title(title, pad=15)

    for i in range(4):
        for j in range(4):
            value = values[i, j]

            label = (
                f"{value:.1%}"
                if percent
                else f"{value:.3f}"
            )

            ax.text(
                j, i, label,
                ha="center",
                va="center",
                fontweight="bold",
                color="white" if value > 0.6 else "black"
            )

    fig.colorbar(image, ax=ax, shrink=0.8)

    save_figure(filename)


# ============================================================
# 10. ACCURACY, MACRO-F1 AND KAPPA HEATMAPS
# ============================================================

plot_heatmap(
    "accuracy",
    "01_accuracy_heatmap.png",
    "Accuracy — All 16 Conditions",
    percent=True
)

plot_heatmap(
    "macro_f1",
    "02_macro_f1_heatmap.png",
    "Macro-F1 — All 16 Conditions"
)

plot_heatmap(
    "cohen_kappa",
    "03_kappa_heatmap.png",
    "Cohen's Kappa — All 16 Conditions"
)


# ============================================================
# 11. NEUTRAL RECALL HEATMAP
# ============================================================

neutral_lookup = {
    (r["model"], r["language"], r["prompt"]): r["recall"]
    for _, r in per_class[
        per_class["class"] == "neutral"
    ].iterrows()
}

neutral_values = np.array([
    [
        neutral_lookup[(model, lang, prompt)]
        for lang, prompt in CONDITIONS
    ]
    for model in MODELS
])

fig, ax = plt.subplots(figsize=(11, 5))

image = ax.imshow(
    neutral_values,
    cmap="YlOrBr",
    vmin=0,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(range(4))
ax.set_xticklabels(CONDITION_NAMES)

ax.set_yticks(range(4))
ax.set_yticklabels(MODELS)

ax.set_title("Neutral Sentiment Recall", pad=15)

for i in range(4):
    for j in range(4):
        ax.text(
            j, i,
            f"{neutral_values[i, j]:.1%}",
            ha="center",
            va="center",
            fontweight="bold"
        )

fig.colorbar(image, ax=ax, shrink=0.8)

save_figure("04_neutral_recall_heatmap.png")


# ============================================================
# 12. PER-CLASS RECALL
# ============================================================

rows = []
row_labels = []

class_lookup = {
    (
        r["model"],
        r["language"],
        r["prompt"],
        r["class"]
    ): r["recall"]
    for _, r in per_class.iterrows()
}

for model in MODELS:
    for language, prompt in CONDITIONS:

        rows.append([
            class_lookup[(model, language, prompt, label)]
            for label in LABELS
        ])

        row_labels.append(
            f"{model} | {language} | {prompt}"
        )

recall_matrix = np.array(rows)

fig, ax = plt.subplots(figsize=(9, 11))

image = ax.imshow(
    recall_matrix,
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(range(3))
ax.set_xticklabels(LABELS)

ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels, fontsize=8)

ax.set_title("Recall by Sentiment Class", pad=15)

for i in range(len(rows)):
    for j in range(3):
        ax.text(
            j, i,
            f"{recall_matrix[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=9,
            color=(
                "white"
                if recall_matrix[i, j] > 0.6
                else "black"
            )
        )

fig.colorbar(image, ax=ax, shrink=0.6)

save_figure("05_per_class_recall.png")


# ============================================================
# 13. PROMPT COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

x_labels = []
guide_values = []
system_values = []

for model in MODELS:
    for language in LANGUAGES:
        x_labels.append(
            f"{model}\n{language}"
        )

        guide_values.append(
            metric_lookup[
                (model, language, "guide")
            ]["macro_f1"]
        )

        system_values.append(
            metric_lookup[
                (model, language, "system_prompt")
            ]["macro_f1"]
        )

x = np.arange(len(x_labels))
width = 0.36

ax.bar(
    x - width / 2,
    guide_values,
    width,
    label="GUIDE"
)

ax.bar(
    x + width / 2,
    system_values,
    width,
    label="SYSTEM_PROMPT"
)

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=8)

ax.set_ylim(0, 0.85)
ax.set_ylabel("Macro-F1")
ax.set_title("Effect of Prompt Choice")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure("06_prompt_comparison.png")


# ============================================================
# 14. WRITING-SYSTEM COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

x_labels = []
cyrillic_values = []
latin_values = []

for model in MODELS:
    for prompt in PROMPTS:
        x_labels.append(
            f"{model}\n{prompt}"
        )

        cyrillic_values.append(
            metric_lookup[
                (model, "cyrillic", prompt)
            ]["macro_f1"]
        )

        latin_values.append(
            metric_lookup[
                (model, "latin", prompt)
            ]["macro_f1"]
        )

x = np.arange(len(x_labels))
width = 0.36

ax.bar(
    x - width / 2,
    cyrillic_values,
    width,
    label="Cyrillic"
)

ax.bar(
    x + width / 2,
    latin_values,
    width,
    label="Latin"
)

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=8)

ax.set_ylim(0, 0.85)
ax.set_ylabel("Macro-F1")
ax.set_title("Effect of Writing System")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure("07_writing_system_comparison.png")


# ============================================================
# 15. ALL 16 CONFUSION MATRICES
# ============================================================

fig, axes = plt.subplots(
    4, 4,
    figsize=(16, 15)
)

for i, model in enumerate(MODELS):
    for j, (language, prompt) in enumerate(CONDITIONS):

        ax = axes[i, j]

        matrix = confusion_matrices[
            (model, language, prompt)
        ]

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=126
        )

        for row in range(3):
            for col in range(3):
                value = matrix[row, col]

                ax.text(
                    col, row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=(
                        "white" if value > 65 else "black"
                    )
                )

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))

        ax.set_xticklabels(
            ["Neg", "Neu", "Pos"],
            fontsize=8
        )

        ax.set_yticklabels(
            ["Neg", "Neu", "Pos"],
            fontsize=8
        )

        ax.set_title(
            f"{model}\n{language} / {prompt}",
            fontsize=10
        )

        if i == 3:
            ax.set_xlabel("Predicted")

        if j == 0:
            ax.set_ylabel("Actual")

fig.suptitle(
    "Confusion Matrices — All 16 Conditions",
    fontsize=17,
    y=1.01
)

fig.tight_layout()

save_figure("08_all_confusion_matrices.png")


# ============================================================
# 16. PREDICTED CLASS DISTRIBUTION
# ============================================================

names = []
predicted_counts = []

for model in MODELS:
    for language, prompt in CONDITIONS:

        matrix = confusion_matrices[
            (model, language, prompt)
        ]

        predicted_counts.append(matrix.sum(axis=0))

        names.append(
            f"{model}\n{language}/{prompt}"
        )

predicted_counts = np.array(predicted_counts)

fig, ax = plt.subplots(figsize=(15, 7))

x = np.arange(len(names))
bottom = np.zeros(len(names))

for i, label in enumerate(LABELS):
    values = predicted_counts[:, i]

    ax.bar(
        x,
        values,
        bottom=bottom,
        label=label
    )

    bottom += values

ax.set_xticks(x)
ax.set_xticklabels(
    names,
    rotation=55,
    ha="right",
    fontsize=8
)

ax.set_ylabel("Number of predictions")
ax.set_title("Predicted Sentiment Distribution")
ax.legend()
ax.grid(axis="y", alpha=0.15)

save_figure("09_predicted_class_distribution.png")


# ============================================================
# 17. REFERENCE SENTIMENT DISTRIBUTION
# ============================================================

counts = gold.value_counts().reindex(LABELS)

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    LABELS,
    counts.values
)

for bar, value in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        str(value),
        ha="center",
        fontweight="bold"
    )

ax.set_ylim(0, 145)
ax.set_ylabel("Number of comments")
ax.set_title("Human-Labeled Sentiment Distribution")

save_figure("10_reference_distribution.png")


# ============================================================
# 18. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ALL 16 CONDITIONS — FINAL COMPARISON")
print("=" * 70)

display_columns = [
    "model",
    "language",
    "prompt",
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "cohen_kappa"
]

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("BEST MACRO-F1")
print("=" * 70)

best = summary.loc[summary["macro_f1"].idxmax()]

print("Model:", best["model"])
print("Language:", best["language"])
print("Prompt:", best["prompt"])
print("Macro-F1:", round(best["macro_f1"], 4))
print("Accuracy:", round(best["accuracy"], 4))

print("\n" + "=" * 70)
print("PROMPT EFFECTS")
print("=" * 70)

print(
    prompt_df.round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("WRITING-SYSTEM EFFECTS")
print("=" * 70)

print(
    script_df.round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print("Tables:", OUTPUT_DIR)
print("Figures:", FIGURES_DIR)

print("\nIMPORTANT:")
print(
    "Gemma/MKLLM results were reconstructed from "
    "your teammate's confusion matrices."
)
print(
    "Individual prediction comparisons for these "
    "two models require their raw prediction CSVs."
)
print(
    "Confirm that both researchers used identical "
    "input texts and compatible inference settings."
)
