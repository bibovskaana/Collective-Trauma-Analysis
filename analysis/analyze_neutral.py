
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

MODEL_FILES = {
    "llama": "benchmark100_llama3_1_8b_v1.csv",
    "gemma": "benchmark100_gemma3_4b_v1.csv",
    "cardiff": "benchmark100_cardiff_v1.csv",
    "domestic_yak": "benchmark100_domestic_yak_v1.csv"
}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# 1. Read human annotations and original benchmark
annotations = read_csv(DATA_DIR / "manual_labels.csv")
benchmark = read_csv(DATA_DIR / "benchmark_100_unlabeled.csv")

benchmark_by_id = {
    row["comment_id"].strip(): row
    for row in benchmark
}


# 2. Load predictions from all four models
model_predictions = {}

for model, filename in MODEL_FILES.items():
    predictions = {}

    for row in read_csv(RESULTS_DIR / filename):
        comment_id = row["comment_id"].strip()

        if comment_id in predictions:
            raise ValueError(f"Duplicate ID in {model}: {comment_id}")

        predictions[comment_id] = row["sentiment_predicted"].strip().lower()

    model_predictions[model] = predictions


# 3. Select the human-labeled neutral comments
neutral_comments = [
    row for row in annotations
    if row["sentiment_name"].strip().lower() == "neutral"
]

assert len(neutral_comments) == 18

results = []

for index, annotation in enumerate(neutral_comments, start=1):
    comment_id = annotation["comment_id"].strip()
    original = benchmark_by_id[comment_id]

    predictions = {
        model: values[comment_id]
        for model, values in model_predictions.items()
    }

    correct_models = [
        model for model, prediction in predictions.items()
        if prediction == "neutral"
    ]

    results.append({
        "review_id": f"N{index:02d}",
        "comment_id": comment_id,
        "original_text": original["text"],
        "text_mk": original["text_mk"],
        "human_label": "neutral",
        "llama": predictions["llama"],
        "gemma": predictions["gemma"],
        "cardiff": predictions["cardiff"],
        "domestic_yak": predictions["domestic_yak"],
        "correct_models": ", ".join(correct_models),
        "number_correct": len(correct_models),
        "review_notes": ""
    })


# 4. Save results
output_file = RESULTS_DIR / "neutral_error_review.csv"

with open(output_file, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


# 5. Summarize shared mistakes
all_wrong = sum(
    row["number_correct"] == 0
    for row in results
)

all_correct = sum(
    row["number_correct"] == 4
    for row in results
)

print("Neutral comments:", len(results))
print("All four models wrong:", all_wrong)
print("All four models correct:", all_correct)

print("\nNumber of models correct per comment:")
counts = Counter(row["number_correct"] for row in results)

for count in range(5):
    print(f"{count} models correct: {counts[count]} comments")

print("\nIndividual predictions:")

for row in results:
    print(
        f"{row['review_id']} | "
        f"Llama: {row['llama']:<8} | "
        f"Gemma: {row['gemma']:<8} | "
        f"Cardiff: {row['cardiff']:<8} | "
        f"Yak: {row['domestic_yak']:<8}"
    )

print("\nSaved to:", output_file)
