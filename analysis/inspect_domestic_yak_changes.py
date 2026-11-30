
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "benchmark200_disagreement_review.csv"
OUTPUT_FILE = RESULTS_DIR / "domestic_yak_changes_audit.csv"

with open(INPUT_FILE, encoding="utf-8-sig", newline="") as f:
    comments = list(csv.DictReader(f))

changes = []

for row in comments:
    original_pred = row["domestic_yak_original"]
    processed_pred = row["domestic_yak_processed"]

    if original_pred == processed_pred:
        continue

    gold = row["human_label"]

    if original_pred == gold:
        outcome = "correct_to_incorrect"
    elif processed_pred == gold:
        outcome = "incorrect_to_correct"
    else:
        outcome = "incorrect_to_incorrect"

    changes.append({
        "sample_id": row["sample_id"],
        "comment_id": row["comment_id"],
        "original_text": row["original_text"],
        "processed_text": row["text_mk"],
        "human_label": gold,
        "original_prediction": original_pred,
        "processed_prediction": processed_pred,
        "outcome": outcome,
        "transformation_type": "",
        "notes": ""
    })

fields = list(changes[0].keys())

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(changes)

print(f"\nChanged predictions: {len(changes)}")

for row in changes:
    print("\n" + "=" * 65)
    print("ID:", row["sample_id"])
    print("Human label:", row["human_label"])
    print("Original prediction:", row["original_prediction"])
    print("Processed prediction:", row["processed_prediction"])
    print("Outcome:", row["outcome"])

    print("\nORIGINAL:")
    print(row["original_text"])

    print("\nPROCESSED:")
    print(row["processed_text"])

print("\nSaved:", OUTPUT_FILE)
