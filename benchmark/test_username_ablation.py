
import csv
import re
from pathlib import Path
from run_sentiment_new100 import classify_comment

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "domestic_yak_changes_audit.csv"
OUTPUT_FILE = RESULTS_DIR / "domestic_yak_username_ablation.csv"

MODEL = "domestic-yak:8b-q4"

FIELDS = [
    "sample_id",
    "comment_id",
    "variant",
    "input_text",
    "human_label",
    "sentiment_predicted",
    "raw_response"
]

USERNAME_PATTERN = re.compile(r"@[\w-]+", re.UNICODE)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


audit = read_csv(INPUT_FILE)

# Select comments containing an actual @username
cases = [
    row for row in audit
    if USERNAME_PATTERN.search(row["original_text"])
]

print("Comments with usernames:", len(cases))

if not cases:
    raise ValueError("No username examples found.")

saved = read_csv(OUTPUT_FILE) if OUTPUT_FILE.exists() else []

completed = {}

for row in saved:
    key = (row["comment_id"], row["variant"])

    if key in completed:
        raise ValueError(f"Duplicate saved prediction: {key}")

    completed[key] = row


# Run original and username-only masked versions
with open(
    OUTPUT_FILE,
    "a",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(f, fieldnames=FIELDS)

    if f.tell() == 0:
        writer.writeheader()

    for row in cases:
        cid = row["comment_id"]
        original = row["original_text"]

        masked = USERNAME_PATTERN.sub(
            "<УСЕР>", original
        )

        variants = {
            "original": original,
            "username_masked": masked
        }

        for variant, text in variants.items():

            key = (cid, variant)

            if key in completed:
                if completed[key]["input_text"] != text:
                    raise ValueError(
                        f"Saved input mismatch: {key}"
                    )
                continue

            print(f"\n{row['sample_id']} — {variant}")
            print(text)

            prediction, raw_response = classify_comment(
                text, MODEL
            )

            result = {
                "sample_id": row["sample_id"],
                "comment_id": cid,
                "variant": variant,
                "input_text": text,
                "human_label": row["human_label"],
                "sentiment_predicted": prediction,
                "raw_response": raw_response
            }

            writer.writerow(result)
            f.flush()

            completed[key] = result

            print("Prediction:", prediction)


# Compare results
print("\n" + "=" * 60)
print("USERNAME REPLACEMENT ANALYSIS")
print("=" * 60)

changed = 0
improved = 0
worsened = 0
reproduction_changes = 0

for row in cases:
    cid = row["comment_id"]
    gold = row["human_label"]

    original = completed[(cid, "original")]["sentiment_predicted"]
    masked = completed[(cid, "username_masked")]["sentiment_predicted"]

    if original != row["original_prediction"]:
        reproduction_changes += 1

    if original != masked:
        changed += 1

        if original != gold and masked == gold:
            improved += 1
        elif original == gold and masked != gold:
            worsened += 1

    print(
        f"{row['sample_id']}: "
        f"{original} -> {masked} "
        f"(human: {gold})"
    )

print("\nTotal comments:", len(cases))
print("Changed predictions:", changed)
print("Incorrect -> correct:", improved)
print("Correct -> incorrect:", worsened)
print("Original reruns differing from saved benchmark:",
      reproduction_changes)

print("\nSaved:", OUTPUT_FILE)
