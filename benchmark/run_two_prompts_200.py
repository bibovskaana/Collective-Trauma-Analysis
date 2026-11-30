
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "datasets" /
    "benchmark_200_latin_unlabeled.csv"
)

GOLD_FILE = (
    BASE_DIR / "results" /
    "benchmark200_disagreement_review.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "results" /
    "two_prompts_experiment" / "my_models"
)

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = {
    "llama3.1:8b": "llama",
    "domestic-yak:8b-q4": "domestic_yak"
}

LABELS = ["negative", "neutral", "positive"]


# --------------------------------------------------
# PROMPT 1 — YOUR ORIGINAL SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are performing sentiment classification on
YouTube comments from political discussions.

Classify the overall sentiment expressed in the comment.

Choose exactly one category:

negative:
The comment expresses criticism, disapproval,
hostility, dissatisfaction, or another negative attitude.

neutral:
The comment does not express a clearly positive
or negative attitude. It may be factual, descriptive,
or a question without clear emotional evaluation.

positive:
The comment expresses approval, support, praise,
appreciation, or another positive attitude.

RULES:
- Focus on the meaning of the comment.
- Consider informal language, spelling mistakes,
  sarcasm, and political context when possible.
- Do not automatically classify political criticism
  as neutral simply because it lacks emotional language.
- If both positive and negative attitudes are expressed,
  choose the dominant overall sentiment.
- If neither attitude is dominant, choose neutral.
- Do not invent missing context.
- Return only the required JSON object.
"""


# --------------------------------------------------
# PROMPT 2 — TEAMMATE'S GUIDE
# --------------------------------------------------

BASE_PROMPT = (
    "You are a sentiment classifier for YouTube comments written "
    "in Macedonian, using Cyrillic or Latin script, sometimes mixed "
    "with English.\n"
    "Classify each comment independently into exactly one category: "
    "negative, positive, or neutral."
)

GUIDE_PROMPT = BASE_PROMPT + """
Definitions:
- negative: sadness, anger, fear, pain, criticism,
  condemnation, dissatisfaction or negative opinion.
- positive: support, gratitude, hope, praise,
  encouragement or positive opinion.
- neutral: factual statements, questions, or comments
  without a clearly expressed positive or negative sentiment.

If feelings are mixed, choose the dominant sentiment.
For sarcasm, judge the intended meaning, not only
the literal words.
"""

PROMPTS = {
    "system_prompt": SYSTEM_PROMPT,
    "guide": GUIDE_PROMPT
}


# --------------------------------------------------
# OUTPUT FORMAT
# --------------------------------------------------

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {
            "type": "string",
            "enum": LABELS
        }
    },
    "required": ["sentiment"],
    "additionalProperties": False
}

FIELDS = [
    "sample_id",
    "comment_id",
    "model",
    "language",
    "prompt_name",
    "prompt_hash",
    "input_text",
    "sentiment_predicted",
    "raw_response"
]


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def classify_comment(text, model, system_prompt):

    # Same user message as your previous experiments
    prompt = f"""
Classify the sentiment of this YouTube comment.

Comment:
{text}
"""

    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": prompt,
        "stream": False,
        "format": OUTPUT_SCHEMA,
        "options": {
            "temperature": 0,
            "seed": 42
        }
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urlopen(request, timeout=300) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    raw_response = result["response"]
    prediction = json.loads(raw_response)["sentiment"]

    if prediction not in LABELS:
        raise ValueError(f"Invalid prediction: {prediction}")

    return prediction, raw_response


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS.keys()
    )

    parser.add_argument(
        "--language",
        required=True,
        choices=["cyrillic", "latin"]
    )

    parser.add_argument(
        "--prompt",
        required=True,
        choices=PROMPTS.keys()
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=200
    )

    args = parser.parse_args()

    if not 1 <= args.limit <= 200:
        raise ValueError("Limit must be between 1 and 200.")

    comments = read_csv(INPUT_FILE)
    gold_rows = read_csv(GOLD_FILE)

    if len(comments) != 200:
        raise ValueError("Expected 200 comments.")

    ids = [row["comment_id"] for row in comments]

    if len(set(ids)) != 200:
        raise ValueError("Duplicate comment IDs.")

    gold = {
        row["comment_id"]: row["human_label"].strip().lower()
        for row in gold_rows
    }

    if len(gold) != 200 or set(ids) != set(gold):
        raise ValueError("Reference labels do not match.")

    text_column = (
        "text_mk" if args.language == "cyrillic"
        else "text_mk_latin"
    )

    for row in comments:
        if not row[text_column].strip():
            raise ValueError(
                f"Missing input for {row['comment_id']}"
            )

    system_prompt = PROMPTS[args.prompt]

    prompt_hash = hashlib.sha256(
        system_prompt.encode("utf-8")
    ).hexdigest()

    short_model = MODELS[args.model]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / (
        f"{short_model}_{args.language}_{args.prompt}.csv"
    )

    existing = (
        read_csv(output_file)
        if output_file.exists() and output_file.stat().st_size
        else []
    )

    completed = {}
    lookup = {row["comment_id"]: row for row in comments}

    for row in existing:
        cid = row["comment_id"]

        if cid in completed:
            raise ValueError(f"Duplicate prediction: {cid}")

        if cid not in lookup:
            raise ValueError(f"Unknown comment ID: {cid}")

        if (
            row["model"] != args.model
            or row["language"] != args.language
            or row["prompt_name"] != args.prompt
            or row["prompt_hash"] != prompt_hash
            or row["input_text"] != lookup[cid][text_column]
        ):
            raise ValueError(
                f"Existing results mismatch for {cid}"
            )

        if row["sentiment_predicted"] not in LABELS:
            raise ValueError(f"Invalid prediction: {cid}")

        completed[cid] = row

    print("\nMODEL:", args.model)
    print("LANGUAGE:", args.language)
    print("PROMPT:", args.prompt)
    print("Already completed:", len(completed))

    new_file = (
        not output_file.exists()
        or output_file.stat().st_size == 0
    )

    with open(
        output_file,
        "a",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if new_file:
            writer.writeheader()

        for index, row in enumerate(
            comments[:args.limit],
            start=1
        ):
            cid = row["comment_id"]

            if cid in completed:
                continue

            input_text = row[text_column]

            print(
                f"\n{index}/{args.limit} "
                f"{row['sample_id']}"
            )

            prediction, raw = classify_comment(
                input_text,
                args.model,
                system_prompt
            )

            result = {
                "sample_id": row["sample_id"],
                "comment_id": cid,
                "model": args.model,
                "language": args.language,
                "prompt_name": args.prompt,
                "prompt_hash": prompt_hash,
                "input_text": input_text,
                "sentiment_predicted": prediction,
                "raw_response": raw
            }

            writer.writerow(result)
            f.flush()

            completed[cid] = result

            print("Prediction:", prediction)

    print("\nSaved:", len(completed), "/200")
    print("File:", output_file)

    if len(completed) < 200:
        print("Partial run. Rerun to continue.")
        return

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    y_true = [gold[cid] for cid in ids]

    y_pred = [
        completed[cid]["sentiment_predicted"]
        for cid in ids
    ]

    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    print(
        "Accuracy:",
        round(accuracy_score(y_true, y_pred), 4)
    )

    print(
        "Macro-F1:",
        round(
            f1_score(
                y_true, y_pred,
                average="macro",
                labels=LABELS,
                zero_division=0
            ), 4
        )
    )

    print(
        "Cohen's kappa:",
        round(cohen_kappa_score(y_true, y_pred), 4)
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_true, y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_true, y_pred,
            labels=LABELS
        )
    )


if __name__ == "__main__":
    main()
