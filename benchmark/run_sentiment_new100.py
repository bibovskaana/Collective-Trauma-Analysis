
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = DATA_DIR / "benchmark_100_new_unlabeled.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"

PROMPT_VERSION = "sentiment_3class_v1"

MODELS = {
    "llama3.1:8b": "llama",
    "gemma3:4b": "gemma",
    "domestic-yak:8b-q4": "domestic_yak"
}

LABELS = ["negative", "neutral", "positive"]

FIELDNAMES = [
    "sample_id",
    "comment_id",
    "input_representation",
    "input_text",
    "model",
    "prompt_version",
    "sentiment_predicted",
    "raw_response",
    "source"
]


# --------------------------------------------------
# 2. ORIGINAL CLASSIFICATION PROMPT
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


# --------------------------------------------------
# 3. CSV HELPERS
# --------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_comments():
    comments = read_csv(INPUT_FILE)

    ids = [row["comment_id"] for row in comments]

    if len(comments) != 100 or len(set(ids)) != 100:
        raise ValueError(
            "Expected exactly 100 unique new comments."
        )

    for row in comments:
        if not row["text"].strip() or not row["text_mk"].strip():
            raise ValueError(
                f"Missing input text: {row['comment_id']}"
            )

    return comments


# --------------------------------------------------
# 4. REUSE COMPATIBLE 21-COMMENT PREDICTIONS
# --------------------------------------------------

def load_previous_predictions(model, representation, comments):

    short_name = MODELS[model]

    previous_file = (
        RESULTS_DIR /
        f"benchmark21_{short_name}_{representation}_v2.csv"
    )

    if not previous_file.exists():
        return {}

    text_column = (
        "text" if representation == "original" else "text_mk"
    )

    comments_by_id = {
        row["comment_id"]: row for row in comments
    }

    reusable = {}

    for row in read_csv(previous_file):
        cid = row["comment_id"]

        if cid not in comments_by_id:
            continue

        if row["model"] != model:
            raise ValueError(
                f"Model mismatch in previous predictions: {cid}"
            )

        if row["prompt_version"] != PROMPT_VERSION:
            raise ValueError(
                f"Prompt mismatch in previous predictions: {cid}"
            )

        if row[text_column] != comments_by_id[cid][text_column]:
            raise ValueError(
                f"Input text mismatch for {cid}"
            )

        if cid in reusable:
            raise ValueError(
                f"Duplicate previous prediction: {cid}"
            )

        prediction = row["sentiment_predicted"]

        if prediction not in LABELS:
            raise ValueError(
                f"Invalid previous prediction: {prediction}"
            )

        reusable[cid] = row

    return reusable


# --------------------------------------------------
# 5. CLASSIFICATION WITH OLLAMA
# --------------------------------------------------

def classify_comment(text, model):

    prompt = f"""
Classify the sentiment of this YouTube comment.

Comment:
{text}
"""

    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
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

    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        details = error.read().decode(
            "utf-8", errors="replace"
        )
        print("\nOLLAMA HTTP ERROR:", error.code)
        print(details)
        raise

    except URLError as error:
        print("\nOLLAMA CONNECTION ERROR:")
        print(error.reason)
        raise

    raw_response = result["response"]

    prediction = json.loads(raw_response)

    sentiment = prediction["sentiment"]

    if sentiment not in LABELS:
        raise ValueError(
            f"Invalid sentiment: {sentiment}"
        )

    return sentiment, raw_response


# --------------------------------------------------
# 6. MAIN EXPERIMENT
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS.keys()
    )

    parser.add_argument(
        "--representation",
        choices=["original", "processed"],
        default="original"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if not 1 <= args.limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")

    model = args.model
    representation = args.representation

    text_column = (
        "text" if representation == "original" else "text_mk"
    )

    comments = load_comments()

    RESULTS_DIR.mkdir(exist_ok=True)

    short_name = MODELS[model]

    output_file = (
        RESULTS_DIR /
        f"benchmark200_new100_{short_name}_{representation}.csv"
    )

    comment_lookup = {
        row["comment_id"]: row for row in comments
    }

    # Previously saved results from this script
    completed = {}

    if output_file.exists():

        with open(
            output_file,
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reader = csv.DictReader(f)

            if reader.fieldnames != FIELDNAMES:
                raise ValueError(
                    "Existing output has incompatible columns."
                )

            for row in reader:
                cid = row["comment_id"]

                if cid in completed:
                    raise ValueError(
                        f"Duplicate completed prediction: {cid}"
                    )

                if cid not in comment_lookup:
                    raise ValueError(
                        f"Unknown comment ID in output: {cid}"
                    )

                if (
                    row["model"] != model
                    or row["prompt_version"] != PROMPT_VERSION
                    or row["input_representation"] != representation
                ):
                    raise ValueError(
                        f"Existing output settings mismatch: {cid}"
                    )

                if row["input_text"] != comment_lookup[cid][text_column]:
                    raise ValueError(
                        f"Existing input text mismatch: {cid}"
                    )

                if row["sentiment_predicted"] not in LABELS:
                    raise ValueError(
                        f"Invalid saved prediction: {cid}"
                    )

                completed[cid] = row

    # Previously saved results from 21-comment V2
    reusable = load_previous_predictions(
        model, representation, comments
    )

    new_file = (
        not output_file.exists()
        or output_file.stat().st_size == 0
    )

    print("\nMODEL:", model)
    print("REPRESENTATION:", representation)
    print("Comments requested:", args.limit)
    print("Already completed:", len(completed))
    print("Reusable previous predictions:", len(reusable))

    generated_count = 0
    reused_count = 0

    with open(
        output_file,
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES
        )

        if new_file:
            writer.writeheader()

        for index, comment in enumerate(
            comments[:args.limit], start=1
        ):

            cid = comment["comment_id"]

            if cid in completed:
                print(f"Skipping {index}/{args.limit}: completed")
                continue

            text = comment[text_column]

            if cid in reusable:

                previous = reusable[cid]

                sentiment = previous["sentiment_predicted"]
                raw_response = previous["raw_response"]

                source = "reused_benchmark21"

                reused_count += 1

            else:

                print(f"\nProcessing {index}/{args.limit}")
                print("Sample:", comment["sample_id"])
                print("Comment:", text[:120])

                sentiment, raw_response = classify_comment(
                    text, model
                )

                source = "new_inference"

                generated_count += 1

            writer.writerow({
                "sample_id": comment["sample_id"],
                "comment_id": cid,
                "input_representation": representation,
                "input_text": text,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "sentiment_predicted": sentiment,
                "raw_response": raw_response,
                "source": source
            })

            f.flush()

            print(f"{index}/{args.limit} -> {sentiment} [{source}]")

    print("\nEXPERIMENT COMPLETED")
    print("New predictions:", generated_count)
    print("Reused predictions:", reused_count)
    print("Saved to:", output_file)


if __name__ == "__main__":
    main()
