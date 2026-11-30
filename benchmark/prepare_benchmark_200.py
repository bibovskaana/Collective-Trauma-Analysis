
import csv
from pathlib import Path
from collections import Counter


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

# This script is inside benchmark/
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "datasets"

CORPUS_FILE = DATA_DIR / "comments_mk_en.csv"

OLD_BENCHMARK = DATA_DIR / "benchmark_100_unlabeled.csv"
OLD_LABELS = DATA_DIR / "manual_labels.csv"

NEW_LABELS = DATA_DIR / "manual_labels_200.csv"

OUTPUT_NEW = DATA_DIR / "benchmark_100_new_unlabeled.csv"
OUTPUT_FULL = DATA_DIR / "benchmark_200_unlabeled.csv"

PREVIOUS_ADDITIONS = DATA_DIR / "benchmark_21_new_v2.csv"

SENTIMENT_LABELS = {
    "negative",
    "neutral",
    "positive"
}

FIELDS = [
    "sample_id",
    "comment_id",
    "video_id",
    "published_at",
    "is_reply",
    "text",
    "text_mk"
]


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    with open(
        path,
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)


def create_lookup(rows, name):

    lookup = {}

    for row in rows:

        cid = row["comment_id"].strip()

        if not cid:
            raise ValueError(
                f"Missing comment ID in {name}"
            )

        if cid in lookup:
            raise ValueError(
                f"Duplicate comment ID in {name}: {cid}"
            )

        lookup[cid] = row

    return lookup


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

print("\nLoading datasets...")

corpus = read_csv(CORPUS_FILE)

old_comments = read_csv(OLD_BENCHMARK)

old_labels = read_csv(OLD_LABELS)

labels_200 = read_csv(NEW_LABELS)


# --------------------------------------------------
# 4. VALIDATE DATASETS
# --------------------------------------------------

corpus_lookup = create_lookup(corpus, "corpus")

old_benchmark_lookup = create_lookup(
    old_comments,
    "original benchmark"
)

old_label_lookup = create_lookup(
    old_labels,
    "original labels"
)

new_label_lookup = create_lookup(
    labels_200,
    "200 labels"
)

if len(old_comments) != 100:
    raise ValueError(
        "Original benchmark must have 100 comments."
    )

if len(old_labels) != 100:
    raise ValueError(
        "Original labels must have 100 comments."
    )

if len(labels_200) != 200:
    raise ValueError(
        "New annotations must have 200 comments."
    )

old_ids = set(old_benchmark_lookup)
new_ids = set(new_label_lookup)

if set(old_label_lookup) != old_ids:
    raise ValueError(
        "Original benchmark and labels do not match."
    )

if not old_ids.issubset(new_ids):
    raise ValueError(
        "Some original comments are missing from the 200 labels."
    )


# --------------------------------------------------
# 5. VERIFY HUMAN ANNOTATIONS
# --------------------------------------------------

print("Checking human annotations...")

for cid, row in new_label_lookup.items():

    sentiment = row["sentiment_name"].strip().lower()

    if sentiment not in SENTIMENT_LABELS:
        raise ValueError(
            f"Invalid sentiment for {cid}: {sentiment}"
        )

    if cid not in corpus_lookup:
        raise ValueError(
            f"Comment missing from corpus: {cid}"
        )

    corpus_text = corpus_lookup[cid]["text_mk"].strip()
    labeled_text = row["text_mk"].strip()

    if corpus_text != labeled_text:
        raise ValueError(
            f"Processed text mismatch: {cid}"
        )


# --------------------------------------------------
# 6. VERIFY ORIGINAL 100 LABELS
# --------------------------------------------------

print("Checking original benchmark labels...")

for cid in old_ids:

    old_sentiment = (
        old_label_lookup[cid]["sentiment_name"]
        .strip()
        .lower()
    )

    new_sentiment = (
        new_label_lookup[cid]["sentiment_name"]
        .strip()
        .lower()
    )

    if old_sentiment != new_sentiment:
        raise ValueError(
            f"Original label changed: {cid}"
        )


# --------------------------------------------------
# 7. PRESERVE ORIGINAL 100 COMMENTS
# --------------------------------------------------

original_100 = []

for row in old_comments:

    cid = row["comment_id"]

    if cid not in corpus_lookup:
        raise ValueError(
            f"Original comment missing from corpus: {cid}"
        )

    original_100.append({
        field: row[field]
        for field in FIELDS
    })


# --------------------------------------------------
# 8. PREPARE 100 NEW COMMENTS
# --------------------------------------------------

additional_ids = [
    row["comment_id"]
    for row in labels_200
    if row["comment_id"] not in old_ids
]

if len(additional_ids) != 100:
    raise ValueError(
        f"Expected 100 new comments, found {len(additional_ids)}"
    )

new_100 = []

for index, cid in enumerate(
    additional_ids,
    start=1
):

    source = corpus_lookup[cid]

    new_100.append({
        "sample_id": f"C{index:03d}",
        "comment_id": cid,
        "video_id": source["video_id"],
        "published_at": source["published_at"],
        "is_reply": source["is_reply"],
        "text": source["text"],
        "text_mk": source["text_mk"]
    })


# --------------------------------------------------
# 9. COMBINE AND VALIDATE
# --------------------------------------------------

all_comments = original_100 + new_100

all_comment_ids = [
    row["comment_id"]
    for row in all_comments
]

if len(all_comments) != 200:
    raise ValueError(
        "Combined benchmark must contain 200 comments."
    )

if len(set(all_comment_ids)) != 200:
    raise ValueError(
        "Duplicate comments in combined benchmark."
    )

if set(all_comment_ids) != new_ids:
    raise ValueError(
        "Benchmark IDs do not match the human annotations."
    )


# --------------------------------------------------
# 10. CHECK OVERLAP WITH PREVIOUS V2
# --------------------------------------------------

if PREVIOUS_ADDITIONS.exists():

    previous_rows = read_csv(PREVIOUS_ADDITIONS)

    previous_ids = {
        row["comment_id"]
        for row in previous_rows
    }

    overlap = set(additional_ids) & previous_ids

    print("\nOverlap with previous 21 additions:", len(overlap))

    if overlap:
        print(
            "Some predictions may already be available "
            "from the earlier exploratory benchmark."
        )


# --------------------------------------------------
# 11. PRINT LABEL DISTRIBUTION
# --------------------------------------------------

distribution = Counter(
    row["sentiment_name"].strip().lower()
    for row in labels_200
)

print("\nSENTIMENT DISTRIBUTION")

for label in [
    "negative",
    "neutral",
    "positive"
]:
    print(label, distribution[label])


# --------------------------------------------------
# 12. SAVE FILES
# --------------------------------------------------

save_csv(OUTPUT_NEW, new_100)
save_csv(OUTPUT_FULL, all_comments)


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 50)
print("BENCHMARK 200 PREPARED SUCCESSFULLY")
print("=" * 50)

print("Original comments:", len(original_100))
print("New comments:", len(new_100))
print("Total comments:", len(all_comments))

print("\nFILES CREATED")
print(OUTPUT_NEW)
print(OUTPUT_FULL)

print("\nOriginal benchmark files were not modified.")
