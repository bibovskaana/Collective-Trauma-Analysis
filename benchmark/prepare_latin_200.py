
import csv
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

INPUT_FILE = DATA_DIR / "benchmark_200_unlabeled.csv"
REVIEWED_FILE = DATA_DIR / "pilot20_mk_latin_manual.csv"
OUTPUT_FILE = DATA_DIR / "benchmark_200_latin_unlabeled.csv"


# Same transliteration rules used in our 20-comment pilot
TRANSLITERATION = {
    "а": "a", "б": "b", "в": "v", "г": "g",
    "д": "d", "ѓ": "gj", "е": "e", "ж": "zh",
    "з": "z", "ѕ": "dz", "и": "i", "ј": "j",
    "к": "k", "л": "l", "љ": "lj", "м": "m",
    "н": "n", "њ": "nj", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "ќ": "kj",
    "у": "u", "ф": "f", "х": "h", "ц": "c",
    "ч": "ch", "џ": "dzh", "ш": "sh"
}


def transliterate(text):
    result = []

    for i, char in enumerate(text):
        lower = char.lower()

        if lower not in TRANSLITERATION:
            result.append(char)
            continue

        latin = TRANSLITERATION[lower]

        if char.isupper():
            prev_upper = i > 0 and text[i - 1].isupper()
            next_upper = (
                i + 1 < len(text)
                and text[i + 1].isupper()
            )

            latin = (
                latin.upper()
                if prev_upper or next_upper
                else latin.capitalize()
            )

        result.append(latin)

    return "".join(result)


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# 1. LOAD THE 200 COMMENTS
# --------------------------------------------------

comments = read_csv(INPUT_FILE)
reviewed = read_csv(REVIEWED_FILE)

if len(comments) != 200:
    raise ValueError("Expected exactly 200 comments.")

if len(reviewed) != 20:
    raise ValueError("Expected 20 reviewed Latin comments.")

comment_ids = [row["comment_id"] for row in comments]

if len(set(comment_ids)) != 200:
    raise ValueError("Duplicate comment IDs in benchmark.")

reviewed_lookup = {}

for row in reviewed:
    cid = row["comment_id"]

    if cid in reviewed_lookup:
        raise ValueError(f"Duplicate reviewed ID: {cid}")

    reviewed_lookup[cid] = row

if not set(reviewed_lookup).issubset(set(comment_ids)):
    raise ValueError("Reviewed comments missing from benchmark.")


# --------------------------------------------------
# 2. TRANSLITERATE ALL 200 COMMENTS
# --------------------------------------------------

output = []

reused_count = 0
generated_count = 0
edited_count = 0
unconverted = []

for row in comments:
    cid = row["comment_id"]
    text_mk = row["text_mk"]

    if not text_mk.strip():
        raise ValueError(f"Empty text_mk for {cid}")

    automatic_latin = transliterate(text_mk)

    if cid in reviewed_lookup:
        reviewed_row = reviewed_lookup[cid]

        if reviewed_row["text_mk"] != text_mk:
            raise ValueError(
                f"Reviewed text_mk mismatch: {cid}"
            )

        latin = reviewed_row["text_mk_latin"]

        if not latin.strip():
            raise ValueError(
                f"Empty reviewed Latin version: {cid}"
            )

        if latin != automatic_latin:
            edited_count += 1

        reused_count += 1

    else:
        latin = automatic_latin
        generated_count += 1

    # Detect Cyrillic characters not covered by our mapping
    if re.search(r"[\u0400-\u04FF]", latin):
        unconverted.append(cid)

    output_row = dict(row)
    output_row["text_mk_latin"] = latin

    output.append(output_row)


# --------------------------------------------------
# 3. VALIDATE AND SAVE
# --------------------------------------------------

if len(output) != 200:
    raise ValueError("Output does not contain 200 comments.")

if unconverted:
    print("\nWARNING: Unconverted Cyrillic characters in:")
    for cid in unconverted:
        print(" -", cid)

    print("\nReview these comments before sharing.")


fields = list(comments[0].keys()) + ["text_mk_latin"]

save_csv(OUTPUT_FILE, output, fields)


# --------------------------------------------------
# 4. SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("LATIN BENCHMARK PREPARED")
print("=" * 50)

print("Total comments:", len(output))
print("Reviewed versions reused:", reused_count)
print("Automatically transliterated:", generated_count)
print("Reviewed versions differing from auto:", edited_count)
print("Comments with remaining Cyrillic:", len(unconverted))

print("\nSaved:", OUTPUT_FILE)
