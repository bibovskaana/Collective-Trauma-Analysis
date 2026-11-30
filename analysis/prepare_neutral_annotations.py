
import csv
from pathlib import Path

BASE_DIR = Path(__file__).parent

input_file = BASE_DIR / "results" / "neutral_error_review.csv"
output_file = BASE_DIR / "datasets" / "neutral_my_annotations.csv"

# Read the existing 18 comments
with open(input_file, "r", encoding="utf-8-sig", newline="") as file:
    comments = list(csv.DictReader(file))

# Keep only the information needed for annotation
clean_comments = []

for comment in comments:
    clean_comments.append({
        "review_id": comment["review_id"],
        "comment_id": comment["comment_id"],
        "original_text": comment["original_text"],
        "text_mk": comment["text_mk"],
        "my_sentiment": "",
        "my_notes": ""
    })

# Save the clean annotation file
with open(output_file, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=clean_comments[0].keys()
    )

    writer.writeheader()
    writer.writerows(clean_comments)

print("Annotation file created!")
print("Comments:", len(clean_comments))
print("Saved to:", output_file)
