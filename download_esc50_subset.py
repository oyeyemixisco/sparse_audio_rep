
import csv
import io
import random
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "karolpiczak/ESC-50/master/"
)

ROOT = Path("data/ESC-50")
TRACKS_PER_FOLD = 4
SEED = 42

(ROOT / "audio").mkdir(parents=True, exist_ok=True)
(ROOT / "meta").mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)

print("Downloading dataset metadata...", flush=True)

with urllib.request.urlopen(
    BASE_URL + "meta/esc50.csv", timeout=60
) as response:
    content = response.read().decode("utf-8")

reader = csv.DictReader(io.StringIO(content))
rows = list(reader)
fields = reader.fieldnames

# Use the official ESC-10 categories
rows = [
    row for row in rows
    if row["esc10"].lower() == "true"
]

categories = sorted({row["category"] for row in rows})
selected = []

for category in categories:
    for fold in range(1, 6):
        candidates = [
            row for row in rows
            if row["category"] == category
            and int(row["fold"]) == fold
        ]

        selected.extend(
            rng.sample(
                candidates,
                min(TRACKS_PER_FOLD, len(candidates))
            )
        )

completed = []

for i, row in enumerate(selected, 1):
    filename = row["filename"]
    destination = ROOT / "audio" / filename

    try:
        if not destination.exists():
            with urllib.request.urlopen(
                BASE_URL + "audio/" + filename,
                timeout=60
            ) as response:
                destination.write_bytes(response.read())

        completed.append(row)

        print(
            f"[{i}/{len(selected)}] "
            f"{row['category']} - {filename}",
            flush=True
        )

    except Exception as error:
        print(f"Failed: {filename}: {error}")

with open(
    ROOT / "meta/esc50.csv", "w", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(completed)

print("\nDownload complete.")
print("Audio files:", len(completed))
print("Categories:", len(categories))
