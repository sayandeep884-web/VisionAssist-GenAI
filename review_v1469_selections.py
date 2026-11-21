from pathlib import Path
import pandas as pd

ROOT = Path("datasets/v1355_hazard_collection")

INPUT = ROOT / "staging/metadata/v1467_duplicates.csv"
OUTPUT = ROOT / "staging/metadata/v1469_visual_selections.csv"

df = pd.read_csv(INPUT, dtype=str).fillna("")

# Positions correspond to the four contact sheets
# reviewed in V14.68.
# Zero-based positions within each class.

decisions = {
    "backpack": {
        "candidate": [],
        "review": [2, 6],
    },
    "bicycle": {
        "candidate": [0, 1, 2, 5, 6, 8],
        "review": [3],
    },
    "chair": {
        "candidate": [0, 4, 6, 8],
        "review": [1, 5, 7],
    },
    "suitcase": {
        "candidate": [1, 2, 7],
        "review": [0, 5, 6],
    },
}

df["class_name"] = df["image"].apply(
    lambda path: Path(path).parts[
        Path(path).parts.index("openimages") + 1
    ]
)

df["visual_status"] = "low_priority"
df["review_notes"] = ""

for class_name, config in decisions.items():

    subset = df[
        (df["class_name"] == class_name)
        & (df["status"] == "UNIQUE_CANDIDATE")
    ].sort_values("image")

    indices = list(subset.index)

    for position, row_index in enumerate(indices):

        if position in config["candidate"]:
            df.at[row_index, "visual_status"] = "candidate"

        elif position in config["review"]:
            df.at[row_index, "visual_status"] = "annotation_review"

        if class_name == "backpack":
            df.at[row_index, "review_notes"] = (
                "Supplementary class; outside original 20 subtypes"
            )

# Duplicates must never be selected.
df.loc[
    df["status"] == "EXACT_DUPLICATE",
    "visual_status"
] = "duplicate_excluded"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nV14.69 - VISUAL REVIEW CONSOLIDATION")
print("=" * 60)

print("\nREVIEW STATUS")
print("-" * 60)
print(df["visual_status"].value_counts().to_string())

print("\nMAIN DATASET CANDIDATES")
print("-" * 60)

main = df[
    (df["visual_status"] == "candidate")
    & (df["class_name"] != "backpack")
]

print(main.groupby("class_name").size().to_string())
print("\nTotal main candidates:", len(main))

print("\nSaved:", OUTPUT)
print("Original images unchanged.")
print("Main manifest unchanged.")
