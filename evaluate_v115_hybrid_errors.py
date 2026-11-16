import json
from pathlib import Path

import pandas as pd


# =====================================================
# CONFIGURATION
# =====================================================

INPUT_CSV = Path(
    "runs/v11_learned_ranking/v114_results.csv"
)

OUTPUT_DIR = Path("runs/v11_learned_ranking")

DETAIL_CSV = OUTPUT_DIR / "v115_error_analysis.csv"
SUMMARY_CSV = OUTPUT_DIR / "v115_summary.csv"
CATEGORY_CSV = OUTPUT_DIR / "v115_category_analysis.csv"
SUMMARY_JSON = OUTPUT_DIR / "v115_summary.json"

BASELINE = "baseline_only"
HYBRID = "hybrid_4_1"

EPSILON = 1e-4


# =====================================================
# MAIN
# =====================================================

def main():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(INPUT_CSV)

    required = {
        "image",
        "category",
        "configuration",
        "best_iou",
        "selected_proposal_ids",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = df[
        df["configuration"].isin(
            [BASELINE, HYBRID]
        )
    ].copy()

    if df.duplicated(
        ["image", "configuration"]
    ).any():
        raise ValueError(
            "Duplicate image/configuration records."
        )

    pivot = df.pivot(
        index=["image", "category"],
        columns="configuration",
        values="best_iou"
    ).reset_index()

    pivot.columns.name = None

    if BASELINE not in pivot or HYBRID not in pivot:
        raise ValueError(
            "Baseline or hybrid results missing."
        )

    pivot = pivot.rename(
        columns={
            BASELINE: "baseline_iou",
            HYBRID: "hybrid_iou",
        }
    )

    pivot["iou_difference"] = (
        pivot["hybrid_iou"]
        - pivot["baseline_iou"]
    )

    def classify_difference(diff):

        if diff > EPSILON:
            return "improved"

        if diff < -EPSILON:
            return "worse"

        return "unchanged"

    pivot["status"] = (
        pivot["iou_difference"]
        .apply(classify_difference)
    )

    for threshold, suffix in [
        (0.30, "030"),
        (0.50, "050"),
    ]:

        baseline_match = (
            pivot["baseline_iou"] >= threshold
        )

        hybrid_match = (
            pivot["hybrid_iou"] >= threshold
        )

        pivot[f"baseline_match_{suffix}"] = (
            baseline_match.astype(int)
        )

        pivot[f"hybrid_match_{suffix}"] = (
            hybrid_match.astype(int)
        )

        def match_change(b, h):

            if not b and h:
                return "recovered"

            if b and not h:
                return "lost"

            if b and h:
                return "both_matched"

            return "both_missed"

        pivot[f"change_{suffix}"] = [
            match_change(b, h)
            for b, h in zip(
                baseline_match,
                hybrid_match
            )
        ]

    # Attach selected proposal IDs.
    selections = df.pivot(
        index=["image", "category"],
        columns="configuration",
        values="selected_proposal_ids"
    ).reset_index()

    selections.columns.name = None

    selections = selections.rename(
        columns={
            BASELINE: "baseline_proposals",
            HYBRID: "hybrid_proposals",
        }
    )

    pivot = pivot.merge(
        selections,
        on=["image", "category"],
        validate="one_to_one"
    )

    pivot = pivot.sort_values(
        ["category", "image"]
    ).reset_index(drop=True)

    pivot.to_csv(
        DETAIL_CSV,
        index=False
    )

    # =================================================
    # OVERALL SUMMARY
    # =================================================

    summary = {
        "images": len(pivot),
        "improved": int(
            (pivot["status"] == "improved").sum()
        ),
        "worse": int(
            (pivot["status"] == "worse").sum()
        ),
        "unchanged": int(
            (pivot["status"] == "unchanged").sum()
        ),
        "recovered_030": int(
            (pivot["change_030"] == "recovered").sum()
        ),
        "lost_030": int(
            (pivot["change_030"] == "lost").sum()
        ),
        "recovered_050": int(
            (pivot["change_050"] == "recovered").sum()
        ),
        "lost_050": int(
            (pivot["change_050"] == "lost").sum()
        ),
        "baseline_average_iou": float(
            pivot["baseline_iou"].mean()
        ),
        "hybrid_average_iou": float(
            pivot["hybrid_iou"].mean()
        ),
        "average_iou_difference": float(
            pivot["iou_difference"].mean()
        ),
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        SUMMARY_CSV,
        index=False
    )

    # =================================================
    # CATEGORY ANALYSIS
    # =================================================

    category_rows = []

    for category, subset in pivot.groupby(
        "category",
        sort=True
    ):

        category_rows.append({
            "category": category,
            "images": len(subset),
            "improved": int(
                (subset["status"] == "improved").sum()
            ),
            "worse": int(
                (subset["status"] == "worse").sum()
            ),
            "unchanged": int(
                (subset["status"] == "unchanged").sum()
            ),
            "baseline_average_iou": float(
                subset["baseline_iou"].mean()
            ),
            "hybrid_average_iou": float(
                subset["hybrid_iou"].mean()
            ),
            "average_iou_difference": float(
                subset["iou_difference"].mean()
            ),
            "recovered_030": int(
                (subset["change_030"] == "recovered").sum()
            ),
            "lost_030": int(
                (subset["change_030"] == "lost").sum()
            ),
        })

    category_df = pd.DataFrame(
        category_rows
    )

    category_df.to_csv(
        CATEGORY_CSV,
        index=False
    )

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "experiment": (
                    "V11.5 Hybrid Selection Error Analysis"
                ),
                "comparison": (
                    "baseline_only vs hybrid_4_1"
                ),
                "summary": summary,
                "categories": category_rows,
            },
            file,
            indent=4
        )

    # =================================================
    # PRINT RESULTS
    # =================================================

    print("\nVISIONASSIST V11.5 ERROR ANALYSIS")
    print("=" * 75)

    for _, row in pivot.iterrows():

        print(
            f"{row['image']} | "
            f"Baseline={row['baseline_iou']:.3f} | "
            f"Hybrid={row['hybrid_iou']:.3f} | "
            f"Difference={row['iou_difference']:+.3f} | "
            f"{row['status']}"
        )

    print("\nOVERALL SUMMARY")
    print("-" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nCATEGORY SUMMARY")
    print("-" * 75)

    print(
        category_df.to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(DETAIL_CSV)
    print(SUMMARY_CSV)
    print(CATEGORY_CSV)
    print(SUMMARY_JSON)

    print("\nV11.5 EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
