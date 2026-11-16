from pathlib import Path
from datetime import datetime
import pandas as pd

# =====================================================
# V12.1 EXPERIMENTAL RESULTS CONSOLIDATION
# =====================================================

FILES = {
    "V11.4 Hybrid Selection":
        "runs/v11_learned_ranking/v114_summary.csv",

    "V11.5 Error Analysis":
        "runs/v11_learned_ranking/v115_summary.csv",

    "V11.8 Independent Validation":
        "runs/v118_validation/v118_summary.csv",

    "V11.9 Ranking Diagnostic":
        "runs/v119_ranking_diagnostic/v119_ranking_diagnostic.csv",

    "V12.0 Diversity Hybrid":
        "runs/v120_diversity_hybrid/v120_summary.csv",
}

OUTPUT_DIR = Path("runs/v121_experiment_report")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_experiments():
    experiments = {}

    for name, filename in FILES.items():
        path = Path(filename)

        if not path.exists():
            print(f"[MISSING] {filename}")
            continue

        df = pd.read_csv(path)
        experiments[name] = df

        print(
            f"[LOADED] {name}: "
            f"{len(df)} rows, "
            f"{len(df.columns)} columns"
        )

    return experiments


def format_table(df):
    return df.to_markdown(index=False)


def build_report(experiments):
    lines = [
        "# VisionAssist-GenAI",
        "## V12.1 Experimental Results Report",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "### Project Objective",
        "",
        "Evaluate camera-based visual hazard proposal "
        "generation and ranking for an assistive "
        "navigation prototype.",
        "",
        "### Evaluation Notes",
        "",
        "- V9 development dataset contains 20 images.",
        "- The proposal dataset contains 5,048 proposals.",
        "- V11.4 and V12.0 use grouped five-fold "
        "cross-validation by image.",
        "- V11.8 contains four independently collected "
        "diagnostic images.",
        "- IoU-based proposal recall is not equivalent "
        "to navigation accuracy or user safety.",
        "",
    ]

    for experiment_name, df in experiments.items():
        lines.extend([
            f"### {experiment_name}",
            "",
            format_table(df),
            "",
        ])

    lines.extend([
        "### Key Findings",
        "",
        "1. On the V9 development dataset, the "
        "original Hybrid 4:1 method achieved "
        "70% Recall@IoU 0.30 and 30% Recall@IoU 0.50.",
        "",
        "2. The baseline achieved 60% Recall@IoU 0.30 "
        "and 30% Recall@IoU 0.50.",
        "",
        "3. The V12.0 diversity-aware RF hybrid achieved "
        "55% Recall@IoU 0.30 and did not outperform "
        "the original hybrid.",
        "",
        "4. The four-image V11.8 diagnostic evaluation "
        "showed weaker generalization performance. "
        "The original hybrid achieved 25% "
        "Recall@IoU 0.30.",
        "",
        "5. V11.9 diagnostics identified both "
        "candidate-generation limitations and "
        "proposal-ranking failures.",
        "",
        "### Limitations",
        "",
        "- The development dataset is small.",
        "- The four V11.8 images are insufficient "
        "for reliable generalization estimates.",
        "- Some hazards are absent from the "
        "candidate pool or ranked too low.",
        "- No real-world navigation safety has "
        "been established by these experiments.",
        "",
        "### Recommended Next Steps",
        "",
        "1. Freeze the Hybrid 4:1 method as the "
        "current development-stage reference.",
        "2. Collect and annotate additional "
        "independent images.",
        "3. Evaluate the frozen method on an "
        "untouched test dataset.",
        "4. Report localization performance "
        "separately from end-to-end navigation results.",
        "",
    ])

    return "\n".join(lines)


def main():
    print("\nVISIONASSIST V12.1 REPORT GENERATOR")
    print("=" * 60)

    experiments = load_experiments()

    if len(experiments) != len(FILES):
        raise RuntimeError(
            "Some experiment files could not be loaded."
        )

    # Save an exact copy of all source rows
    combined_rows = []

    for name, df in experiments.items():
        copy = df.copy()
        copy.insert(0, "experiment", name)
        combined_rows.append(copy)

    combined = pd.concat(
        combined_rows,
        ignore_index=True,
        sort=False
    )

    combined_path = (
        OUTPUT_DIR / "v121_all_experiments.csv"
    )

    combined.to_csv(combined_path, index=False)

    # Generate Markdown report
    report = build_report(experiments)

    report_path = (
        OUTPUT_DIR / "v121_experimental_report.md"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("V12.1 REPORT GENERATED")
    print("=" * 60)

    print(f"Experiments loaded: {len(experiments)}")
    print(f"Total source rows: {len(combined)}")

    print("\nOutput files:")
    print(combined_path)
    print(report_path)


if __name__ == "__main__":
    main()