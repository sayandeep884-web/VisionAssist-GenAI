VisionAssist WP023 + WP024 controlled importer

Extract this ZIP into your VisionAssist project root.
Dry run:
 python .\visionassist_wp023_wp024_import\import_wp023_wp024.py
Commit only after PRECHECK PASS:
 python .\visionassist_wp023_wp024_import\import_wp023_wp024.py --commit

The script reads staged JPGs, candidate_report.csv, and wp023_wp024_boxes.csv from existing project paths. It expects 36 existing manifest rows and exact approved image hashes, dimensions, coordinates, and recorded source metadata. It backs up the manifest, copies images and JSON annotations, and atomically replaces the manifest after checks. It does not independently verify Wikimedia license claims or visual accuracy.
