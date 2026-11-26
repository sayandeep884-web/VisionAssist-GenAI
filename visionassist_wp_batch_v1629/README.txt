VisionAssist V16.29 — candidate staging only (WP023–WP032)

Requirements: Python with Pillow (PIL). Run from VisionAssist project root.

python .\visionassist_wp_batch_v1629\acquire_batch.py --limit 10

Uses Wikimedia Commons API search. Downloads smaller-resolution candidate photos and generates a CSV and contact sheet in:
datasets\v1355_hazard_collection\staging\downloads\water_or_puddle\batch_wp023_wp032\

Important: Candidates are NOT verified, annotated, or imported. Search can return irrelevant results; visually review and verify provenance/licenses. This script will not modify image_manifest.csv. It will refuse to overwrite an existing candidate report.

If a request gets HTTP 429, stop and try later instead of repeatedly retrying.
