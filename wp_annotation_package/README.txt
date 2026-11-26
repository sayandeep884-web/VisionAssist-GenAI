Run from VisionAssist project root:
python .\wp_annotation_package\annotate_wp.py

Requires Pillow (PIL). Creates preview images and proposed_boxes.csv in:
datasets\v1355_hazard_collection\staging\annotations_pending_review\water_or_puddle\

Boxes are approximate and require human review before import. The script does NOT alter image_manifest.csv or move originals.
