VisionAssist V16.25 controlled import for WP021 and WP022.
Run from VisionAssist project root:
  python visionassist_wp_import\import_wp.py
  python visionassist_wp_import\import_wp.py --commit
Requires Pillow. Does not modify any existing image, and refuses duplicate IDs/hashes. Creates a timestamped manifest backup. After import, run your established full dataset integrity audit. The image boxes are approximate, not pixel-accurate segmentation.
