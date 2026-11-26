V16.41 Wikimedia Commons conservative/resumable acquisition.
From VisionAssist project root:
python .\visionassist_v1641\acquire_raised.py --contact "your-real-email@example.com"
Replace placeholder with your own actual contact address or Commons user page URL.
Requires Pillow. Stages only; does not import into dataset.
Stop immediately on HTTP 429/503; respect Retry-After and wait before resuming.
