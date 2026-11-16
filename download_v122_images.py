
import csv
import io
import re
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

# ==========================================
# VISIONASSIST V12.2 IMAGE DOWNLOADER
# ==========================================

BASE = Path("datasets/v122_independent_test")
IMAGE_DIR = BASE / "images"
MANIFEST = BASE / "download_manifest.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://commons.wikimedia.org/w/api.php"

HEADERS = {
    "User-Agent": (
        "VisionAssistResearch/1.0 "
        "(academic image dataset collection; "
        "contact: research@example.org)"
    )
}

# Replace the contact placeholder above with
# your actual project contact email before running.

SEARCHES = {
    "ground_hazard": [
        "pothole road",
        "broken pavement sidewalk",
        "damaged footpath",
        "open drain street",
    ],
    "raised_object": [
        "bollard sidewalk",
        "obstacle footpath",
        "construction barrier sidewalk",
        "pole pedestrian pavement",
    ],
    "flat_marking": [
        "zebra crossing road",
        "bicycle lane marking",
        "painted road arrow",
        "road surface marking",
    ],
    "shadow": [
        "tree shadow pavement",
        "shadow sidewalk",
        "shadows on road",
        "building shadow street",
    ],
}

# Download more candidates than needed,
# because some images will be unsuitable.
TARGETS = {
    "ground_hazard": 16,
    "raised_object": 18,
    "flat_marking": 20,
    "shadow": 20,
}

session = requests.Session()
session.headers.update(HEADERS)


def clean_text(value):
    return re.sub(r"<[^>]+>", "", value or "").strip()


def search_commons(query, limit=40):
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": 1200,
        "format": "json",
    }

    response = session.get(
        API_URL, params=params, timeout=40
    )
    response.raise_for_status()

    pages = response.json().get(
        "query", {}
    ).get("pages", {})

    results = []

    for page in pages.values():
        infos = page.get("imageinfo", [])
        if not infos:
            continue

        info = infos[0]
        metadata = info.get("extmetadata", {})

        def meta(key):
            return clean_text(
                metadata.get(key, {}).get("value", "")
            )

        results.append({
            "title": page.get("title", ""),
            "url": info.get("thumburl", info.get("url")),
            "source_url": info.get("descriptionurl", ""),
            "license": meta("LicenseShortName"),
            "license_url": meta("LicenseUrl"),
            "artist": meta("Artist"),
            "width": info.get("width", 0),
            "height": info.get("height", 0),
        })

    return results


def download_image(url, destination):
    response = session.get(url, timeout=50)
    response.raise_for_status()

    if len(response.content) > 20_000_000:
        raise ValueError("Image too large")

    with Image.open(io.BytesIO(response.content)) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        if min(img.size) < 300:
            raise ValueError("Image resolution too small")

        img.thumbnail((1600, 1600))
        img.save(destination, "JPEG", quality=90)


def existing_manifest():
    if not MANIFEST.exists():
        return [], set()

    with MANIFEST.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    used = {row["source_url"] for row in rows}
    return rows, used


def main():
    rows, used_sources = existing_manifest()

    # Start after existing images, without overwriting.
    existing_numbers = []

    for path in IMAGE_DIR.iterdir():
        match = re.match(
            r"v122_(\d+)\.", path.name, re.I
        )
        if match:
            existing_numbers.append(int(match.group(1)))

    next_number = max(existing_numbers, default=0) + 1

    fields = [
        "image",
        "suggested_category",
        "source_url",
        "license",
        "license_url",
        "artist",
        "commons_title",
    ]

    for category, queries in SEARCHES.items():
        downloaded = 0
        print(f"\nCATEGORY: {category}")

        for query in queries:
            if downloaded >= TARGETS[category]:
                break

            print(f"Searching: {query}")

            try:
                candidates = search_commons(query)
            except Exception as error:
                print("Search failed:", error)
                continue

            for item in candidates:
                if downloaded >= TARGETS[category]:
                    break

                source = item["source_url"]

                if not source or source in used_sources:
                    continue

                # Require identifiable licensing.
                if not item["license"]:
                    continue

                filename = f"v122_{next_number:03d}.jpg"
                destination = IMAGE_DIR / filename

                try:
                    download_image(item["url"], destination)
                except Exception as error:
                    print("Skipped:", str(error)[:80])
                    continue

                rows.append({
                    "image": filename,
                    "suggested_category": category,
                    "source_url": source,
                    "license": item["license"],
                    "license_url": item["license_url"],
                    "artist": item["artist"],
                    "commons_title": item["title"],
                })

                used_sources.add(source)
                next_number += 1
                downloaded += 1

                print(
                    f"[DOWNLOADED] {filename} "
                    f"({category})"
                )

                # Save after each successful download.
                with MANIFEST.open(
                    "w", newline="", encoding="utf-8"
                ) as file:
                    writer = csv.DictWriter(
                        file, fieldnames=fields
                    )
                    writer.writeheader()
                    writer.writerows(rows)

                time.sleep(0.5)

        print(
            f"Candidates collected: "
            f"{downloaded}/{TARGETS[category]}"
        )

    print("\nDOWNLOAD COMPLETE")
    print("Manifest:", MANIFEST)
    print("Review images before annotation.")


if __name__ == "__main__":
    main()