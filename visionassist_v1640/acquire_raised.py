#!/usr/bin/env python3
"""Stage Wikimedia Commons raised-object candidates without changing the main dataset."""
import argparse, csv, hashlib, json, re, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://commons.wikimedia.org/w/api.php'
SEARCHES = {
    'bollard': ['bollard sidewalk pedestrian', 'bollards pavement street', 'bollard footpath'],
    'traffic_cone': ['traffic cone sidewalk', 'traffic cones pavement road', 'orange traffic cone pedestrian'],
    'bicycle': ['bicycle parked sidewalk', 'bicycle footpath obstruction', 'bicycle pavement street'],
}
FIELDS = ['candidate_id','subtype','source_page_url','file_title','photographer','license','license_url','width','height','sha256','status','notes']
UA = 'VisionAssistAcademicDatasetCollector/1.0 (Wikimedia Commons research; contact via Wikimedia Commons)'

def request(url, params=None, binary=False):
    if params:
        url += ('&' if '?' in url else '?') + urlencode(params)
    req = Request(url, headers={'User-Agent': UA})
    with urlopen(req, timeout=35) as resp:
        return resp.read() if binary else json.load(resp)

def plain(value):
    return re.sub(r'<[^>]+>', '', str(value or '')).strip()

def extmeta(info, key):
    return plain(info.get('extmetadata', {}).get(key, {}).get('value', ''))

def existing_hashes(root):
    p = root / 'image_manifest.csv'
    if not p.exists():
        raise FileNotFoundError(f'Missing manifest: {p}')
    with p.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    return rows, {r['sha256'].strip().lower() for r in rows if r.get('sha256')}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='datasets/v1355_hazard_collection')
    parser.add_argument('--per-subtype', type=int, default=5)
    parser.add_argument('--max-downloads', type=int, default=90)
    args = parser.parse_args()
    root = Path(args.root)
    existing, hashes = existing_hashes(root)
    out = root / 'staging' / 'downloads' / 'raised_object' / 'batch_v1640'
    out.mkdir(parents=True, exist_ok=True)
    report = out / 'candidate_report.csv'
    records = []
    seen_titles = set()
    downloads = 0
    for subtype, terms in SEARCHES.items():
        collected = 0
        for term in terms:
            if collected >= args.per_subtype or downloads >= args.max_downloads:
                break
            try:
                result = request(API, {'action':'query','generator':'search','gsrsearch':f'filetype:bitmap {term}',
                    'gsrnamespace':6,'gsrlimit':40,'prop':'imageinfo','iiprop':'url|size|extmetadata','format':'json'})
            except Exception as e:
                print(f'Search error {term}: {e}')
                continue
            pages = result.get('query', {}).get('pages', {})
            for page in pages.values():
                if collected >= args.per_subtype or downloads >= args.max_downloads:
                    break
                title = page.get('title', '')
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                infos = page.get('imageinfo') or []
                if not infos:
                    continue
                info = infos[0]
                url = info.get('url', '')
                w, h = int(info.get('width',0)), int(info.get('height',0))
                if min(w,h) < 450 or not url.lower().split('?')[0].endswith(('.jpg','.jpeg','.png')):
                    continue
                lic = extmeta(info, 'LicenseShortName')
                licurl = extmeta(info, 'LicenseUrl')
                author = extmeta(info, 'Artist')
                if not lic or not licurl or not author:
                    continue
                if not (lic.upper().startswith('CC BY') or lic.upper() in ('CC0','PUBLIC DOMAIN','PD')):
                    continue
                try:
                    data = request(url, binary=True)
                    downloads += 1
                    if len(data) > 15_000_000 or len(data) < 15000:
                        continue
                    sha = hashlib.sha256(data).hexdigest()
                    if sha in hashes:
                        continue
                    # Keep the original encoded format; verify with Pillow.
                    from io import BytesIO
                    from PIL import Image
                    with Image.open(BytesIO(data)) as im:
                        im.verify()
                    cid = {'bollard':'BL','traffic_cone':'TC','bicycle':'BC'}[subtype] + f'{21+collected:03d}'
                    suffix = '.png' if url.lower().split('?')[0].endswith('.png') else '.jpg'
                    path = out / f'{cid}{suffix}'
                    if path.exists():
                        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                            print(f'Existing candidate differs: {path}; skipping')
                            continue
                    else:
                        path.write_bytes(data)
                    records.append({'candidate_id':cid,'subtype':subtype,
                        'source_page_url':info.get('descriptionurl',''), 'file_title':title,
                        'photographer':author,'license':lic,'license_url':licurl,
                        'width':w,'height':h,'sha256':sha,
                        'status':'pending_visual_license_and_annotation_review',
                        'notes':f'Local file: {path.name}; source page/license requires human verification'})
                    hashes.add(sha)
                    collected += 1
                    print(f'  {cid}: {subtype}, {w}x{h}, {lic}, {path.name}')
                except Exception as e:
                    print(f'  Skip {title}: {str(e)[:120]}')
                time.sleep(0.15)
        print(f'{subtype}: staged {collected}/{args.per_subtype}')
    with report.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(f'\nSTAGED {len(records)} candidates; existing manifest unchanged ({len(existing)} entries).')
    print(f'Report: {report}')
    print('Review candidate images and Commons licensing before annotation or import.')

if __name__ == '__main__':
    main()
