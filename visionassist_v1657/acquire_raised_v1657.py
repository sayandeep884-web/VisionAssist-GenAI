#!/usr/bin/env python3
"""Conservative, resumable Wikimedia Commons candidate staging; never edits main manifest."""
import argparse, csv, hashlib, io, json, random, re, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from PIL import Image

API = 'https://commons.wikimedia.org/w/api.php'
SEARCHES = {
    'bollard': ['bollard sidewalk pedestrian', 'bollards pavement street', 'bollard footpath'],
    'traffic_cone': ['traffic cone sidewalk', 'traffic cones pavement road', 'orange traffic cone pedestrian'],
    'bicycle': ['bicycle parked sidewalk', 'bicycle footpath obstruction', 'bicycle pavement street'],
}
FIELDS = ['candidate_id','subtype','source_page_url','file_title','photographer','license','license_url','width','height','sha256','status','notes']
PREFIX = {'bollard':'BL','traffic_cone':'TC','bicycle':'BC'}

class RateLimited(Exception): pass

def plain(value):
    return re.sub(r'<[^>]+>', '', str(value or '')).strip()

def extmeta(info, key):
    return plain(info.get('extmetadata', {}).get(key, {}).get('value', ''))

def save_report(report, records):
    tmp = report.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(records)
    tmp.replace(report)

def request(url, ua, delay, params=None, binary=False):
    if params:
        url += ('&' if '?' in url else '?') + urlencode(params)
    time.sleep(delay + random.uniform(0, 1.5))
    req = Request(url, headers={'User-Agent':ua, 'Accept':'application/json' if not binary else 'image/*'})
    try:
        with urlopen(req, timeout=45) as response:
            content = response.read(8_000_001 if binary else 4_000_001)
            if len(content) > (8_000_000 if binary else 4_000_000):
                raise ValueError('Response exceeds size limit')
            return content if binary else json.loads(content)
    except HTTPError as exc:
        if exc.code in (429, 503):
            retry_after = exc.headers.get('Retry-After', 'not supplied')
            raise RateLimited(f'HTTP {exc.code}; Retry-After={retry_after}') from exc
        raise

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='datasets/v1355_hazard_collection')
    ap.add_argument('--per-subtype', type=int, default=5)
    ap.add_argument('--delay', type=float, default=8.0)
    ap.add_argument('--contact', required=True, help='Real contact email or Commons user page URL for User-Agent')
    args = ap.parse_args()
    if args.delay < 5:
        ap.error('--delay must be >= 5 seconds')
    if '@' not in args.contact and not args.contact.startswith('https://commons.wikimedia.org/wiki/User:'):
        ap.error('--contact must be a real email address or Commons user page URL')
    ua = f'VisionAssistAcademicDatasetCollector/1.1 ({args.contact}; academic dataset curation)'
    root = Path(args.root)
    manifest = root / 'image_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        existing = list(csv.DictReader(f))
    hashes = {r['sha256'].strip().lower() for r in existing if r.get('sha256')}
    out = root / 'staging' / 'downloads' / 'raised_object' / 'batch_v1657'
    out.mkdir(parents=True, exist_ok=True)
    report = out / 'candidate_report.csv'
    if report.exists():
        with report.open(encoding='utf-8-sig', newline='') as f:
            records = list(csv.DictReader(f))
    else:
        records = []
    # Existing report entries must have their matching local image and hash to count.
    valid = []
    for r in records:
        candidates = [out / f"{r['candidate_id']}{ext}" for ext in ('.jpg','.png')]
        p = next((x for x in candidates if x.is_file()), None)
        if p is None or hashlib.sha256(p.read_bytes()).hexdigest() != r['sha256'].lower():
            print(f"Warning: ignoring missing/mismatched staged file {r['candidate_id']}")
            continue
        valid.append(r)
    records = valid
    hashes.update(r['sha256'].lower() for r in records)
    seen_titles = {r['file_title'] for r in records}

    staging_root = (
        root / 'staging' / 'downloads' / 'raised_object'
    )

    for previous_report in staging_root.glob(
        'batch_*/candidate_report.csv'
    ):
        if previous_report.resolve() == report.resolve():
            continue

        with previous_report.open(
            encoding='utf-8-sig', newline=''
        ) as f:
            previous_rows = list(csv.DictReader(f))

        for old_row in previous_rows:
            old_hash = old_row.get('sha256', '').strip().lower()
            old_title = old_row.get('file_title', '').strip()

            if old_hash:
                hashes.add(old_hash)

            if old_title:
                seen_titles.add(old_title)

    imported_urls = {
        r.get('source_page_url', '').strip()
        for r in existing
        if r.get('source_page_url', '').strip()
    }

    save_report(report, records)
    quotas = {
        'bollard': 2,
        'traffic_cone': 2,
        'bicycle': 1
    }

    try:
        for subtype, terms in SEARCHES.items():
            count = sum(r['subtype'] == subtype for r in records)
            for term in terms:
                if count >= quotas[subtype]: break
                try:
                    result = request(API, ua, args.delay, {'action':'query','generator':'search',
                        'gsrsearch':f'filetype:bitmap {term}', 'gsrnamespace':6, 'gsrlimit':20,
                        'prop':'imageinfo','iiprop':'url|size|extmetadata','iiurlwidth':1280,'format':'json'})
                except RateLimited as exc:
                    print(f'RATE LIMIT: {exc}. Stopping immediately; wait before retrying.'); return
                except (HTTPError, URLError, ValueError, json.JSONDecodeError) as exc:
                    print(f'Search error ({term}): {exc}'); continue
                for page in result.get('query',{}).get('pages',{}).values():
                    if count >= quotas[subtype]: break
                    title = page.get('title','')
                    if title in seen_titles: continue

                    page_infos = page.get('imageinfo') or []
                    page_source = (
                        page_infos[0].get('descriptionurl', '')
                        if page_infos else ''
                    )

                    if page_source in imported_urls:
                        continue
                    infos = page.get('imageinfo') or []
                    if not infos: continue
                    info = infos[0]
                    w, h = int(info.get('width',0)), int(info.get('height',0))
                    if min(w,h) < 450: continue
                    lic = extmeta(info,'LicenseShortName')
                    licurl = extmeta(info,'LicenseUrl')
                    author = extmeta(info,'Artist')
                    if not all((lic,licurl,author)): continue
                    if not (lic.upper().startswith('CC BY') or lic.upper() in ('CC0','PUBLIC DOMAIN','PD')): continue
                    # Use Commons-generated thumbnail instead of full original.
                    url = info.get('thumburl') or info.get('url','')
                    if not url: continue
                    try:
                        data = request(url, ua, args.delay, binary=True)
                        if not 15_000 <= len(data) <= 8_000_000: continue
                        with Image.open(io.BytesIO(data)) as im:
                            im.verify()
                        with Image.open(io.BytesIO(data)) as im:
                            width, height = im.size
                            fmt = im.format
                        if fmt not in ('JPEG','PNG') or min(width,height) < 300: continue
                        sha = hashlib.sha256(data).hexdigest()
                        if sha in hashes: continue
                        used = {r['candidate_id'] for r in records}
                        n = 26
                        while f'{PREFIX[subtype]}{n:03d}' in used or any((out / f'{PREFIX[subtype]}{n:03d}{e}').exists() for e in ('.jpg','.png')):
                            n += 1
                        cid = f'{PREFIX[subtype]}{n:03d}'
                        suffix = '.png' if fmt == 'PNG' else '.jpg'
                        p = out / f'{cid}{suffix}'
                        p.write_bytes(data)
                        records.append({'candidate_id':cid,'subtype':subtype,
                            'source_page_url':info.get('descriptionurl',''),'file_title':title,
                            'photographer':author,'license':lic,'license_url':licurl,
                            'width':width,'height':height,'sha256':sha,
                            'status':'pending_visual_license_and_annotation_review',
                            'notes':f'Local file: {p.name}; downloaded Commons thumbnail; license not independently verified'})
                        save_report(report, records)
                        seen_titles.add(title); hashes.add(sha); count += 1
                        print(f'Staged {cid}: {subtype}, {width}x{height}, {lic}', flush=True)
                    except RateLimited as exc:
                        print(f'RATE LIMIT: {exc}. Stopping immediately; wait before retrying.'); return
                    except (HTTPError, URLError, ValueError, OSError) as exc:
                        print(f'Skip {title}: {str(exc)[:120]}')
            print(f'{subtype}: {count}/{quotas[subtype]} staged', flush=True)
    except KeyboardInterrupt:
        print('\nInterrupted; saved report retained.')
    finally:
        save_report(report, records)
        print(f'\nStaged {len(records)} total; manifest unchanged ({len(existing)} entries).')
        print(f'Report: {report}')

if __name__ == '__main__': main()
