"""Stage Wikimedia Commons puddle candidates. Does NOT alter main dataset."""
import argparse, csv, hashlib, io, json, re, time, urllib.parse, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path('datasets/v1355_hazard_collection')
STAGE = ROOT/'staging'/'downloads'/'water_or_puddle'/'batch_wp023_wp032'
API = 'https://commons.wikimedia.org/w/api.php'
HEADERS = {'User-Agent': 'VisionAssistAcademicDataset/1.0 (research prototype; Wikimedia Commons API)', 'Accept': 'application/json'}
QUERIES = ['puddle sidewalk', 'puddle pedestrian crossing', 'puddle pavement', 'waterlogged walkway', 'muddy puddle road', 'rain puddle footpath']
FIELDS = ['candidate_id','source_page_url','file_title','photographer','license','license_url','width','height','sha256','status','notes']

def request(url, timeout=30):
    req=urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()

def api(params):
    return json.loads(request(API+'?'+urllib.parse.urlencode(params)).decode('utf-8'))

def clean(v):
    return re.sub(r'<[^>]+>', '', str(v or '')).strip()

def load_manifest():
    p=ROOT/'image_manifest.csv'
    if not p.exists():
        raise SystemExit(f'Manifest not found: {p}. Run from VisionAssist project root.')
    with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    return rows

def search_titles():
    titles=[]; seen=set()
    for query in QUERIES:
        try:
            data=api({'action':'query','generator':'search','gsrsearch':f'filetype:bitmap {query}','gsrnamespace':6,'gsrlimit':30,'prop':'imageinfo','iiprop':'url|size|extmetadata','iiurlwidth':1280,'format':'json','formatversion':2})
            for page in data.get('query',{}).get('pages',[]):
                title=page.get('title','')
                if title not in seen and page.get('imageinfo'):
                    titles.append((title,page['imageinfo'][0])); seen.add(title)
        except Exception as exc:
            print(f'Search failed for {query!r}: {exc}')
        time.sleep(1.5)
    return titles

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=10)
    args=parser.parse_args()
    if not 1<=args.limit<=10: parser.error('--limit must be between 1 and 10')
    rows=load_manifest()
    existing_ids={r.get('image_id','') for r in rows}
    existing_hashes={r.get('sha256','').lower() for r in rows}
    if any(f'WP{i:03d}' in existing_ids for i in range(23,33)):
        raise SystemExit('WP023–WP032 already includes manifest IDs; refusing to stage conflicting IDs.')
    STAGE.mkdir(parents=True,exist_ok=True)
    report=STAGE/'candidate_report.csv'
    if report.exists():
        raise SystemExit(f'{report} already exists. Review or rename previous staging folder before rerun.')
    found=[]; photos=[]; used_hashes=set(); seen_urls=set()
    for title,info in search_titles():
        if len(found)>=args.limit: break
        metadata=info.get('extmetadata') or {}
        lic=clean((metadata.get('LicenseShortName') or {}).get('value',''))
        licurl=clean((metadata.get('LicenseUrl') or {}).get('value',''))
        author=clean((metadata.get('Artist') or {}).get('value',''))
        # Restrict to commonly reusable Commons licenses; human verification still required.
        normalized=lic.lower().replace(' ','')
        if not (normalized.startswith('ccby') or normalized.startswith('cc0') or normalized in ('publicdomain','pd')): continue
        thumb=info.get('thumburl') or info.get('url')
        page='https://commons.wikimedia.org/wiki/'+urllib.parse.quote(title.replace(' ','_'),safe=':()_,')
        if not thumb or page in seen_urls: continue
        try:
            raw=request(thumb)
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                if im.width<320 or im.height<240: continue
                rgb=im.convert('RGB')
            out=io.BytesIO(); rgb.save(out,format='JPEG',quality=92)
            data=out.getvalue(); sha=hashlib.sha256(data).hexdigest()
            if sha in existing_hashes or sha in used_hashes: continue
            image_id=f'WP{23+len(found):03d}'
            filename=STAGE/f'{image_id}.jpg'
            filename.write_bytes(data)
            found.append(dict(candidate_id=image_id,source_page_url=page,file_title=title,photographer=author,license=lic,license_url=licurl,width=rgb.width,height=rgb.height,sha256=sha,status='pending_visual_license_and_annotation_review',notes='Search result; verify hazard relevance, attribution, license and bounding box before import'))
            photos.append((image_id,rgb.copy())); used_hashes.add(sha); seen_urls.add(page)
            print(f'{image_id}: staged {title} ({rgb.width}x{rgb.height})')
        except Exception as exc:
            print(f'Skipped {title}: {exc}')
        time.sleep(1.5)
    with report.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader();writer.writerows(found)
    if photos:
        cell_w,cell_h=360,320; cols=2; rows_n=(len(photos)+1)//2
        sheet=Image.new('RGB',(cols*cell_w,rows_n*cell_h),'white'); draw=ImageDraw.Draw(sheet)
        for i,(image_id,im) in enumerate(photos):
            thumb=ImageOps.contain(im,(cell_w-20,cell_h-45)); x=(i%2)*cell_w+(cell_w-thumb.width)//2;y=(i//2)*cell_h+10
            sheet.paste(thumb,(x,y));draw.text(((i%2)*cell_w+12,(i//2)*cell_h+cell_h-27),image_id,fill='black')
        sheet.save(STAGE/'contact_sheet.jpg',quality=88)
    print(f'Finished: {len(found)}/{args.limit} candidates staged')
    print('Report:',report)
    print('Contact sheet:',STAGE/'contact_sheet.jpg' if photos else 'none')
    print('Main dataset modified: NO')
    if not found: print('No candidates downloaded. Check network/API restrictions; do not repeatedly retry on HTTP 429.')

if __name__=='__main__':main()
