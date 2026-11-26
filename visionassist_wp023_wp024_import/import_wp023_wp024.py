from pathlib import Path
from datetime import datetime
import argparse, csv, hashlib, json, shutil, sys
from PIL import Image

ROOT = Path('datasets/v1355_hazard_collection')
MANIFEST = ROOT / 'image_manifest.csv'
BATCH = ROOT / 'staging/downloads/water_or_puddle/batch_wp023_wp032'
BOXES = ROOT / 'staging/annotations_pending_review/water_or_puddle/wp023_wp024_boxes.csv'
REPORT = BATCH / 'candidate_report.csv'
DEST = ROOT / 'images/ground_hazard/water_or_puddle'
ANN = ROOT / 'annotations/water_or_puddle'
BACKUPS = ROOT / 'staging/metadata/backups'
FIELDS = ['image_id','category','subtype','filename','source_page_url','photographer','license','license_url','scene_group','sha256','x1','y1','x2','y2','status','review_notes']
EXPECTED = {
 'WP023': {'hash':'e4317822df26c055972286f13fa18f8ff72ce55ce705cedebb24ec2681c7b1de','size':(1280,877),'box':(522,687,917,867),'url':'https://commons.wikimedia.org/wiki/File:Alaska_Fairbanks_dollar_day_rental_1972_01.jpg','photographer':'Piergiuliano Chesi','license':'CC BY 3.0','license_url':'https://creativecommons.org/licenses/by/3.0'},
 'WP024': {'hash':'6102b6d2476814c33dad408f42c6ebc7d53f42395715b274fed1b454b8d55be4','size':(1280,853),'box':(82,29,1240,304),'url':'https://commons.wikimedia.org/wiki/File:Rainy_steeplechase.jpg','photographer':'Marrik','license':'CC BY-SA 4.0','license_url':'https://creativecommons.org/licenses/by-sa/4.0'},
}

def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def read_csv(path):
 if not path.is_file(): raise RuntimeError(f'Missing: {path}')
 with path.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f)
  return reader.fieldnames, list(reader)

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--commit',action='store_true',help='Write images, annotations and manifest after all checks')
 args=parser.parse_args()
 fields, rows=read_csv(MANIFEST)
 if fields != FIELDS: raise RuntimeError(f'Unexpected manifest columns: {fields}')
 if len(rows)!=36: raise RuntimeError(f'Expected 36 manifest rows before import, got {len(rows)}')
 if len({r['image_id'] for r in rows})!=len(rows): raise RuntimeError('Existing duplicate IDs')
 if len({r['sha256'].strip().lower() for r in rows})!=len(rows): raise RuntimeError('Existing duplicate hashes')
 _, report=read_csv(REPORT)
 _, boxes=read_csv(BOXES)
 if len(boxes)!=2 or {r['image_id'] for r in boxes}!=set(EXPECTED): raise RuntimeError('Annotation CSV must have exactly WP023 and WP024')
 if len({r['candidate_id'] for r in report})!=len(report): raise RuntimeError('Duplicate IDs in candidate report')
 boxmap={r['image_id']:r for r in boxes}
 reportmap={r['candidate_id']:r for r in report}
 existing_ids={r['image_id'].strip() for r in rows}
 existing_hashes={r['sha256'].strip().lower() for r in rows}
 newrows=[]; operations=[]
 for image_id, spec in EXPECTED.items():
  src=BATCH/f'{image_id}.jpg'; dst=DEST/f'{image_id}.jpg'; ann=ANN/f'{image_id}.json'
  if not src.is_file(): raise RuntimeError(f'Missing staged image: {src}')
  if dst.exists() or ann.exists(): raise RuntimeError(f'Destination exists; refusing overwrite: {dst} / {ann}')
  if image_id in existing_ids or spec['hash'] in existing_hashes: raise RuntimeError(f'Duplicate ID/hash: {image_id}')
  if sha256(src)!=spec['hash']: raise RuntimeError(f'Hash mismatch for {image_id}')
  with Image.open(src) as im: im.verify()
  with Image.open(src) as im: size=im.size
  if size!=spec['size']: raise RuntimeError(f'Unexpected size for {image_id}: {size}')
  b=tuple(int(boxmap[image_id][k]) for k in ('x1','y1','x2','y2'))
  if b!=spec['box']: raise RuntimeError(f'Annotation differs from reviewed box for {image_id}: {b}')
  x1,y1,x2,y2=b; w,h=size
  if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise RuntimeError(f'Invalid box: {image_id}')
  source=reportmap.get(image_id)
  if source is None: raise RuntimeError(f'No source record: {image_id}')
  for field,expected in [('source_page_url',spec['url']),('photographer',spec['photographer']),('license',spec['license']),('license_url',spec['license_url']),('sha256',spec['hash'])]:
   if source.get(field,'').strip().rstrip('/')!=expected.rstrip('/'): raise RuntimeError(f'{image_id} source report mismatch: {field}')
  if source.get('status','').strip()=='': raise RuntimeError(f'Missing acquisition status: {image_id}')
  newrows.append(dict(image_id=image_id,category='ground_hazard',subtype='water_or_puddle',filename=dst.as_posix(),source_page_url=spec['url'],photographer=spec['photographer'],license=spec['license'],license_url=spec['license_url']+'/',scene_group=f'wp_{image_id.lower()}_source',sha256=spec['hash'],x1=x1,y1=y1,x2=x2,y2=y2,status='reviewed',review_notes='Visually reviewed rectangular water hazard; Commons attribution from candidate report, source license not independently reverified'))
  operations.append((src,dst,ann,dict(image_id=image_id,category='ground_hazard',subtype='water_or_puddle',image_width=w,image_height=h,bbox_xyxy=list(b),bbox_format='xyxy_pixels',review_status='reviewed_approximate')))
 print(f'PRECHECK PASS: {len(rows)} existing entries, 2 candidate images, IDs/hashes unique')
 for r in newrows: print(f"  {r['image_id']}: {r['filename']} box=({r['x1']},{r['y1']},{r['x2']},{r['y2']}) license={r['license']}")
 if not args.commit:
  print('DRY RUN ONLY. To import: python .\\visionassist_wp023_wp024_import\\import_wp023_wp024.py --commit')
  return
 BACKUPS.mkdir(parents=True,exist_ok=True)
 backup=BACKUPS/f'image_manifest_pre_wp023_wp024_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.csv'
 shutil.copy2(MANIFEST,backup)
 created=[]; temp=MANIFEST.with_name('image_manifest.wp023_wp024.tmp')
 try:
  DEST.mkdir(parents=True,exist_ok=True); ANN.mkdir(parents=True,exist_ok=True)
  for src,dst,ann,payload in operations:
   with dst.open('xb') as f,src.open('rb') as s: shutil.copyfileobj(s,f)
   created.append(dst)
   if sha256(dst)!=sha256(src): raise RuntimeError(f'Copied image hash mismatch: {dst}')
   with ann.open('x',encoding='utf-8') as f: json.dump(payload,f,indent=2); f.write('\n')
   created.append(ann)
  with temp.open('x',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n'); writer.writeheader(); writer.writerows(rows+newrows)
  _,checked=read_csv(temp)
  if len(checked)!=len(rows)+2: raise RuntimeError('Postwrite row count mismatch')
  if sha256(MANIFEST)!=sha256(backup): raise RuntimeError('Manifest changed during import; aborting')
  temp.replace(MANIFEST)
 except Exception:
  if temp.exists(): temp.unlink()
  for p in reversed(created):
   if p.exists(): p.unlink()
  raise
 print(f'IMPORT PASS: {len(rows)} -> {len(rows)+2} manifest entries')
 print(f'Manifest backup: {backup}')
 print('Next: rerun your V16.28 technical integrity audit. License authenticity still requires separate source-page verification.')

if __name__=='__main__':
 try: main()
 except Exception as exc:
  print(f'IMPORT STOPPED: {exc}',file=sys.stderr)
  sys.exit(1)
