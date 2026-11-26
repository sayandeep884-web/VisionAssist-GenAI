from pathlib import Path
from datetime import datetime
import csv, hashlib, json, shutil, sys

ROOT = Path('datasets/v1355_hazard_collection')
MANIFEST = ROOT / 'image_manifest.csv'
SOURCE = ROOT / 'staging/downloads/water_or_puddle'
BOXES = ROOT / 'staging/annotations_pending_review/water_or_puddle/proposed_boxes.csv'
DEST = ROOT / 'images/ground_hazard/water_or_puddle'
ANN = ROOT / 'annotations/water_or_puddle'
BACKUPS = ROOT / 'staging/metadata/backups'
EXPECTED = {
 'WP021': {'sha256':'d791ec3a129c32d65545acefa606592ee71f3895d97ed9a1aadb07b5e889115e', 'box':(282,1195,710,1600), 'source_page_url':'https://commons.wikimedia.org/wiki/File:Pedestrian_crossing_puddle%2C_London_2026-05-19.jpg', 'photographer':'Miles Metcalfe'},
 'WP022': {'sha256':'59269c2d206af2dc63b59d01b2f857cb97eca35ecd5ac151b5d8e4eeb4a22a15', 'box':(45,300,1270,1140), 'source_page_url':'https://commons.wikimedia.org/wiki/File:Water_puddle_on_the_road.jpg', 'photographer':'Akum20'},
}
FIELDS = ['image_id','category','subtype','filename','source_page_url','photographer','license','license_url','scene_group','sha256','x1','y1','x2','y2','status','review_notes']

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def main():
 commit='--commit' in sys.argv
 from PIL import Image
 if not MANIFEST.is_file() or not BOXES.is_file(): raise RuntimeError('Manifest or proposed_boxes.csv missing')
 with MANIFEST.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f); cols=reader.fieldnames; rows=list(reader)
 if cols!=FIELDS: raise RuntimeError(f'Manifest schema/order unexpected: {cols}')
 with BOXES.open(encoding='utf-8-sig',newline='') as f:
  b=list(csv.DictReader(f))
 if len(b)!=2 or set(x['image_id'] for x in b)!=set(EXPECTED): raise RuntimeError('Annotation CSV must contain exactly WP021 and WP022')
 by_id={x['image_id']:x for x in b}
 ids={r['image_id'].strip() for r in rows}; hashes={r['sha256'].strip().lower() for r in rows}
 newrows=[]; operations=[]
 for image_id, spec in EXPECTED.items():
  src=SOURCE/f'{image_id}.jpg'; dst=DEST/f'{image_id}.jpg'; ann=ANN/f'{image_id}.json'
  if not src.is_file():raise RuntimeError(f'Missing source image: {src}')
  if image_id in ids or spec['sha256'] in hashes:raise RuntimeError(f'Duplicate ID/hash: {image_id}')
  if dst.exists() or ann.exists():raise RuntimeError(f'Destination exists (will not overwrite): {dst} or {ann}')
  if digest(src)!=spec['sha256']:raise RuntimeError(f'SHA256 mismatch: {src}')
  with Image.open(src) as im:
   im.verify()
  with Image.open(src) as im:
   w,h=im.size
  if (w,h)!=(1280,1707):raise RuntimeError(f'Unexpected dimensions: {image_id} {w}x{h}')
  rowbox=tuple(int(by_id[image_id][k]) for k in ('x1','y1','x2','y2'))
  if rowbox!=spec['box']:raise RuntimeError(f'Annotation differs from approved coordinates: {image_id}')
  x1,y1,x2,y2=rowbox
  if not (0<=x1<x2<=w and 0<=y1<y2<=h):raise RuntimeError('Out of bounds box')
  # filename paths are project-root-relative, matching the earlier dataset convention
  record=dict(image_id=image_id,category='ground_hazard',subtype='water_or_puddle',filename=dst.as_posix(),source_page_url=spec['source_page_url'],photographer=spec['photographer'],license='CC BY-SA 4.0',license_url='https://creativecommons.org/licenses/by-sa/4.0/',scene_group=f'wp_{image_id.lower()}_source',sha256=spec['sha256'],x1=x1,y1=y1,x2=x2,y2=y2,status='reviewed',review_notes='Visual candidate accepted; approximate rectangular water boundary reviewed; original source metadata requires periodic verification')
  newrows.append(record)
  operations.append((src,dst,ann,{'image_id':image_id,'category':'ground_hazard','subtype':'water_or_puddle','image_width':w,'image_height':h,'bbox_xyxy':[x1,y1,x2,y2],'bbox_format':'xyxy_pixels','review_status':'reviewed_approximate'}))
 print(f'PRECHECK PASS: {len(rows)} existing rows, 2 new images, no duplicate IDs or hashes')
 for r in newrows:print(f"  {r['image_id']}: {r['filename']} box=({r['x1']},{r['y1']},{r['x2']},{r['y2']})")
 if not commit:
  print('DRY RUN ONLY. To import, run: python visionassist_wp_import\\import_wp.py --commit')
  return
 BACKUPS.mkdir(parents=True,exist_ok=True)
 backup=BACKUPS/f'image_manifest_pre_wp_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.csv'
 shutil.copy2(MANIFEST,backup)
 created=[]; temp=MANIFEST.with_name('image_manifest.wp_import.tmp')
 try:
  DEST.mkdir(parents=True,exist_ok=True);ANN.mkdir(parents=True,exist_ok=True)
  for src,dst,ann,payload in operations:
   shutil.copy2(src,dst);created.append(dst)
   if digest(dst)!=digest(src):raise RuntimeError(f'Copy hash mismatch: {dst}')
   ann.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8');created.append(ann)
  with temp.open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n');writer.writeheader();writer.writerows(rows+newrows)
  with temp.open(encoding='utf-8',newline='') as f:check=list(csv.DictReader(f))
  if len(check)!=len(rows)+2:raise RuntimeError('Manifest row count verification failed')
  temp.replace(MANIFEST)
 except Exception:
  if temp.exists():temp.unlink()
  for p in reversed(created):
   if p.exists():p.unlink()
  # Original manifest remains unchanged until final atomic replacement
  raise
 print(f'IMPORT PASS: {len(rows)} -> {len(rows)+2} manifest entries')
 print(f'Manifest backup: {backup}')
 print('Run your existing V16.14 full integrity audit next. No claims of full audit pass yet.')

if __name__=='__main__':
 try:main()
 except Exception as exc:
  print(f'IMPORT STOPPED: {exc}',file=sys.stderr)
  sys.exit(1)
