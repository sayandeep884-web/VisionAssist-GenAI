import csv, hashlib, io, json, shutil, sys, time
from pathlib import Path
from urllib.parse import quote
import requests
from PIL import Image, ImageDraw, ImageOps

HERE=Path(__file__).resolve().parent
ROOT=Path('datasets/v1355_hazard_collection')
OUT=ROOT/'staging/downloads/water_or_puddle'
OUT.mkdir(parents=True,exist_ok=True)
HEADERS={'User-Agent':'VisionAssist-GenAI academic prototype (manual review; limited two-image acquisition)'}
rows=list(csv.DictReader((HERE/'wp_candidates.csv').open(encoding='utf-8-sig',newline='')))
chosen=[r for r in rows if r['candidate_id'] in ('WP021','WP022')]
if len(chosen)!=2: sys.exit('Expected WP021 and WP022 in CSV')
results=[]
for r in chosen:
    ident=r['candidate_id']; page=r['source_page_url']; title='File:'+page.split('/wiki/File:',1)[1] if '/wiki/File:' in page else ''
    from urllib.parse import unquote
    title=unquote(title)
    rec={'candidate_id':ident,'source_page_url':page,'download_status':'pending','local_file':'','sha256':'','width':'','height':'','note':''}
    try:
        api=requests.get('https://commons.wikimedia.org/w/api.php',params={'action':'query','titles':title,'prop':'imageinfo','iiprop':'url|size|mime|sha1','iiurlwidth':1200,'format':'json'},headers=HEADERS,timeout=25)
        if api.status_code==429: raise RuntimeError('Wikimedia rate limit 429; use manual browser download later')
        api.raise_for_status()
        pages=api.json().get('query',{}).get('pages',{})
        infos=[v['imageinfo'][0] for v in pages.values() if v.get('imageinfo')]
        if not infos: raise RuntimeError('No imageinfo for '+title)
        info=infos[0]
        if info.get('mime')!='image/jpeg': raise RuntimeError('Source is not JPEG')
        # Prefer 1200px thumbnail; reduces load and avoids full-resolution 429 requests.
        url=info.get('thumburl') or info.get('url')
        resp=requests.get(url,headers=HEADERS,timeout=50)
        if resp.status_code==429: raise RuntimeError('Wikimedia rate limit 429; do not retry automatically')
        resp.raise_for_status()
        raw=resp.content
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            if im.format!='JPEG': raise RuntimeError('Downloaded content not JPEG')
            w,h=im.size
        if min(w,h)<240: raise RuntimeError('Image too small')
        dest=OUT/(ident+'.jpg')
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=hashlib.sha256(raw).hexdigest():
                raise RuntimeError('Existing file differs; will not overwrite')
        else:
            dest.write_bytes(raw)
        rec.update(download_status='downloaded',local_file=str(dest),sha256=hashlib.sha256(raw).hexdigest(),width=w,height=h,note='Thumbnail-derived file; original Commons SHA1 is not comparable; attribution and visual review pending')
    except Exception as e:
        rec.update(download_status='manual_download_required',note=str(e))
    results.append(rec)
    print(ident,rec['download_status'],rec['note'] if rec['download_status']!='downloaded' else rec['local_file'])

report=OUT/'acquisition_report.csv'
with report.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)

# Contact sheet from any available images, including browser-downloaded files.
canvas=Image.new('RGB',(1200,700),'white'); d=ImageDraw.Draw(canvas)
for i,r in enumerate(chosen):
    ident=r['candidate_id']; p=OUT/(ident+'.jpg'); x=i*600
    d.text((x+18,14),ident,fill='black')
    if p.exists():
        try:
            with Image.open(p) as im:
                img=ImageOps.contain(im.convert('RGB'),(560,625))
            canvas.paste(img,(x+(600-img.width)//2,50+(625-img.height)//2))
        except Exception as e: d.text((x+18,60),f'Invalid image: {str(e)[:60]}',fill='red')
    else: d.text((x+18,60),'Download manually from source page',fill='red')
    d.rectangle((x,0,x+599,699),outline='gray',width=2)
preview=OUT/'wp_contact_sheet.jpg';canvas.save(preview,quality=92)
print('Report:',report,'\nContact sheet:',preview,'\nMain dataset modified: NO')
