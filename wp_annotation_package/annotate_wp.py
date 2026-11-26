from pathlib import Path
from PIL import Image, ImageDraw
import csv

root = Path('datasets/v1355_hazard_collection')
source = root / 'staging/downloads/water_or_puddle'
out = root / 'staging/annotations_pending_review/water_or_puddle'
out.mkdir(parents=True, exist_ok=True)
# Approximate bounding boxes inferred from a contact sheet, not pixel-level verified.
boxes = {'WP021': (0.22, 0.70, 0.55, 0.81), 'WP022': (0.18, 0.16, 0.99, 0.67)}
rows=[]
for image_id, norm in boxes.items():
    path = source / f'{image_id}.jpg'
    if not path.is_file():
        print('MISSING:', path)
        continue
    with Image.open(path) as im:
        rgb=im.convert('RGB')
    w,h=rgb.size
    x1,y1,x2,y2=(round(norm[0]*w),round(norm[1]*h),round(norm[2]*w),round(norm[3]*h))
    assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
    draw=ImageDraw.Draw(rgb)
    draw.rectangle((x1,y1,x2,y2),outline='red',width=max(3,w//200))
    draw.text((x1+5,max(0,y1-20)),f'{image_id}: water_or_puddle',fill='red',stroke_width=2,stroke_fill='white')
    preview=out/f'{image_id}_preview.jpg'
    rgb.save(preview,quality=92)
    rows.append({'image_id':image_id,'filename':path.name,'width':w,'height':h,'x1':x1,'y1':y1,'x2':x2,'y2':y2,'status':'pending_visual_box_review','preview':str(preview)})
    print(f'{image_id}: {w}x{h} box=({x1},{y1},{x2},{y2}) preview={preview}')
with (out/'proposed_boxes.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=['image_id','filename','width','height','x1','y1','x2','y2','status','preview'])
    writer.writeheader();writer.writerows(rows)
print('Main dataset modified: NO')
