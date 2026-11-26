#!/usr/bin/env python3
"""Read-only Commons license metadata verification for VisionAssist staged candidates."""
import argparse, csv, html, json, re, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

IDS = ('BL021','BL022','BL024','BL025','TC024','TC025','BC022','BC023','BC024','BC025')
API = 'https://commons.wikimedia.org/w/api.php'

def clean(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', html.unescape(str(s or '')))).strip()

def norm(s):
    return re.sub(r'[^a-z0-9]+', '', clean(s).casefold())

def canonical_license(s):
    v = clean(s).lower().replace('_', '-').replace(' ', '-')
    if v in ('cc0', 'cc-zero', 'public-domain-cc0') or 'publicdomain/zero' in v:
        return 'cc0'
    m = re.search(r'by(-sa)?[-/](\d(?:\.\d)?)', v)
    if m:
        return 'cc-by-sa-' + m.group(2) if m.group(1) else 'cc-by-' + m.group(2)
    return v

def fetch(title, contact, delay):
    params = {'action':'query','format':'json','formatversion':2,'titles':title,
              'prop':'imageinfo','iiprop':'extmetadata|url'}
    url = API + '?' + urlencode(params)
    req = Request(url, headers={'User-Agent': f'VisionAssistAcademicLicenseVerifier/1.0 ({contact})',
                                'Accept':'application/json'})
    time.sleep(delay)
    try:
        with urlopen(req, timeout=35) as response:
            return json.load(response), None
    except HTTPError as exc:
        return None, f'HTTP {exc.code}'
    except (URLError, TimeoutError, ValueError, OSError) as exc:
        return None, f'{type(exc).__name__}: {str(exc)[:100]}'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--contact', required=True, help='Real email or Commons user page for compliant User-Agent')
    ap.add_argument('--root', default='datasets/v1355_hazard_collection')
    ap.add_argument('--delay', type=float, default=8)
    args=ap.parse_args()
    if 'example.com' in args.contact.lower() or 'your_email' in args.contact.lower() or len(args.contact.strip()) < 6:
        ap.error('Use a real contact email or Wikimedia Commons user-page URL, not a placeholder')
    root=Path(args.root)
    folder=root/'staging/downloads/raised_object/batch_v1640'
    report=folder/'candidate_report.csv'
    with report.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    by_id={r['candidate_id']:r for r in rows}
    missing=set(IDS)-set(by_id)
    if missing:
        raise SystemExit(f'Missing candidates in report: {sorted(missing)}')
    out=[]
    for cid in IDS:
        r=by_id[cid]
        data,error=fetch(r['file_title'],args.contact,max(args.delay,5))
        item={'candidate_id':cid,'status':'UNAVAILABLE','recorded_license':r['license'],
              'commons_license':'','recorded_photographer':clean(r['photographer']),
              'commons_artist':'','recorded_source_url':r['source_page_url'],
              'commons_source_url':'','notes':''}
        if error:
            item['notes']=error
        else:
            pages=data.get('query',{}).get('pages',[])
            page=pages[0] if pages else {}
            info=(page.get('imageinfo') or [{}])[0]
            meta=info.get('extmetadata',{})
            license=clean(meta.get('LicenseShortName',{}).get('value',''))
            artist=clean(meta.get('Artist',{}).get('value',''))
            source=info.get('descriptionurl','')
            item.update(commons_license=license,commons_artist=artist,commons_source_url=source)
            if not info or not license or not artist or not source:
                item['notes']='Missing Commons page or required live metadata'
            else:
                license_ok=canonical_license(license)==canonical_license(r['license'])
                # Commons Artist may include markup, links, aliases; strict match is conservative.
                author_ok=norm(r['photographer']) in norm(artist) if norm(r['photographer']) else False
                source_ok=source.split('#')[0].rstrip('/') == r['source_page_url'].split('#')[0].rstrip('/')
                # URI encoding can differ; compare titles as a fallback.
                title_ok=norm(page.get('title',''))==norm(r['file_title'])
                item['status']='VERIFIED' if (license_ok and author_ok and (source_ok or title_ok)) else 'MISMATCH'
                item['notes']=f'license_match={license_ok}; artist_match={author_ok}; page_match={source_ok or title_ok}'
        out.append(item)
        print(f'{cid}: {item["status"]} | {item["notes"]}',flush=True)
        if item['notes'].startswith('HTTP 429') or item['notes'].startswith('HTTP 503'):
            print('Rate limit/server unavailable; stopping requests.',flush=True)
            break
    output=folder/'v1652_license_verification.csv'
    with output.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(f'Checked: {len(out)}/{len(IDS)}; results: {output}')
    print('No main dataset or annotation files modified.')
    print('VERIFIED means live metadata matched recorded fields, not legal clearance or proof of ownership.')

if __name__=='__main__':main()
