"""Download the complete author share with retained anonymous cookies; never decode masks."""
import argparse, concurrent.futures, hashlib, json, threading, time
from pathlib import Path
from mpdd_source import connect, list_items, open_file, ROOT

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4,choices=range(1,13));args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    inv=out/'inventory.json';session=connect()
    if inv.exists():items=json.loads(inv.read_text())
    else:
        queue=[ROOT];items=[]
        while queue:
            folder=queue.pop(0)
            for attempt in range(4):
                try:listing=list_items(session,folder);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt);session=connect()
            queue.extend(x['ServerRelativeUrl'] for x in listing['Folders'])
            for x in listing['Files']:
                rel=x['ServerRelativeUrl'][len(ROOT)+1:]
                if not rel or '..' in Path(rel).parts:raise ValueError(rel)
                items.append(dict(path=rel,size=int(x['Length'])))
            print(json.dumps(dict(stage='inventory',folder=folder,files=len(items))),flush=True)
        items.sort(key=lambda x:x['path']);inv.write_text(json.dumps(items,indent=2)+'\n')
    print(json.dumps(dict(stage='download_start',files=len(items),bytes=sum(x['size'] for x in items))),flush=True)
    local=threading.local()
    def fetch(item):
        p=out/'raw'/item['path'];p.parent.mkdir(parents=True,exist_ok=True)
        receipt=p.with_name(p.name+'.sha256')
        if p.exists() and receipt.exists() and p.stat().st_size==item['size'] and digest(p)==receipt.read_text().strip():
            return dict(item,sha256=receipt.read_text().strip())
        for attempt in range(4):
            try:
                if not hasattr(local,'session'):local.session=connect()
                temp=p.with_name(p.name+'.part');h=hashlib.sha256();n=0
                with open_file(local.session,ROOT+'/'+item['path']) as response,temp.open('wb') as f:
                    while True:
                        b=response.read(1024*1024)
                        if not b:break
                        f.write(b);h.update(b);n+=len(b)
                if n!=item['size']:raise ValueError('Size mismatch: '+item['path'])
                temp.replace(p);receipt.write_text(h.hexdigest()+'\n')
                return dict(item,sha256=h.hexdigest())
            except Exception:
                if attempt==3:raise
                if hasattr(local,'session'):del local.session
                time.sleep(2**attempt)
    records=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(fetch,items):
            records.append(record)
            if len(records)%25==0:print(json.dumps(dict(stage='download',complete=len(records),total=len(items))),flush=True)
    (out/'download_manifest.json').write_text(json.dumps(dict(source=ROOT,files=records,test_masks_decoded=False),indent=2)+'\n')
    print(json.dumps(dict(stage='COMPLETE',files=len(records))),flush=True)
if __name__=='__main__':main()
