"""Cookie-preserving read-only access to the author's public MPDD share.

python3 scripts/research/mpdd_source.py [--probe-normal]
No credentials, model calls, test-mask decoding, or dataset writes. Reuse
connect(), list_items(), and open_file() for the frozen data qualification.
"""
import argparse,http.cookiejar,json,urllib.parse,urllib.request
SHARE='https://vutbr-my.sharepoint.com/:f:/g/personal/xjezek16_vutbr_cz/EhHS_ufVigxDo3MC6Lweau0BVMuoCmhMZj6ddamiQ7-FnA?e=oHKCxI'
HOST='https://vutbr-my.sharepoint.com'
ROOT='/personal/xjezek16_vutbr_cz/Documents/MPDD'
WEB='/personal/xjezek16_vutbr_cz/_api/web/'
def connect():
    session=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    with session.open(SHARE,timeout=30) as response:
        if urllib.parse.urlsplit(response.url).hostname!='vutbr-my.sharepoint.com':
            raise RuntimeError('Share redirected outside SharePoint; anonymous access not established')
        response.read()
    return session

def checked(path):
    if not (path==ROOT or path.startswith(ROOT+'/')) or '..' in path.split('/'):
        raise ValueError('Only paths inside the public MPDD shared folder are permitted')
    return path.replace("'","''")

def url(path):
    return HOST+urllib.parse.quote(path,safe="/()',$=?&")

def list_items(session,folder=ROOT):
    folder=checked(folder);result={}
    for kind in ['Folders','Files']:
        query="GetFolderByServerRelativeUrl('"+folder+"')/"+kind+'?$select=Name,ServerRelativeUrl'+(',Length' if kind=='Files' else '')
        request=urllib.request.Request(url(WEB+query),headers={'Accept':'application/json;odata=nometadata'})
        with session.open(request,timeout=30) as response:
            payload=json.load(response)
        if 'odata.nextLink' in payload or '@odata.nextLink' in payload:
            raise RuntimeError('Pagination requires explicit handling; do not silently truncate inventory')
        result[kind]=sorted(payload['value'],key=lambda x:x['Name'])
    return result

def open_file(session,path):
    return session.open(url(WEB+"GetFileByServerRelativeUrl('"+checked(path)+"')/$value"),timeout=30)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--probe-normal',action='store_true');args=parser.parse_args()
    session=connect();items=list_items(session)
    output={'status':'ANONYMOUS_SHARE_READABLE','classes':[x['Name'] for x in items['Folders']]}
    if args.probe_normal:
        items=list_items(session,ROOT+'/bracket_black/train/good');first=items['Files'][0]
        with open_file(session,first['ServerRelativeUrl']) as response:
            prefix=response.read(64)
            output['normal_probe']={'name':first['Name'],'metadata_length':int(first['Length']),'status':response.status,'bytes_read':len(prefix),'png_magic':prefix.startswith(bytes.fromhex('89504e470d0a1a0a'))}
    print(json.dumps(output,indent=2))
