#!/usr/bin/env python3
"""Independently pin M2AD source/metadata evidence; no images, masks, or models.

Usage: python audit_sources.py --out /path/to/new-receipt.json
Uses only Python standard library and anonymous official HTTPS endpoints.
"""
import argparse
import hashlib
import io
import json
import re
import time
import urllib.request
from urllib.parse import urlsplit,urlunsplit
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HF='https://huggingface.co'
DATASET='ChengYuQi99/M2AD'
CURRENT='05abc5d03167354a7ef98541236b5c0bd00abadf'
EARLIER='72d6620fedf88cf43f0c5b3443393b32b07aaa0a'
COMMIT='a606aa0e1614f23dad70da26430dd66095192141'
EXPECTED_ZIPS={EARLIER:'13bbf10e5f6d6f5debf4d048ec50ddc278e6bad2a05fdd793ce3e1d228686c67',CURRENT:'bbeaa75c231c981e443c818859a701fcc0daf1769065abd91631f7e676725980'}

def digest(data):return hashlib.sha256(data).hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    require(not args.out.exists(),'Refusing to overwrite existing receipt')
    started=time.monotonic();inputs=[]
    def fetch(url,scope,limit=8_000_000):
        req=urllib.request.Request(url,headers={'User-Agent':'M2AD-independent-metadata-audit/1.0'})
        with urllib.request.urlopen(req,timeout=45) as response:
            body=response.read(limit+1);require(len(body)<=limit,'Source exceeds bounded metadata size')
            inputs.append({'url':url,'resolved_url_no_query':urlunsplit((*urlsplit(response.geturl())[:3],'','')),'http_status':response.status,'bytes_read':len(body),'sha256':digest(body),'read_scope':scope})
            return body
    def getjson(url,scope):return json.loads(fetch(url,scope))
    hf=getjson(f'{HF}/api/datasets/{DATASET}','Current dataset revision, gated status, license declaration')
    gh=getjson('https://api.github.com/repos/hustCYQ/M2AD/commits/main','Current main commit identity only')
    card=fetch(f'{HF}/datasets/{DATASET}/raw/{CURRENT}/README.md','Pinned dataset card full text; YAML license declaration').decode()
    license_body=fetch(f'https://raw.githubusercontent.com/hustCYQ/M2AD/{COMMIT}/docs/LICENSE','Pinned license file text and header; no legal scope inference').decode()
    code=fetch(f'https://raw.githubusercontent.com/hustCYQ/M2AD/{COMMIT}/data/gen_metadata/m2ad.py','Pinned full metadata generator: path/view/illumination, logical split and shared-mask semantics').decode()
    fuse=fetch(f'https://raw.githubusercontent.com/hustCYQ/M2AD/{COMMIT}/util/m2ad_utils.py','Pinned full fusion utility: logical grouping fields').decode()
    issue=getjson('https://api.github.com/repos/hustCYQ/M2AD/issues/5','Issue title, state, update time, comment count and body; body is external reporter, not author confirmation')
    comments=getjson('https://api.github.com/repos/hustCYQ/M2AD/issues/5/comments?per_page=100','All visible issue comments, first page; current expected empty')
    require(hf['sha']==CURRENT,'Dataset main changed; review updated version before replacing pinned conclusions')
    require(gh['sha']==COMMIT,'GitHub main changed; review updated source')
    require(hf.get('gated') is False,'Dataset access no longer ungated')
    require(hf.get('cardData',{}).get('license')=='apache-2.0','Dataset license declaration changed')
    require(re.search(r'^license:\s*apache-2\.0\s*$',card,re.M) is not None,'Pinned card missing expected license')
    require('GNU GENERAL PUBLIC LICENSE' in license_body and 'Version 2, June 1991' in license_body,'Code license file unexpected')
    require(issue['number']==5 and issue['state']=='open' and issue['comments']==0 and comments==[], 'Issue state changed; independently read author response before concluding unresolved')
    checks={'view_from_filename':"'view': image_path[1:4]" in code,
            'illumination_from_filename':"'illumination': image_path[6:8]" in code,
            'normal_split_by_directory':"train_info = cls_normal_info[:int(len(cls_normal_info) * self.normal_ratio)]" in code,
            'shared_view_mask':"image_path[:-8] + '_mask.png'" in code,
            'image_anomaly_from_nonempty_mask':'if np.sum(mask) > 0:' in code,
            'fuse_logical_keys':'set(zip(obj_names, cls_names, view_list, object_anomalys))' in fuse}
    require(all(checks.values()),'Pinned source contract mismatch')
    versions=[];object_sets=[]
    for revision in (EARLIER,CURRENT):
        payload=fetch(f'{HF}/datasets/{DATASET}/resolve/{revision}/jsons.zip','Pinned JSON metadata archive only; recursively enumerate unique img_path and logical directory, never load images or masks')
        require(digest(payload)==EXPECTED_ZIPS[revision],'Pinned metadata archive byte hash mismatch')
        archive=zipfile.ZipFile(io.BytesIO(payload));paths=set();objects=set();json_members=[]
        def visit(value):
            if isinstance(value,dict):
                if 'img_path' in value:
                    path=value['img_path'];require(isinstance(path,str) and len(path.split('/'))==4,'Unexpected image metadata path')
                    paths.add(path);objects.add('/'.join(path.split('/')[:3]))
                else:
                    for child in value.values():visit(child)
            elif isinstance(value,list):
                for child in value:visit(child)
        for member in archive.infolist():
            if member.filename.endswith('.json'):
                require(member.file_size<256_000_000,'Expanded metadata member too large')
                visit(json.loads(archive.read(member)));json_members.append({'name':member.filename,'bytes':member.file_size})
        versions.append({'revision':revision,'archive_sha256':digest(payload),'archive_bytes':len(payload),'json_members':json_members,'unique_logical_directories':len(objects),'unique_image_paths':len(paths),'dice_good_033_present':'Dice/Good/033' in objects,'holder_ng_damage_1_030_present':'Holder/NG/damage_1_030' in objects,'motor_unique_images':sum(s.startswith('Motor/') for s in paths),'motor_logical_directories':sum(s.startswith('Motor/') for s in objects)})
        object_sets.append(objects)
    removed=sorted(object_sets[0]-object_sets[1]);added=sorted(object_sets[1]-object_sets[0])
    require([(v['unique_logical_directories'],v['unique_image_paths']) for v in versions]==[(999,119880),(998,119760)],'Metadata count mismatch')
    require(removed==['Holder/NG/damage_1_030'] and not added,'Metadata change set unexpected')
    receipt={'schema_version':1,'prior_attempt_note':'Initial 50MB expanded JSON-member guard rejected older combined meta.json before any receipt; raised to256MB after pinned archive hash verification. No image/mask bytes read.','status':'SOURCE_AND_METADATA_VERIFIED_PHYSICAL_IDENTITY_UNRESOLVED','checked_at_utc':datetime.now(timezone.utc).isoformat(),'checker_sha256':digest(Path(__file__).read_bytes()),'inputs':inputs,'official_versions':{'hf_main':hf['sha'],'github_main':gh['sha']},'license_observations':{'dataset_card_declaration':'apache-2.0','dataset_gated':hf.get('gated'),'github_docs_license_header':'GNU GPL Version 2, June 1991','scope_limit':'Dataset-card declaration is not a statement that all GitHub code is Apache-2.0. No redistribution/legal scope conclusion.'},'issue5':{'state':issue['state'],'comments_reported':issue['comments'],'comments_read':len(comments),'updated_at':issue['updated_at'],'url':issue['html_url'],'body_sha256':digest(issue['body'].encode()),'author_physical_identity_confirmation_found':False},'metadata_versions':versions,'version_difference':{'removed_logical_directories':removed,'added_logical_directories':added,'reason_for_removal':'UNVERIFIED_NO_AUTHOR_RESPONSE'},'code_contract_checks':checks,'read_scope':['Official pinned HF dataset card and JSON archives','Official pinned GitHub metadata/fusion source and docs/LICENSE','Live current version APIs and issue5 body/comments'],'qualification_boundary':{'can_establish_after_archive_content_checks':['File/metadata coverage, byte hashes and decode integrity','Within released logical-directory fixed-view illumination correspondence after geometry review','Shared-view mask integrity and explicit mask threshold semantics','History exposure registry'], 'not_established':['Physical specimen independence across Good/NG/directories/capture stages','Damage before-after pairing','Official directory-to-subtype mapping','Physical-object independent train/calibration/evaluation split','Reason for removal of Holder/NG/damage_1_030','Independent physical visibility labels from detectable flags']},'image_bytes_read':0,'mask_bytes_read':0,'model_forwards':0,'seconds':time.monotonic()-started,'limitations':['No full Motor.zip integrity check in this source-only audit','Metadata folder identity does not prove independent physical specimen identity','Issue reporter statements do not become author confirmations','No new image, mask pixel, encoder or causal mechanism validation']}
    with args.out.open('x') as f:json.dump(receipt,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({'status':receipt['status'],'out':str(args.out),'checker_sha256':receipt['checker_sha256'],'receipt_sha256':digest(args.out.read_bytes()),'versions':[(v['unique_logical_directories'],v['unique_image_paths']) for v in versions],'issue_comments':len(comments),'bytes_read':sum(x['bytes_read'] for x in inputs)}))
if __name__=='__main__':main()
