"""Outer pre-evaluation seal check; bytes only, no GT decoding."""
import hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EXPECTED_RECEIPT='d5d968257b0961e45b241dba481cdb3b156c0513e4ac0f4fc9051401e2863887'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert json.loads((ROOT/'score_receipt.json').read_text())['status']=='SCORES_SEALED'
receipt=ROOT/'evaluation_package_receipt.json'
assert sha(receipt)==EXPECTED_RECEIPT
data=json.loads(receipt.read_text());verified={}
for name,expected in data['inventory'].items():
 path=ROOT/'evaluation'/name
 assert path.stat().st_size==expected['bytes']
 digest=sha(path);assert digest==expected['sha256'];verified['evaluation/'+name]=digest
out=ROOT/'preeval_input_verification.json'
assert not out.exists()
out.write_text(json.dumps(dict(status='PASS',time_unix=time.time(),evaluation_receipt_sha256=EXPECTED_RECEIPT,verified=verified,score_receipt_sha256=sha(ROOT/'score_receipt.json'),source_sha256=sha(__file__),GT_decode_calls=0),indent=2)+'\n')
print('Sealed GT package hashes verified before evaluation.')
