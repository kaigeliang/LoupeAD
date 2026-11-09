import hashlib,importlib.util,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('download',Path(__file__).parents[1]/'scripts/research/download_m2ad_archive.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class FakeResponse(io.BytesIO):
 status=206
 def __init__(self,payload,start,end):
  super().__init__(payload[start:end+1]);self.headers={'Content-Range':f'bytes {start}-{end}/{len(payload)}'}
class DownloadTest(unittest.TestCase):
 def fixture(self,root,bad_hash=False):
  payload=bytes(range(251))*2000
  p={'archive':'Motor.zip','archive_bytes':len(payload),'archive_sha256':'0'*64 if bad_hash else hashlib.sha256(payload).hexdigest(),'archive_url':'https://invalid.fixture/Motor.zip','revision':'fixture','range_bytes':65536,'download_workers':2};pp=root/'protocol.json';pp.write_text(json.dumps(p))
  def fetch(req,timeout):
   start,end=map(int,req.get_header('Range').removeprefix('bytes=').split('-'));return FakeResponse(payload,start,end)
  return payload,pp,fetch
 def test_pinned_sha_and_piece_cleanup(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);data,pp,fetch=self.fixture(root)
   with patch.object(m.urllib.request,'urlopen',fetch):m.download(pp,root/'data')
   self.assertEqual((root/'data/Motor.zip').read_bytes(),data);self.assertFalse((root/'data/Motor.zip.parts').exists());self.assertEqual(json.loads((root/'data/download_receipt.json').read_text())['status'],'OFFICIAL_LFS_SHA256_VERIFIED')
 def test_concurrent_writer_is_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);data,pp,fetch=self.fixture(root);out=root/'data';out.mkdir()
   with (out/'.download.lock').open('a+') as held:
    m.fcntl.flock(held,m.fcntl.LOCK_EX|m.fcntl.LOCK_NB)
    with self.assertRaises(BlockingIOError):m.download(pp,out)

 def test_bad_pinned_sha_preserves_failure_not_final_archive(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);data,pp,fetch=self.fixture(root,True)
   with patch.object(m.urllib.request,'urlopen',fetch):
    with self.assertRaises(AssertionError):m.download(pp,root/'data')
   self.assertFalse((root/'data/Motor.zip').exists());self.assertTrue((root/'data/Motor.zip.parts').exists())
if __name__=='__main__':unittest.main()
