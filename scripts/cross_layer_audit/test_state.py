import tempfile,unittest
from pathlib import Path
from .state import Ledger
class Tests(unittest.TestCase):
 def test_commit_resume_and_tamper(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'identity',['a','b'],2) as s:
    s.begin('a');(p/'a.pending').write_bytes(b'example');s.commit('a',p/'a.pending')
   with Ledger(p,'identity',['a','b'],2,resume=True) as s:self.assertEqual(s.data['rows'][0]['status'],'COMMITTED')
   (p/'a.npz').write_bytes(b'bad')
   with self.assertRaises(ValueError):Ledger(p,'identity',['a','b'],2,resume=True)
 def test_crash_and_orphan_stop_without_retry(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'identity',['a'],1) as s:s.begin('a')
   with self.assertRaises(RuntimeError):Ledger(p,'identity',['a'],1,resume=True)
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'identity',['a'],1): (p/'orphan.npz').write_bytes(b'x')
   with self.assertRaises(RuntimeError):Ledger(p,'identity',['a'],1,resume=True)
 def test_identity_duplicate_cap_and_lock(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'one',['a','b'],1) as s:
    with self.assertRaises(RuntimeError):Ledger(p,'one',['a','b'],1,resume=True)
    s.begin('a');(p/'a.pending').write_bytes(b'x');s.commit('a',p/'a.pending')
    with self.assertRaises(RuntimeError):s.begin('b')
   with self.assertRaises(ValueError):Ledger(p,'other',['a','b'],1,resume=True)
 def test_tamper_after_incremental_check_fails_final(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'identity',['a','b'],2) as s:
    s.begin('a');(p/'a.pending').write_bytes(b'good');s.commit('a',p/'a.pending');(p/'a.npz').write_bytes(b'bad')
    s.begin('b');(p/'b.pending').write_bytes(b'good');s.commit('b',p/'b.pending')
    with self.assertRaises(ValueError):s.verify()
 def test_budget_callback_stops_revalidation(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'identity',['a'],1) as s:
    s.begin('a');(p/'a.pending').write_bytes(b'x');s.commit('a',p/'a.pending')
    def stop():raise RuntimeError('budget')
    with self.assertRaisesRegex(RuntimeError,'budget'):s.verify(check=stop)
 def test_pending_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'run'
   with Ledger(p,'one',['a'],1): (p/'a.pending').write_bytes(b'partial')
   # Caller must treat pending files as orphan evidence, not resume.
   with self.assertRaises(RuntimeError):Ledger(p,'one',['a'],1,resume=True)
if __name__=='__main__':unittest.main()
