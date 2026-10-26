"""CPU-only validation and real Linux child-cleanup regressions."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest
import run_context_normal_parallel as p


class ParallelTests(unittest.TestCase):
    def fixture(self):
        ids=[f'n{i:02}' for i in range(50)];m={'classes':{'toy':{'normal_fit':ids}}};groups={i:i for i in ids}
        arms={a:dict(t_ctr=.1,t_ctx=None if a=='CenterNormal' else .2) for a in p.r.ARMS[1:]}
        rows=[dict(image_id=i,exclusion_group=i,donor_images=49,donor_groups=49,
                   arms={a:dict(**v,valid_queries=3136,invalid_queries=0) for a,v in arms.items()}) for i in ids]
        return dict(per_image=rows,arms=arms),m,groups

    def test_imported_class_recomputes_quantiles_and_membership(self):
        item,m,groups=self.fixture();p.validate_class(item,'toy',m,groups)
        for change in ('quantile','duplicate','exclusion','groups','queries'):
            broken=copy.deepcopy(item)
            if change=='quantile':broken['arms']['ContextNormal']['t_ctr']=.5
            elif change=='duplicate':broken['per_image'][0]['image_id']='n01'
            elif change=='exclusion':broken['per_image'][0]['exclusion_group']='wrong'
            elif change=='groups':broken['per_image'][0]['donor_groups']=50
            else:broken['per_image'][0]['arms']['CenterNormal']['valid_queries']=32
            with self.subTest(change=change),self.assertRaises(ValueError):
                p.validate_class(broken,'toy',m,groups)

    @unittest.skipUnless(Path('/proc/self/stat').exists(),'Linux ownership checks')
    def test_cleanup_reaps_running_and_already_exited_children(self):
        a=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        b=subprocess.Popen([sys.executable,'-c','pass'],start_new_session=True)
        children=[(x,Path(f'/proc/{x.pid}/stat').read_text().split()[21]) for x in (a,b)]
        b.wait()
        try:
            self.assertEqual(p.stop_children(children,grace=1),[])
            self.assertIsNotNone(a.poll());self.assertIsNotNone(b.poll())
        finally:
            for x in (a,b):
                if x.poll() is None:x.kill();x.wait()

    @unittest.skipUnless(Path('/proc/self/stat').exists(),'Linux ownership checks')
    def test_cleanup_escalates_only_owned_child_ignoring_term(self):
        code='import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print("ready",flush=True);time.sleep(30)'
        a=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True,start_new_session=True)
        try:
            self.assertEqual(a.stdout.readline().strip(),'ready')
            ticks=Path(f'/proc/{a.pid}/stat').read_text().split()[21]
            self.assertEqual(p.stop_children([(a,ticks)],grace=.1),[])
            self.assertEqual(a.returncode,-9)
        finally:
            if a.poll() is None:a.kill();a.wait()
            a.stdout.close()


if __name__=='__main__':unittest.main()
