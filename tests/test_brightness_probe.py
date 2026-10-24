"""Synthetic invariants for grouped normal-only nuisance validation."""
import contextlib,gzip,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.brightness_probe import analyze
from scripts.ea_calibration.common import sha

class BrightnessProbeTest(unittest.TestCase):
    def run_case(self,nonlinear=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);b=root/'research/outputs/course_p3_brightness_probe_v1';cm=root/'cm';scores=root/'scores';out=root/'analysis'
            b.mkdir(parents=True);(cm/'scores').mkdir(parents=True);scores.mkdir()
            ids={c:[f'{c}/{i}' for i in range(50)] for c in ('a','b','c','d','e','f')}
            (b/'plan.json').write_text(json.dumps({'normal_ids':ids}))
            old=[];rows=[]
            for cls,images in ids.items():
                for seed in (17,29,43):
                    for image in images:
                        old.append({'configuration':f'ad_common448_k4_s{seed}','image':image,'scores':{'E_mean':1.}})
                        for cond,x in [('dim_070',-.15),('bright_130',.15)]:
                            rows.append(dict(class_name=cls,seed=seed,image=image,condition=cond,clean_luminance=.5,changed_luminance=.5+x,scores={'E_mean':1.+(2*abs(x) if nonlinear else 2*x)}))
            with gzip.open(cm/'scores/primary.json.gz','wt') as f:json.dump(old,f)
            (scores/'scores.json').write_text(json.dumps(rows))
            (scores/'receipt.json').write_text(json.dumps(dict(status='NORMAL_PROBE_SEALED',plan_sha256=sha(b/'plan.json'),artifacts={'scores.json':sha(scores/'scores.json')})))
            with patch.object(analyze,'ROOT',root),patch.object(analyze,'CM',cm),contextlib.redirect_stdout(io.StringIO()):analyze.main(scores,out)
            return json.loads((out/'receipt.json').read_text())
    def test_known_linear_response_passes_heldout(self):self.assertTrue(self.run_case()['all_classes_pass'])
    def test_symmetric_nonlinearity_is_not_promoted(self):self.assertFalse(self.run_case(True)['all_classes_pass'])
if __name__=='__main__':unittest.main()
