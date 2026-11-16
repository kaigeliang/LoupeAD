"""Memory-bounded equivalent-feature SubspaceAD launch; parity precedes new queries."""
from pathlib import Path
import json,hashlib,shutil
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'runs/subspacead_comparison_20261114'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((ROOT/'subspace_memory_plan.json').read_text())
for f,h in plan['bindings'].items():assert sha(ROOT/f)==h,f
src=OLD/'code/src/subspacead/core/extractor.py';assert sha(src)==plan['original_extractor_sha256']
assert sha(OLD/'code/src/subspacead/core/pca.py')==plan['pca_source_sha256']
runtime=ROOT/'runtime_code';assert not runtime.exists();shutil.copytree(OLD/'code/src',runtime/'src')
f=runtime/'src/subspacead/core/extractor.py';text=f.read_text()
a='self.model = AutoModel.from_pretrained(model_ckpt).eval().to(DEVICE)'
b='self.model = AutoModel.from_pretrained(model_ckpt, attn_implementation="eager").eval().to(DEVICE)\n        assert self.model.config._attn_implementation == "eager"'
assert text.count(a)==1;text=text.replace(a,b)
assert text.count('output_attentions=True')==1;text=text.replace('output_attentions=True','output_attentions=False')
start=text.index('        if attentions is None:');end=text.index('        # 3. Setup Parameters',start);text=text[:start]+text[end:]
start=text.index('        saliency_mask = self._get_saliency_mask(');end=text.index('        # 5. Feature Aggregation',start)
text=text[:start]+'        saliency_mask = np.zeros((batch_size, h_p, w_p), dtype=np.float32)\n\n'+text[end:]
compile(text,str(f),'exec');f.write_text(text);assert sha(f)==plan['patched_extractor_sha256']
s=(ROOT/'subspace_extension.py').read_text()
for old,new,count in [('126','250',2),('3132','4248',2),('380','512',1),('3300','4300',1)]:
 assert s.count(old)==count;s=s.replace(old,new)
a="PYTHONPATH=f'{OLD}/deps:{OLD}/code:{OLD}/code/src'";assert s.count(a)==1
s=s.replace(a,"PYTHONPATH=f'{OLD}/deps:{ROOT}/runtime_code:{ROOT}/runtime_code/src'")
# Reuse only decoded-pixel-identical prepared PNGs from stopped attempts.
a='Image.fromarray(shifted).save(path)';assert s.count(a)==1;s=s.replace(a,'\n    if not path.exists():Image.fromarray(shifted).save(path)')
namespace={'__file__':str(ROOT/'subspace_extension.py'),'__name__':'memory_bounded_subspace'}
exec(compile(s,'<bounded-extension>','exec'),namespace)
original_prepare=namespace['prepare']
def prepare():
 r=original_prepare();runner=ROOT/'subspace_image_only.py';code=runner.read_text()
 a='    args = get_args()';assert code.count(a)==1
 code=code.replace(a,a+'\n    assert args.bg_mask_method is None and not args.use_specular_filter and args.vis_count == 0\n    assert not args.patch_size and args.agg_method == "mean" and args.batch_size == 1')
 a='                audit_rows.append({"path": str(path), "label": int(is_anomaly), "score": float(img_score)})';assert code.count(a)==1
 parity='''
                if query_rows[i+j]['group'] == 'parity':
                    reference_csv = pd.read_csv(Path(__file__).resolve().parent / 'inputs' / category / f'subspace_{args.seed}_clean.csv')
                    original = [float(row['score']) for _, row in reference_csv.iterrows() if Path(row['path']).parent.name == 'good' and Path(row['path']).name == Path(query_rows[i+j]['image']).name]
                    assert len(original) == 1
                    error = abs(float(img_score)-original[0])
                    assert error <= 1e-4+1e-5*abs(original[0]), ('EARLY_PARITY_FAILED', error)
                    print('EARLY_PARITY_PASS', i+j, error, flush=True)
'''
 code=code.replace(a,a+parity)
 check=f"\nimport inspect, hashlib\nassert str(Path(inspect.getfile(FeatureExtractor)).resolve()) == {str(f.resolve())!r}\nassert hashlib.sha256(Path(inspect.getfile(FeatureExtractor)).read_bytes()).hexdigest() == {sha(f)!r}\n"
 code=code.replace("if __name__ == '__main__':",check+"if __name__ == '__main__':")
 compile(code,str(runner),'exec');runner.write_text(code)
 r.update(generated_runner_sha256=sha(runner),patched_extractor_path=str(f.resolve()),patched_extractor_sha256=sha(f),memory_execution_plan_sha256=sha(ROOT/'subspace_memory_plan.json'),early_parity_before_new_queries=True)
 (ROOT/'subspace/preflight.json').write_text(json.dumps(r,indent=2)+'\n');return r
namespace['prepare']=prepare
namespace['main']()
r=ROOT/'subspace/controller_receipt.json';receipt=json.loads(r.read_text());receipt['memory_execution_plan_sha256']=sha(ROOT/'subspace_memory_plan.json');r.write_text(json.dumps(receipt,indent=2)+'\n')
