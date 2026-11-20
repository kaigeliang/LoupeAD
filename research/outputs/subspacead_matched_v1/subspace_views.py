import json,pathlib,os
m=json.load(open('manifest.json')); base=pathlib.Path('data/prepared/1cls').resolve(); out=pathlib.Path('data/matched').resolve()
for seed in ('17','29','43'):
 for c,entry in m['classes'].items():
  target=out/seed/c; (target/'train/good').mkdir(parents=True,exist_ok=True)
  for part in ('test','ground_truth'):
   dst=target/part; src=base/c/part
   if not dst.exists(): dst.symlink_to(src, target_is_directory=True)
  refs=entry['references'][seed]['4']
  for f in refs:
   src=base/c/'train/good'/pathlib.Path(f).name; dst=target/'train/good'/src.name
   if not src.exists(): raise RuntimeError(str(src))
   if not dst.exists(): dst.symlink_to(src)
  if len(list((target/'train/good').glob('*.JPG')))!=4: raise RuntimeError(str(target))
print('matched: 12 classes, 3 seeds, 4 references')
