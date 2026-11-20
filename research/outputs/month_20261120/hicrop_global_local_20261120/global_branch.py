"""Run the archived SubspaceAD label-free RGB exporter on matched MVTec reference draws."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from score import HERE, BASE, CROSS, SEEDS, core, manifest

MODEL_ROOT = BASE / "subspace_course_parallel_20261117"
NATIVE = MODEL_ROOT / "source/subspace_cached_main_f32.py"
WEIGHT = MODEL_ROOT / "weights/dinov2-g-registers"
HIAD = BASE / "hiad_course_20261117"


def bind(source, dest):
    if dest.is_symlink():
        assert dest.resolve() == source.resolve()
    else:
        dest.symlink_to(source)


def run(cats, shots, seeds):
    assert core.sha(NATIVE) == "7d7e944cbe621af7f594ebcc93d7c4845d228c71d3981a53c99746f1bb952a8a"
    assert core.sha(WEIGHT/"model.safetensors") == "c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051"
    data, msha = manifest("mvtec")
    rgb = CROSS / "mvtec/rgb"
    assert core.sha(CROSS/"mvtec/image_hashes.json") == core.read(CROSS/"frozen_receipt.json")["hashes_sha256"]
    hashes = core.read(CROSS / "mvtec/image_hashes.json")
    folders = [MODEL_ROOT/"source/extra_deps",MODEL_ROOT/"source/deps",MODEL_ROOT/"source/code",
               MODEL_ROOT/"source/code/src",HIAD/"compat_site",HIAD/"extra_site"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,folders)), OPENBLAS_NUM_THREADS="2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HOME=str(MODEL_ROOT/"hf-cache"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(HERE/"scratch"))
    for cat in cats:
        meta = data[cat]
        root = HERE / "global" / "mvtec" / cat
        root.mkdir(parents=True,exist_ok=True)
        cache = HERE/"global_tokens"/cat
        cache.mkdir(parents=True,exist_ok=True)
        env["SUBSPACE_QUERY_CACHE"] = str(cache)
        seen = set()
        for k in shots:
            for s in seeds:
                partition = meta["seeds"][str(s)][str(k)]
                refs, ids = partition["references"],partition["calibration"]+meta["test"]
                assert len(set(refs)) == k and len(set(ids)) == len(ids) and not set(refs).intersection(ids)
                out = root/f"k{k}_s{s}"
                out.mkdir(exist_ok=True)
                identity = dict(category=cat, seed=s, k=k, references=refs, query_ids=ids, manifest=msha,
                                exporter=core.sha(NATIVE), protocol=core.sha(HERE/"protocol.md"))
                if (out/"complete.json").exists():
                    assert core.read(out/"complete.json") == identity
                    continue
                views = out/"views"
                for split, names, prefix in (("train",refs,"r"),("test",ids,"q")):
                    folder = views/cat/split/"good"
                    folder.mkdir(parents=True,exist_ok=True)
                    for i, name in enumerate(names):
                        source = rgb/name
                        if name not in seen:
                            assert core.sha(source) == hashes[name]
                            seen.add(name)
                        bind(source,folder/f"{prefix}{i:05}.png")
                cmd = [sys.executable,"-u",str(NATIVE),"--dataset_name","mvtec_ad","--dataset_path",str(views),
                       "--categories",cat,"--image_res","672","--k_shot",str(k),"--layers=-12,-13,-14,-15,-16,-17,-18",
                       "--model_ckpt",str(WEIGHT),"--aug_count","30","--pca_ev","0.99","--seed",str(s),
                       "--agg_method","mean","--vis_count","0","--outdir",str(out/"native")]
                print("START",cat,k,s,flush=True)
                with (out/"native.log").open("a") as f:
                    subprocess.run(cmd,check=True,env=env,cwd=MODEL_ROOT/"source",stdout=f,stderr=subprocess.STDOUT)
                sources = list((out/"native").rglob("raw448"))
                assert len(sources) == 1
                files = sorted(sources[0].glob("q*.npz"))
                assert len(files) == len(ids)
                for i, path in enumerate(files):
                    assert path.name == f"q{i:05}.npz"
                    bind(path,out/path.name)
                core.save(out/"complete.json", identity)
                print("GLOBAL_COMPLETE",cat,k,s,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("categories",nargs="+")
    parser.add_argument("--shots",type=int,nargs="+",default=[1,4,2,8])
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    args = parser.parse_args()
    run(args.categories,args.shots,args.seeds)
