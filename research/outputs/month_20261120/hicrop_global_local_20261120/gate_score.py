"""Evaluate all matched GATE graphs per class with a shared frozen backbone and seed-zero parity."""
import argparse
import os
import sys

import numpy as np
import torch

from gate_controls import DATA,HERE,OUT,SOURCE,WEIGHT,core,location,manifest,validate

sys.path.insert(0,str(SOURCE/"source/GATE-AD/src"))
from gate_ad.backbones import BackboneConfig,get_backbone
from gate_ad.cli.run_one import FIXED_BORDER_PATCHES,FIXED_GAT_HEADS,FIXED_GRID_K,_set_backbone_env
from gate_ad.eval import evaluator
from gate_ad.eval.scoring import score_single_pass
from gate_ad.graph.builder import build_grid_graph
from gate_ad.models.autoencoder import PatchGraphAutoencoder
from gate_ad.utils.io import read_image_rgb
from gate_ad.utils.seed import set_all_seeds

SHOTS=(1,2,4,8)
SEEDS=(0,1,2)


def graph_model(state):
    a=state["args"]
    hidden=[int(v) for v in a["gnn_hidden_dims"].split(",")] if a["gnn_hidden_dims"] else None
    model=PatchGraphAutoencoder(in_dim=state["in_dim"],gnn_layers=a["gnn_layers"],gnn_hidden_dims=hidden,
               gat_heads=FIXED_GAT_HEADS,gat_self_loops=a["gat_self_loops"],latent_dim=a["latent_dim"],
               use_pred_head=not a["no_pred_head"],use_target_proj=not a["no_target_proj"],
               use_mlp=not a["no_mlp"],use_residual=a["gnn_residual"],dropout=a["dropout"])
    model.load_state_dict(state["model"],strict=True)
    return model.cuda().eval(),a


@torch.inference_mode()
def run(categories):
    torch.set_num_threads(2)
    set_all_seeds(0,"cuda:0")
    _set_backbone_env(8,"avg","")
    os.environ["GATEAD_DINOV3_CKPT"]=str(WEIGHT)
    spec,msha=manifest("visa")
    assert core.sha(WEIGHT)=="c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"
    backbone=get_backbone(BackboneConfig(model_name="dinov3_vitb16",device="cuda:0",smaller_edge_size=512,half_precision=False))
    oldroot=SOURCE/"gate_course/course_eval_seed0_v1"
    prior_seal=core.read(oldroot/"scores_sealed.json")
    for cat in categories:
        meta=spec[cat]
        refs={(k,s):meta["seeds"][str(s)][str(k)]["references"] for k in SHOTS for s in SEEDS}
        ids=meta["seeds"]["0"]["1"]["calibration"]+meta["test"]
        assert all(k==len(rs)==len(set(rs)) and not set(ids).intersection(rs) for (k,s),rs in refs.items())
        weights={}
        models={}
        for (k,s),rs in refs.items():
            file=location(cat,k,s)
            rec=core.sha(file)
            if s:
                assert rec==core.read(OUT/f"{cat}_k{k}_s{s}.json")["sha"]
            weights[f"{k}/{s}"]=rec
            state=validate(file,cat,k,s,rs)
            models[k,s]=graph_model(state)
        dest=HERE/"gate/scores"/cat
        dest.mkdir(parents=True,exist_ok=True)
        original=oldroot/"scores"/f"{cat}.npz"
        assert core.sha(original)==prior_seal["classes"][cat]["score_sha256"]
        identity=dict(weights=weights,source=core.sha(__file__),archive=core.sha(original),manifest=msha)
        receipt=dest/"complete.json"
        if receipt.exists():
            assert core.read(receipt)["identity"]==identity
            continue
        with np.load(original) as z:
            order={k:z["shots"].tolist().index(k) for k in SHOTS}
            assert z["ids"].tolist()==ids
            old_scores=z["scores"]
            examples=[0,19,20,len(ids)-1]
            old_maps=z["maps"][:,examples]
        maps=np.lib.format.open_memmap(dest/"heat.tmp.npy",mode="w+",dtype=np.float32,shape=(len(ids),4,3,448,448))
        vals=np.empty((len(ids),4,3),np.float64)
        maxerr=0.
        for i,name in enumerate(ids):
            rgb=read_image_rgb(str(DATA/name))
            wh=rgb.shape[:2]
            tensor,grid_shape=backbone.prepare_image(rgb)
            desc=backbone.extract_features(tensor)
            graph,grid_shape=build_grid_graph(desc,grid_shape,border_patches=0,grid_k=FIXED_GRID_K)
            for ki,k in enumerate(SHOTS):
                for s in SEEDS:
                    net,args=models[k,s]
                    err=score_single_pass(net,graph.x.to("cuda:0"),graph.edge_index.to("cuda:0"),args["a"])
                    field=err.detach().cpu().numpy().reshape(grid_shape).astype(np.float32)
                    value=evaluator._pool_image_score(evaluator._crop_border(field,FIXED_BORDER_PATCHES),
                                                     method=args["image_score_pool"],topk_ratio=args["topk_ratio"])
                    mp=evaluator._resize_bilinear(evaluator._resize_and_smooth(field,wh,sigma=4.),(448,448))
                    assert np.isfinite(mp).all() and np.isfinite(value)
                    vals[i,ki,s]=value
                    maps[i,ki,s]=mp
                    if s==0 and i in examples:
                        ref=old_maps[order[k],examples.index(i)]
                        diff=float(np.linalg.norm(ref-mp)/max(np.linalg.norm(ref),1e-20))
                        maxerr=max(maxerr,diff)
        image_err=max(float((np.abs(vals[:,ki,0]-old_scores[order[k]])/np.maximum(np.abs(old_scores[order[k]]),1e-20)).max())
                      for ki,k in enumerate(SHOTS))
        assert maxerr<.002 and image_err<.002,(cat,maxerr,image_err)
        maps.flush()
        del maps
        os.replace(dest/"heat.tmp.npy",dest/"heat.npy")
        np.savez(dest/"scores.npz",ids=ids,shots=SHOTS,seeds=SEEDS,scores=vals)
        core.save(receipt,dict(identity=identity,max_image_relative=image_err,max_map_relative_rms=maxerr,
                              files={p:core.sha(dest/p) for p in ("heat.npy","scores.npz")}))
        print("GATE_SCORES_SEALED",cat,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("categories",nargs="+")
    run(p.parse_args().categories)
