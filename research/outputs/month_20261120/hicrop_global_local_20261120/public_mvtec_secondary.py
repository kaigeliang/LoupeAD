"""Transfer and verify the four public texture blocks computed on the second A6000."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from gather_public import SECOND,SSH,sync


ROOT=Path(__file__).resolve().parent
FIRST="TAI:/mnt/data/kaigeliang/hicrop_global_local_20261120/public_mvtec/"
RGB="TAI:/mnt/data/kaigeliang/hicrop_cross_encoder_20261119/mvtec/rgb/"
CATS=("carpet","grid","leather","wood")


def run():
    dest=ROOT/"public_mvtec"
    sync(FIRST+"manifest.json",dest/"manifest.json")
    spec=json.loads((dest/"manifest.json").read_bytes())
    files={n:h for c in CATS for n,h in spec["classes"][c]["sha256"].items()}
    with tempfile.TemporaryDirectory(prefix="hicrop-public-textures-") as directory:
        work=Path(directory)
        listed=work/"files.txt"
        listed.write_text("\n".join(sorted(files))+"\n")
        rgb=work/"rgb"
        rgb.mkdir()
        sync(RGB,str(rgb)+"/",filters=("--files-from",str(listed)))
        assert all(hashlib.sha256((rgb/n).read_bytes()).hexdigest()==h for n,h in files.items())
        subprocess.run(["ssh","kliang-server","mkdir -p ~/projects/hicrop_global_local_20261120/mvtec_public/rgb"],check=True)
        sync(str(rgb)+"/",SECOND+"/mvtec_public/rgb/")
        sync(dest/"manifest.json",SECOND+"/mvtec_public/")
    command=('cd ~/projects/hicrop_global_local_20261120 && '
             'tmux new-session -d -s hcrop_mvpublic_1120 '
             '"cd ~/projects/hicrop_global_local_20261120/transfer_env/hicrop_global_local_20261120 && '
             'export CUDA_VISIBLE_DEVICES=GPU-33996de9-eec4-e94b-5ce9-97e14150f401 OMP_NUM_THREADS=2 '
             'OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 && '
             '~/projects/related_baselines_setup_20261117/hiad-env/bin/python -u public_branches.py whole '
             '--manifest ~/projects/hicrop_global_local_20261120/mvtec_public/manifest.json '
             '--rgb ~/projects/hicrop_global_local_20261120/mvtec_public/rgb '
             '--out ~/projects/hicrop_global_local_20261120/mvtec_public/branches '
             '--categories carpet grid leather wood > ~/projects/hicrop_global_local_20261120/logs/mvtec_public_whole.log 2>&1"')
    subprocess.run(["ssh","kliang-server",command],check=True)
    print("SECONDARY_INPUTS_VERIFIED",len(files),flush=True)
    local=dest/"branches/whole"
    local.mkdir(parents=True,exist_ok=True)
    done=set()
    while len(done)<len(CATS):
        try:
            for c in CATS:
                if c in done:continue
                folder=SECOND+"/mvtec_public/branches/whole/"
                probe=subprocess.run(["ssh","-o","ConnectTimeout=8","kliang-server",
                                      f"test -s ~/projects/hicrop_global_local_20261120/mvtec_public/branches/whole/{c}.json"])
                if probe.returncode: continue
                sync(folder+c+".json",local)
                rec=json.loads((local/(c+".json")).read_text())
                sync(folder+c+".npz",local)
                assert rec["identity"]["manifest"]==hashlib.sha256((dest/"manifest.json").read_bytes()).hexdigest()
                assert rec["scores"]==hashlib.sha256((local/(c+".npz")).read_bytes()).hexdigest()
                sync(local/(c+".npz"),FIRST+"branches/whole/")
                sync(local/(c+".json"),FIRST+"branches/whole/")
                done.add(c)
                print("SECONDARY_MVTEC_DELIVERED",c,len(done),flush=True)
        except subprocess.CalledProcessError as e:
            print("SECONDARY_MVTEC_RETRY",e.returncode,flush=True)
        if len(done)<len(CATS):time.sleep(45)


if __name__=="__main__":run()
