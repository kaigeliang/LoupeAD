"""Score available public draws and evaluate after all category predictions are sealed."""
import subprocess
import sys
import time

from score import HERE, core


def main():
    root=HERE/"public"
    cats=list(core.read(root/"manifest.json")["classes"])
    while True:
        missing=[c for c in cats if not (root/"predictions"/c/"complete.json").is_file()]
        if not missing: break
        ready=[c for c in missing if all((root/"branches"/arm/f"{c}.json").is_file() for arm in ("local","whole"))]
        if ready:
            subprocess.run([sys.executable,"-u",str(HERE/"public_evaluate.py"),"score","--categories",*ready,"--workers","5"],check=True)
        else:
            time.sleep(30)
    subprocess.run([sys.executable,"-u",str(HERE/"public_evaluate.py"),"evaluate","--workers","6"],check=True)


if __name__=="__main__": main()
