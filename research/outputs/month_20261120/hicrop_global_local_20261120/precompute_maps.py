"""Seal maps for finished classes while the encoders process the remaining references."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from boundary_study import produce as boundary
from score import cell


def build(job):
    cell(job)
    boundary(job)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("categories",nargs="+")
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    jobs=[("mvtec",c,k) for c in a.categories for k in (1,2,4,8)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(build,jobs))
