"""Python3.9 adapter for pinned DINOv2 type hints; vendor file bytes unchanged.
Only dinov2 modules compile with postponed annotations, equivalent to adding
`from __future__ import annotations`. No tensor operations or model source edits.
"""
import __future__
import importlib.abc
import importlib.machinery
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
VENDOR=(ROOT/'assets/third_party/dinov2').resolve()
class AnnotationLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        path=Path(self.get_filename(fullname)).resolve()
        assert VENDOR in path.parents
        return compile(self.get_data(str(path)),str(path),'exec',
                       flags=__future__.annotations.compiler_flag,dont_inherit=True)
class AnnotationFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not (fullname=='dinov2' or fullname.startswith('dinov2.')):
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec and isinstance(spec.loader,importlib.machinery.SourceFileLoader):
            origin=Path(spec.origin).resolve()
            assert VENDOR in origin.parents
            spec.loader=AnnotationLoader(fullname,str(origin))
        return spec
if sys.version_info<(3,10):
    sys.meta_path.insert(0,AnnotationFinder())
if __name__=='__main__':
    runpy.run_path(str(ROOT/'run.py'),run_name='__main__')
