"""Small synthetic support/tie tests; no real cached data or model execution."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('support_test',ROOT/'scripts/crop_boundary_server_v2/diagnose_support.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
geometry=m.module(ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/geometry.py','support_test_geometry')


def test_native_448_exact_reflected_strip_union():
    support,fraction,offsets=m.reflected_support(448,448,geometry.shift_offsets)
    expected=np.zeros((448,448),bool);expected[:,:12]=True;expected[-8:,:]=True
    assert offsets==(12,-8)
    assert np.array_equal(support,expected)
    assert np.array_equal(fraction,expected.astype(np.float32))
    assert support.sum()==12*448+8*448-12*8


def test_native_integer_round_and_positive_bilinear_footprint():
    support,fraction,offsets=m.reflected_support(913,701,geometry.shift_offsets)
    assert offsets==(round(12*913/448),round(-8*701/448))
    assert support.shape==(448,448)
    assert np.array_equal(support,fraction>0)
    assert np.any((fraction>0)&(fraction<1))
    assert support[:,0].all() and support[-1,:].all()
    assert not support[100:300,100:300].any()


def test_zero_shift_has_no_synthetic_support():
    support,fraction,offsets=m.reflected_support(13,9,lambda w,h:(0,0))
    assert offsets==(0,0) and not support.any() and fraction.sum()==0


def test_all_equal_map_ties_have_enrichment_one_every_region():
    a=np.ones((448,448),np.float32)
    weights,info=m.fractional_top(a)
    region=np.zeros_like(a,dtype=bool);region[:,:12]=True
    result=m.region_statistics(a,region,weights)
    assert info['top_strict_above_pixels']==0 and info['top_cutoff_tied_pixels']==448*448
    assert abs(weights.sum()-2007)<1e-8
    assert abs(result['top_area_enrichment']-1)<1e-12


def test_cutoff_ties_split_uniformly_without_coordinate_preference():
    a=np.array([[3,2,2],[2,1,0]],dtype=np.float32)
    weights,info=m.fractional_top(a,k=2)
    assert info['top_strict_above_pixels']==1 and info['top_cutoff_tied_pixels']==3
    assert weights[0,0]==1 and np.all(weights[a==2]==1/3)
    reverse,other=m.fractional_top(a[::-1,::-1],k=2)
    assert np.array_equal(reverse[::-1,::-1],weights) and info==other


def test_exact_top_without_cutoff_tie_and_empty_region():
    a=np.arange(9,dtype=float).reshape(3,3)
    weights,info=m.fractional_top(a,k=2)
    assert np.array_equal(weights,a>=7)
    result=m.region_statistics(a,np.zeros((3,3),bool),weights)
    assert result['region_pixels']==0 and result['mean_response'] is None and result['top_area_enrichment'] is None


def test_nonfinite_top_rejected():
    with pytest.raises(ValueError):m.fractional_top(np.array([0.,float('nan')]),k=1)


def test_paired_false_positive_roles_preserve_all_normal_categories():
    assert m.paired_role(False,True)=='new_FP'
    assert m.paired_role(True,True)=='persistent_FP'
    assert m.paired_role(True,False)=='recovered_FP'
    assert m.paired_role(False,False)=='stable_TN'
