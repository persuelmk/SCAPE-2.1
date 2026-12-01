import importlib.util
import numpy as np
import pytest
from scape2.quantify._mstep_c1 import scores_for_beta

def _ordered(z,a,eligible):
    out=[]
    for j in eligible:
        total=0.;c=0.
        for i,zk in enumerate(z):
            if zk>0:
                x=zk*a[i,j];t=total+x
                if abs(total)>=abs(x):c=c+((total-t)+x)
                else:c=c+((x-t)+total)
                total=t
        out.append(total+c)
    return np.array(out)

@pytest.mark.parametrize('seed',[0,4,17])
def test_rowmajor_preserves_every_score(seed):
    rng=np.random.default_rng(seed);a=rng.normal(-4,2,(257,71));z=rng.random(257);z[::7]=0
    a[0,0]=-np.inf;a[1,1]=np.nan;eligible=np.array([0,1,2,5,9,33,70])
    with np.errstate(all='ignore'):expected=_ordered(z,a,eligible)
    np.testing.assert_array_equal(scores_for_beta(z,a,eligible),expected)

def test_small_cuda_work_uses_strict_cpu_without_loading_torch(monkeypatch):
    from scape2.quantify import _mstep_cuda
    from scape2.quantify._mstep_c1 import select_alpha_beta as cpu
    def forbidden():raise AssertionError('small task should not initialize CUDA')
    monkeypatch.setattr(_mstep_cuda,'_backend',forbidden)
    rng=np.random.default_rng(9);cube=rng.normal(-5,1,(3,12,20));z=rng.random(12)
    eligible=np.arange(2,18,dtype=np.int64);theta=np.arange(20,dtype=float);beta=np.array([9.,18.,27.])
    a=cpu(z,cube,eligible,theta,beta);b=_mstep_cuda.select_alpha_beta(z,cube,eligible,theta,beta)
    assert a[:3]==b[:3];np.testing.assert_array_equal(a[3],b[3])

@pytest.mark.skipif(importlib.util.find_spec('torch') is None,reason='CUDA PyTorch optional')
def test_cuda_refinement_matches_cpu(monkeypatch):
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from scape2.quantify._mstep_c1 import select_alpha_beta as cpu
    from scape2.quantify import _mstep_cuda
    monkeypatch.setattr(_mstep_cuda,"MIN_GPU_WORK",0)
    from scape2.quantify._mstep_cuda import select_alpha_beta as gpu
    rng=np.random.default_rng(42);cube=rng.normal(-20,3,(3,257,71));z=rng.random(257);z[::7]=0
    eligible=np.arange(3,68,dtype=np.int64);theta=np.arange(71,dtype=np.float64);beta=np.array([9.,18.,27.])
    # Ties and near-ties must survive GPU pre-screening.
    cube[:,:,11]=cube[:,:,10];cube[:,:,12]=cube[:,:,10]+1e-14
    a=cpu(z,cube,eligible,theta,beta);b=gpu(z,cube,eligible,theta,beta)
    assert a[:3]==b[:3];np.testing.assert_array_equal(a[3],b[3])
    # Nonfinite likelihoods retain the strict CPU behavior.
    bad=cube.copy();bad[0,1,10]=np.nan
    a=cpu(z,bad,eligible,theta,beta);b=gpu(z,bad,eligible,theta,beta)
    assert a[0]==b[0];np.testing.assert_array_equal(a[1:3],b[1:3]);np.testing.assert_array_equal(a[3],b[3])
