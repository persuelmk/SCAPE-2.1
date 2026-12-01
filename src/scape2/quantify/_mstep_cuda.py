"""GPU screening with strict CPU refinement of every potentially winning grid point.

The full likelihood cube is uploaded once per live region. CUDA float64 scores
only eliminate clearly inferior positions; final objectives, tie ordering and
alpha/beta decisions use the existing Neumaier CPU kernel. Nonfinite inputs
and CUDA OOM use the strict CPU path and are reported in metrics.
"""
import weakref
import numpy as np
from ._mstep_c1 import scores_for_beta,select_alpha_beta as cpu_select,_argmax_strict

_entry=None
_torch=None
MIN_GPU_WORK=250_000
METRICS={'gpu_calls':0,'uploads':0,'cpu_fallbacks':0,'small_cpu_calls':0,'refined_positions':0}

def _backend():
    global _torch
    if _torch is None:
        try:import torch
        except ImportError as e:raise RuntimeError('--device cuda requires CUDA-enabled PyTorch') from e
        if not torch.cuda.is_available():raise RuntimeError('--device cuda requested but CUDA is unavailable')
        _torch=torch
    return _torch

def select_alpha_beta(z_k,cube,eligible,theta,beta_grid):
    global _entry
    # Tiny / protected-coordinate updates are faster on CPU than a CUDA roundtrip.
    if cube.shape[0]*cube.shape[1]*len(eligible)<MIN_GPU_WORK:
        METRICS['small_cpu_calls']+=1
        return cpu_select(z_k,cube,eligible,theta,beta_grid)
    torch=_backend()
    if _entry is None or _entry[0]() is not cube:
        _entry=None
        if not np.isfinite(cube).all():
            METRICS['cpu_fallbacks']+=1
            return cpu_select(z_k,cube,eligible,theta,beta_grid)
        maxima=np.max(np.abs(cube),axis=(1,2))
        try:t=torch.as_tensor(cube,dtype=torch.float64,device='cuda')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache();METRICS['cpu_fallbacks']+=1
            return cpu_select(z_k,cube,eligible,theta,beta_grid)
        _entry=(weakref.ref(cube),t,maxima);METRICS['uploads']+=1
    t,maxima=_entry[1:]
    z=np.where(z_k>0,z_k,0.)
    if not np.isfinite(z).all():
        METRICS['cpu_fallbacks']+=1
        return cpu_select(z_k,cube,eligible,theta,beta_grid)
    try:
        zt=torch.as_tensor(z,dtype=torch.float64,device='cuda')
        scores=torch.matmul(t.transpose(1,2),zt).cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        METRICS['cpu_fallbacks']+=1
        return cpu_select(z_k,cube,eligible,theta,beta_grid)
    METRICS['gpu_calls']+=1
    # Conservative bound exceeds sequential binary64 dot-product error.
    # Two bounds cover uncertainty in both the maximum and each candidate.
    bounds=32*np.finfo(np.float64).eps*max(1,len(z))*maxima*np.sum(np.abs(z))
    if not np.isfinite(scores).all() or not np.isfinite(bounds).all():
        METRICS['cpu_fallbacks']+=1
        return cpu_select(z_k,cube,eligible,theta,beta_grid)
    objectives=np.empty(len(beta_grid));positions=np.empty(len(beta_grid))
    for b in range(len(beta_grid)):
        subset=scores[b,eligible];best=float(np.max(subset))
        candidates=eligible[subset>=best-2*bounds[b]]
        exact=scores_for_beta(z_k,cube[b],candidates)
        k=int(_argmax_strict(exact))
        objectives[b]=exact[k];positions[b]=theta[candidates[k]]
        METRICS['refined_positions']+=len(candidates)
    winner=int(_argmax_strict(objectives))
    return winner,positions[winner],beta_grid[winner],objectives
