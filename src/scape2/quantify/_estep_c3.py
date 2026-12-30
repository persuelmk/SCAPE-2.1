"""C3: chunked NumPy E-step, preserving native immutable cached-float sharing."""
import math
import numpy as np
from ._estep_c2 import vectorized

DEFAULT_CHUNK_SIZE = 512


def _cache_is_array(cached_log_joint) -> bool:
    return isinstance(cached_log_joint, np.ndarray)


def _component_lookup(state):
    f = state.fixed
    # Dict avoids O(G) list.index per component on every E-step.
    theta_i = {t: j for j, t in enumerate(f.theta)}
    beta_i = {b: j for j, b in enumerate(f.beta_grid)}
    return [(beta_i[b], theta_i[a]) for a, b in zip(state.alpha, state.beta)]


def chunked(state, prepared, *, cached_log_joint=None, update_index=None,
            _shape_validated=False, chunk_size=None, arrays_only=False):
    from . import em
    if not _shape_validated:em._shape(state, prepared)
    size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
    if size not in (256, 512, 1024, 2048, 4096):
        raise ValueError('unsupported frozen E-step chunk size')
    f=state.fixed; k=len(state.alpha); n=len(f.molecules)
    lookup=_component_lookup(state)
    has_cache=cached_log_joint is not None
    selected_index=0 if update_index is None and k==1 else update_index
    if has_cache:
        if _cache_is_array(cached_log_joint):
            if (type(selected_index) is not int or not 0<=selected_index<k or
                    cached_log_joint.shape != (n, k + 1)):
                raise ValueError('cached logjoint requires N by K+1 and a selected PAS index')
        elif (type(selected_index) is not int or not 0<=selected_index<k or
              len(cached_log_joint)!=n or any(len(row)!=k+1 for row in cached_log_joint)):
            raise ValueError('cached logjoint requires N by K+1 and a selected PAS index')
    weights=np.asarray(state.weights,dtype=np.float64)
    if arrays_only:
        return _arrays_single_pass(
            state, prepared, lookup, weights, n, k, has_cache,
            cached_log_joint, selected_index,
        )
    component=[];noise=[];joints=[];responsibility=[];raw_rows=[];shifted_rows=[]
    raw_denominators=[];scaled_denominators=[];observed_values=[]
    q=0.;entropy=0.
    for start in range(0,n,size):
        end=min(start+size,n)
        selected=np.ascontiguousarray(
            em._selected_loglik_columns(prepared, lookup, prepared.noise_log, start, end)
        )
        if has_cache:
            if _cache_is_array(cached_log_joint):
                cache=np.ascontiguousarray(cached_log_joint[start:end],dtype=np.float64)
            else:
                cache=np.asarray(cached_log_joint[start:end],dtype=np.float64,order='C')
        else:
            cache=np.empty((0,0),dtype=np.float64)
        arrays=vectorized(selected,weights,cache,selected_index if has_cache else 0,has_cache)
        likelihood,joint,z,raw,shifted,scales,raw_den,observed,_,_,_=arrays
        # Carry the exact running scalar into the next ordered cumulative sum.
        # Summing chunk totals would change reduction order and is forbidden.
        with np.errstate(all='ignore'):
            if f.molecule_weights is None:
                terms=np.where(z==0.,0.,z*joint).ravel(order='C')
                q=float(np.cumsum(np.concatenate((np.asarray([q]),terms)))[-1])
                terms=np.where(z==0.,0.,-z*np.log(z)).ravel(order='C')
                entropy=float(np.cumsum(np.concatenate((np.asarray([entropy]),terms)))[-1])
            else:
                mw=np.asarray(f.molecule_weights[start:end],dtype=np.float64)[:,None]
                terms=np.where(z==0.,0.,mw*z*joint).ravel(order='C')
                q=float(np.cumsum(np.concatenate((np.asarray([q]),terms)))[-1])
                terms=np.where(z==0.,0.,-mw*z*np.log(z)).ravel(order='C')
                entropy=float(np.cumsum(np.concatenate((np.asarray([entropy]),terms)))[-1])
        for row in likelihood.tolist():component.append(tuple(row[:k]));noise.append(row[-1])
        joint_rows=joint.tolist()
        if has_cache and not _cache_is_array(cached_log_joint):
            # Reference E-step retains these float objects in every saved trace.
            # Their binary64 values are unchanged; this preserves native sharing.
            joints.extend(tuple(row[j] if j==selected_index else cached_log_joint[start+i][j]
                                for j in range(k+1)) for i,row in enumerate(joint_rows))
        else:joints.extend(map(tuple,joint_rows))
        responsibility.extend(map(tuple,z.tolist()))
        raw_rows.extend(map(tuple,raw.tolist()))
        shifted_rows.extend(map(tuple,shifted.tolist()))
        raw_denominators.extend(raw_den.tolist());scaled_denominators.extend(scales.tolist())
        observed_values.extend(observed.tolist())
        del arrays,likelihood,joint,z,raw,shifted,scales,raw_den,observed,terms,joint_rows,selected,cache
    bound=q+entropy;error='ValueError' if math.isnan(bound) else None
    observed_values=tuple(observed_values)
    return em.EStepResult(tuple(component),tuple(noise),tuple(joints),tuple(raw_rows),tuple(shifted_rows),
        tuple(raw_denominators),tuple(scaled_denominators),observed_values,observed_values,
        tuple(responsibility),em.Bookkeeping(q,entropy,None if error else bound,error),
        state.ids+('NOISE',),(True,)*(k+1))


def _arrays_single_pass(state, prepared, lookup, weights, n, k, has_cache,
                        cached_log_joint, selected_index):
    """Production summary: one vectorized pass, contiguous joint/Z only."""
    from . import em
    # Summary mode needs only joint, Z and bookkeeping. Avoid exponentiating
    # discarded raw/component likelihoods and gathering unchanged columns.
    with np.errstate(all='ignore'):
        log_weights=np.log(np.maximum(weights,np.finfo(np.float64).tiny))
        if has_cache:
            joint=np.asarray(cached_log_joint,dtype=np.float64).copy()
            bi,ti=lookup[selected_index]
            joint[:,selected_index]=em._cube_ndarray(prepared)[bi,:,ti]+log_weights[selected_index]
        else:
            joint=em._selected_loglik_columns(prepared,lookup,prepared.noise_log,0,n)
            joint+=log_weights[None,:]
        maxima=np.max(joint,axis=1)
        shifted=np.exp(joint-maxima[:,None])
        scales=np.cumsum(shifted,axis=1)[:,-1]
        z=shifted/scales[:,None]
        if state.fixed.molecule_weights is None:
            q=float(np.cumsum(np.where(z==0.,0.,z*joint).ravel(order='C'))[-1])
            entropy=float(np.cumsum(np.where(z==0.,0.,-z*np.log(z)).ravel(order='C'))[-1])
        else:
            mw=np.asarray(state.fixed.molecule_weights,dtype=np.float64)[:,None]
            q=float(np.cumsum(np.where(z==0.,0.,mw*z*joint).ravel(order='C'))[-1])
            entropy=float(np.cumsum(np.where(z==0.,0.,-mw*z*np.log(z)).ravel(order='C'))[-1])
        bound=q+entropy
    error='ValueError' if math.isnan(bound) else None
    empty=()
    return em.EStepResult(
        empty, empty,
        np.ascontiguousarray(joint), empty, empty, empty, empty, empty, empty,
        np.ascontiguousarray(z),
        em.Bookkeeping(q, entropy, None if error else bound, error),
        state.ids+('NOISE',),(True,)*(k+1),
    )
