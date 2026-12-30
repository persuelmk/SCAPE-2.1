"""Shared legacy fixed-K EM iteration driver."""
import math
from dataclasses import replace
from .em import EMState, PreparedLikelihoods, e_step, m_step, update_weights, _immutable_shape_inputs
from scape2.evidence.geometry import genomic_coordinate


def _parameters(state: EMState) -> dict:
    return {key: list(value) for key, value in state.parameters().items()}


def _genomic(alpha: float, region: dict) -> int:
    return genomic_coordinate(int(alpha), int(region['start0']) + 1, int(region['end0']), region['strand'])


def _diagnostics(prepared: PreparedLikelihoods, state: EMState) -> list[str]:
    import numpy as np
    if prepared.raw_array is not None and not prepared.raw:
        raw = prepared.raw_array
        flat = raw.ravel()
        result = []
        if np.isnan(flat).any(): result.append('NAN')
        if np.isinf(flat).any(): result.append('INF')
        if flat.size and np.all(flat == 0): result.append('ZERO_SUPPORT')
        if raw.shape[0] and np.all(np.ptp(raw, axis=1) == 0): result.append('DEGENERATE_STATE')
    else:
        flat = [v for row in prepared.raw for v in row]
        result = []
        if any(math.isnan(v) for v in flat): result.append('NAN')
        if any(math.isinf(v) for v in flat): result.append('INF')
        if all(v == 0 for v in flat): result.append('ZERO_SUPPORT')
        if all(len(set(row)) == 1 for row in prepared.raw): result.append('DEGENERATE_STATE')
    if state.weights[-1] > sum(state.weights[:-1]):
        result.append('NOISE_DOMINATED')
    return result


def run_fixed_k(state: EMState, prepared: PreparedLikelihoods, *, nround: int,
                region: dict, update_schedule: tuple[int, ...] | None = None,
                fixed_coordinates: bool = False,
                audit_level: str = 'full') -> dict:
    """Shared loop. Returned parameters are post-M; score uses cached pre-M Z.

    audit_level='full' retains per-iteration log-joint/responsibility/states.
    audit_level='summary' keeps ELBO scalars and attaches matrices only on the
    last row (needed for BIC / labels); uses ndarray E/M path (no per-iter tolist).
    """
    if not isinstance(nround, int) or nround <= 0:
        raise ValueError('positive integer nround required')
    if audit_level not in ('summary', 'full'):
        raise ValueError("audit_level must be 'summary' or 'full'")
    k = len(state.alpha)
    schedule = (0,) * nround if k == 1 and update_schedule is None else update_schedule
    if schedule is None or len(schedule) < nround or any(type(i) is not int or not 0 <= i < k for i in schedule):
        raise ValueError('fixed-K loop requires a valid component update schedule')
    keep_full = audit_level == 'full'
    arrays_only = not keep_full

    def positions(s):
        values = [_genomic(a, region) for a in s.alpha]
        return values[0] if k == 1 else values

    initial = e_step(state, prepared, arrays_only=arrays_only)
    cached = initial.log_joint
    validated_fixed = state.fixed if _immutable_shape_inputs(state, prepared) else None
    previous = -math.inf
    trace = []
    error = None
    last_log_joint = None
    last_responsibility = None
    for index in range(nround):
        row = {
            'iteration': index + 1, 'previous_lb': previous, 'pre_update_elbo': None,
            'absolute_delta': None, 'threshold': None, 'converged': False,
            'stop': False, 'termination_reason': None,
        }
        if keep_full:
            row['pre_state'] = _parameters(state)
            row['post_state'] = None
        selected = schedule[index]
        if k > 1:
            row['update_component'] = selected
        shape_validated = validated_fixed is not None and state.fixed is validated_fixed
        e = e_step(state, prepared, cached_log_joint=cached, update_index=selected,
                   _shape_validated=shape_validated, arrays_only=arrays_only)
        cached = e.log_joint
        last_log_joint = e.log_joint
        last_responsibility = e.responsibility
        row['expected_complete_log'] = e.bookkeeping.expected_complete_log
        if keep_full:
            row.update(log_joint=e.log_joint, responsibility=e.responsibility)
        try:
            if fixed_coordinates:
                state = replace(state, weights=update_weights(e.responsibility, molecule_weights=state.fixed.molecule_weights))
            else:
                updated = m_step(state, prepared, e.responsibility, selected,
                                 _shape_validated=shape_validated)
                state = updated.state
            if keep_full:
                row.update(post_state=_parameters(state), genomic_position=positions(state))
            if e.bookkeeping.elbo_error:
                raise ValueError('lower bounder is na.')
        except (ValueError, IndexError, ZeroDivisionError) as exc:
            error = type(exc).__name__
            row.update(stop=True, termination_reason='NAN' if 'lower bounder' in str(exc) else 'DEGENERATE_STATE', exception=error)
            if not keep_full:
                row['log_joint'] = last_log_joint
                row['responsibility'] = last_responsibility
            trace.append(row)
            break
        value = e.bookkeeping.pre_update_elbo
        delta = abs(value - previous)
        threshold = abs(1e-6 * previous)
        negative = value == -math.inf
        converged = not negative and delta < threshold
        last = index + 1 == nround
        row.update(
            pre_update_elbo=value, absolute_delta=delta, threshold=threshold,
            converged=converged, stop=negative or converged or last,
            termination_reason='NEG_INF' if negative else 'CONVERGED' if converged else 'MAX_ITER_REACHED' if last else None,
        )
        trace.append(row)
        if negative:
            previous = -math.inf
            break
        if converged:
            break
        previous = value
    last = trace[-1]
    if not keep_full:
        last['log_joint'] = last_log_joint
        last['responsibility'] = last_responsibility
        last['post_state'] = _parameters(state)
        last['genomic_position'] = positions(state)
    final = {
        'state': _parameters(state), 'iterations': len(trace),
        'scored_iterations': sum(x['pre_update_elbo'] is not None for x in trace),
        'converged': last['converged'], 'termination_reason': last['termination_reason'],
        'last_pre_update_elbo': last['pre_update_elbo'], 'legacy_lb_variable': previous,
        'legacy_returned': error is None, 'exception': error,
        'genomic_position': positions(state), 'diagnostic_flags': _diagnostics(prepared, state),
        'last_responsibility': last.get('responsibility'),
    }
    return {'trace': trace, 'final': final, 'audit_level': audit_level}
