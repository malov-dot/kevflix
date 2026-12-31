"""Recover small peaks introduced by dialogue separation, on the original sample clock."""


def remix_if_needed(mixer, original, removal, generated, envelope, *, rate, bed_out,
                    bed_gain=None, **kwargs):
    """Retry only a failed mix, through the same original-audio and voice checks.

    The separated accompaniment can exceed full scale even when the source
    did not. Use short channel-linked gain ramps under the replacement. Never
    edit an untouched source peak or accept an overrange or conflicting remix.
    """
    import numpy as np

    mixed, info = mixer(original, removal, generated, envelope, rate=rate,
                        bed_out=bed_out, bed_gain=bed_gain, **kwargs)
    if not info.get('overrange_samples') or info.get('requires_rescheduling') or not bed_out:
        return mixed, info
    bed = bed_out[-1]
    peaks = np.max(np.abs(bed), axis=1)
    bad = np.flatnonzero(peaks > 1)
    if (not len(bad) or np.any(envelope[bad] <= 0) or np.max(np.abs(original)) > 1
            or not np.isfinite(peaks).all() or np.max(peaks) > 1.25):
        info['separation_peak_unresolved'] = 'outside_edit_or_excessive_peak'
        return mixed, info
    # Merge hits in a transient before drawing a single envelope. The maximum
    # linked reduction wins if two fades meet. Work scales with the recording.
    attack, release = max(1,round(rate*.003)), max(1,round(rate*.018))
    ramp = np.ones(len(peaks), dtype=np.float32)
    for run in np.split(bad, np.flatnonzero(np.diff(bad) > attack)+1):
        start, end = int(run[0]), int(run[-1])+1
        left, right = max(0,start-attack), min(len(peaks),end+release)
        # Keep voice headroom at the peak without ducking a quiet pause.
        reserve = min(.08, float(np.max(np.abs(generated[run]))))
        gain = (.998 - reserve) / float(peaks[run].max())
        ramp[start:end] = np.minimum(ramp[start:end],gain)
        ramp[left:start] = np.minimum(ramp[left:start],np.linspace(1.,gain,start-left,endpoint=False))
        ramp[end:right] = np.minimum(ramp[end:right],np.linspace(gain,1.,right-end))
    # Follow short edits back to unity instead of snapping up at the
    # first untouched frame. At the peak itself always clear full scale.
    ramp = 1 - (1 - ramp) * envelope
    ramp[bad] = np.minimum(ramp[bad], .998 / peaks[bad])
    revised = ramp if bed_gain is None else ramp*bed_gain
    new_bed = []
    retry, checked = mixer(original, removal, generated, envelope, rate=rate,
                           bed_out=new_bed, bed_gain=revised, **kwargs)
    if (checked.get('overrange_samples') or checked.get('requires_rescheduling')
            or not checked.get('original_preserved_in_protected_spans') or not new_bed):
        return mixed, info
    checked['separation_peak_repair'] = dict(samples=int(info['overrange_samples']),
        peak_before=float(peaks.max()), frames=int(np.count_nonzero(ramp<1)),
        max_reduction_db=round(float(-20*np.log10(ramp.min())),3))
    bed_out[-1] = new_bed[0]
    return retry, checked
