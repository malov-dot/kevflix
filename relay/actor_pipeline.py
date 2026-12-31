"""Resident cinematic dubbing candidate.

Model analysis (ASR, translation, diarization, speaker embeddings) runs through the injected AnalysisService
(set_analysis_service): GPU models in its lease-owned child, never in this process. Local CPU analysis exists only
as explicit opt-in (local_cpu_analysis=True); it is never a silent fallback. Raw inference is cached once, by
content and exact model identity, in the AnalysisService's GPU child, so a speaker rebinding re-runs only the cheap
plan here.

Unusable references, overlap, timing, or transcript evidence blocks publication.
The beta lane clones each line from its own speech; actor identity is diagnostic.
This path never substitutes a stock voice or overlays unresolved original speech.
"""
from __future__ import annotations
from pathlib import Path
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from .actor_render import ActorRenderer
from . import actor_beta_hook as _beta
from .beta_policy_validator import validate_policy_with_beta_fallback as _validate_policy
from . import subtitle_runtime as _subs
from . import movie_voices
from . import dialogue_units as _units
from . import russian
from . import spoken_clock as _clock
from .cinematic import CinematicSeparator,replacement_envelope,replace_dialogue,actor_mix_levels,CHECKPOINT_SHA256,take_removal_intervals,merge_intervals
from . import take_fit as _fit
from . import take_deess as _deess
from . import slot_fill as _slot                # stdlib-only at import; actor_beta.slot_fill (default on), fuller_retranslation (default off)
from . import actor_surround as _surround       # numpy imported inside its functions
from .nonverbal import nonverbal_reason,sparse_speech_reason,audio_features as tone_features,translation_artifact_reason
from . import audio_evidence as _evidence
from .dialogue import plan_dialogue,overlap,caption_text,is_no_speech
from . import beta_caption_flow as _ctf, beta_first_pass_flow as _fpf   # stdlib-only at import; flags default off
from . import beta_dialogue_ownership as _own   # stdlib-only; used only with actor_beta.caption_targets
from . import beta_line_ledger as _lines        # stdlib-only (sqlite3); used only with actor_beta.caption_targets
from . import kept_speech as _kept              # stdlib-only; numpy only inside the stem check
from . import film_language as _film          # stdlib-only; actor_beta.film_language_lock (default on with the beta)
from . import film_speakers as _film_speakers   # stdlib-only; actor_beta.film_speakers (default on with the beta)
from . import diart_stream as _diart            # stdlib-only; actor_beta.diart_stream (live sidecar, default on with the beta), then actor_beta.diart_turns (file), then pyannote per window
from .language import iso,aligned_caption_style,word_error
from .media import atomic_json,file_hash,resolve_channel_layout,wav_format,WAV_MASK_LAYOUTS
from .speakers import SpeakerBank,cosine,speaker_units
from .movie_faults import MovieConfigurationError,MovieContentFallback
from .timing import schedule_lines
from .resource_budget import ResourceYield
from .actor_reference import make_reference,make_pure_reference,validate_reference_file,validate_reference_audio
from .borrowed_reference import choose_reference_donors as choose_pure_reference_donors, stabilize_scene, check_reply_donors, contaminated_reference
from .dialogue_ledger import (DialogueLedger,ProtectionLedger,add_utterance,merge_spans,
                              persisted_protection_issues,protection_rows,protection_scope,take_span)
from .verified_speech import critical_readback_changes
from .reference_samples import inward_sample_span, quiet_own_plan
from .asr_rescue import rescue_windows,merge_rescue,speech_gap_windows,speech_like
from .dubbing_timing import plan_dubbing_timing
from .original_audio_policy import plan_original_audio,protect_dialogue_mix,original_protection_masks
from .prepared_actor import validate_original_policy,ORIGINAL_POLICY_VERSION,NATURAL_POLICY_VERSION

# Owner decision 2026-10-19: original speech is removed ONLY while someone is actually speaking, never the pauses,
# whispers, steps or music around it, and a dub that is a little too long is fitted into its slot (atempo <= 1.35).
SPEECH_ONLY_REMOVAL_VERSION='speech-only-removal-v1'
TAKE_FIT_MAX_SPEED=1.35
# F03 (2026-11-11): a take that fits before the next onset but runs past its own line is sped up to end on the line (measured on a
# full film: 195 of 906 takes ended more than 0.15 s after the lips stopped, 146 of them untouched because they "fitted").
LINE_FIT_MAX_SPEED=1.20          # tempo spent to end on the line; 1.0 switches the step off (actor_beta.line_fit_max_speed)
LINE_FIT_TOLERANCE_SECONDS=.15   # a take may end this long after the line (actor_beta.line_fit_tolerance_seconds)
# A line at least this long (seconds) is cloned from its own audio (its own loudness/delivery); shorter lines use the bank reference.
PREFER_OWN_REFERENCE_SECONDS=0.0   # owner rule 2026-10-20: EVERY dubbed line is cloned from its own audio (0.0); a larger actor_beta.prefer_own_reference_seconds is the legacy bank-for-short-lines behaviour


def relax_solo_overlap(cues,issues,all_cues,tolerance=.12):
    """An 'overlapping dialogue' flag needs a second TRANSCRIBED line spoken at the same time. When the diarizer reports a
    second voice but no other cue overlaps this one, there is nothing to confuse: the line is dubbed (the removal is
    speech-only, so the unreferenced second voice goes with the stem). Returns the ids that were relaxed."""
    relaxed=[]
    for cue in cues:
        if not (cue.get('overlapped') or cue.get('turn_overlap') is True):continue
        if any(other is not cue and other.get('id')!=cue.get('id') and overlap(other,cue)>tolerance for other in all_cues):continue
        cue['overlapped']=False;cue.pop('turn_overlap',None);cue['overlap_relaxed']='no_second_transcribed_line'
        relaxed.append(cue['id'])
    if relaxed:issues[:]=[i for i in issues if not (i.get('kind')=='overlapping_dialogue' and i.get('cue') in relaxed)]
    return relaxed


def overlap_policy(config):
    """Tunable dialogue-quality thresholds (actor_beta settings; every default reproduces the earlier fixed behaviour).
    overlap_word_fraction: a word is 'uncertain overlap' when a second speaker covers more than this share of it.
    overlap_span_seconds / overlap_span_fraction: a cue is 'overlapped' when one shared span exceeds
    max(seconds, fraction * cue length). unclear_min_probability / unclear_word_floor: ASR confidence for 'unclear'."""
    beta=_beta.beta_settings(config) or {}
    def number(key,default,low,high):
        try:value=float(beta.get(key,default))
        except (TypeError,ValueError):return default
        return value if math.isfinite(value) and low<=value<=high else default
    return {'word_fraction':number('overlap_word_fraction',.25,.05,1.0),
            'span_seconds':number('overlap_span_seconds',.12,0.0,5.0),
            'span_fraction':number('overlap_span_fraction',0.0,0.0,1.0),
            'min_probability':number('unclear_min_probability',.65,.1,.95),
            'word_floor':number('unclear_word_floor',.5,.05,.9),
            'bank_min':number('bank_reference_min_seconds',BANK_REFERENCE_MIN_SECONDS,1.0,10.0),
            'fit_max_speed':min(1.22 if beta else 1.6,number('take_fit_max_speed',TAKE_FIT_MAX_SPEED,1.0,1.6)),
            'line_fit_max_speed':min(1.04 if beta else 1.5,number('line_fit_max_speed',LINE_FIT_MAX_SPEED,1.0,1.5)),
            'line_fit_tolerance':number('line_fit_tolerance_seconds',LINE_FIT_TOLERANCE_SECONDS,0.0,1.0),
            'solo_relax':beta.get('overlap_solo_relax') is True,
            'keep_untimed_words':beta.get('keep_untimed_words') is not False,       # F22
            'fragment_seconds':number('merge_short_fragment_seconds',0.0,0.0,3.0),
            'low_word_share':number('unclear_low_word_share',0.0,0.0,0.6),
            'extend_merged':beta.get('reference_extend_merged_labels') is True,
            'borrow_reference':beta.get('borrow_reference') is True,
            'donor_pitch_rule':beta.get('donor_unknown_pitch_needs_same_label') is not False,      # F14
            'clip_speech_span':beta.get('clip_short_speech_span') is not False,                    # F14
            'concise_retranslation':beta.get('concise_retranslation') is True,
            # F13: default on with the beta lane; only an explicit false turns the timed pass off
            'timed_translation':bool(beta) and beta.get('timed_translation') is not False,
            'language_correction':beta.get('language_correction') is True,
            'nonverbal_audio':beta.get('nonverbal_audio') is True,
            'reject_unintelligible':beta.get('reject_unintelligible') is True,
            # F16: three independent switches, all on unless set to false
            'chant_evidence':beta.get('chant_needs_singing_evidence') is not False,
            'speech_gap_rescue':beta.get('asr_speech_gap_rescue') is not False,
            'second_reading':beta.get('asr_second_reading') is not False,
            'deess_takes':beta.get('deess_takes') is True,
            'slot_fill':_slot.settings(_beta.beta_settings(config))}     # None when the beta lane is off: slot fill off


REFERENCE_DONOR_MAX_GAP_SECONDS=36.
REFERENCE_DONOR_PITCH_SEMITONES=5.      # a donor whose median pitch is further than this from the line's is a different-sounding voice


def choose_reference_donors(cues,refused_ids,usable,speech_regions,*,max_gap=REFERENCE_DONOR_MAX_GAP_SECONDS):
    """Owner decision 2026-10-19: every spoken line is dubbed. A line whose own audio cannot be a reference (too short,
    overlapped by laughter, no usable embedding) borrows the reference of another cue of this window that already has a
    usable voice (usable(cue) -> bool). Preference: a similar-sounding voice (median pitch within
    REFERENCE_DONOR_PITCH_SEMITONES when both are known), then the same dominant raw diarization label, then the nearest
    in time, then the longer cue. A donor further than max_gap seconds is never used. Returns {cue_id: {'donor','same_raw_label',
    'gap_seconds'}}; a refused cue with no donor is absent (it keeps its original audio)."""
    def span(cue):return float(cue.get('speech_start') or cue['start']),float(cue.get('speech_end') or cue['end'])
    def label(cue):
        try:return dominant_reference_label(cue,speech_regions)
        except ValueError:return None
    donors=[c for c in cues if c['id'] not in refused_ids and not (c.get('overlapped') or c.get('turn_overlap') is True)
            and usable(c)]
    picks={}
    for cue in cues:
        if cue['id'] not in refused_ids:continue
        mine=label(cue);begin,stop=span(cue);ranked=[]
        for donor in donors:
            x,y=span(donor);gap=max(0.,x-stop,begin-y)
            if gap>max_gap:continue
            same=mine is not None and label(donor)==mine
            f1,f2=cue.get('f0_median_hz'),donor.get('f0_median_hz')
            far=bool(f1 and f2 and abs(12*math.log2(float(f1)/float(f2)))>REFERENCE_DONOR_PITCH_SEMITONES)
            ranked.append((1 if far else 0,0 if same else 1,round(gap,6),-(y-x),donor['id'],same,donor))
        if ranked:
            best=min(ranked,key=lambda item:item[:5])
            picks[cue['id']]={'donor':best[6],'same_raw_label':best[5],'gap_seconds':round(best[2],3),'pitch_mismatch':bool(best[0])}
    return picks


def vox_options(config):
    """Extra Vox render options. actor_beta.vox_reference_only (default off): clone from the reference AUDIO alone and never
    prompt Vox with the reference's source-language transcript (measured: the transcript prompt stretches English takes)."""
    return {'reference_only':True} if (_beta.beta_settings(config) or {}).get('vox_reference_only') is True else {}


SLACK_EDGE_BLIND_SECONDS=.5     # F01: the detector's last half second at the edge of the analysed audio is provisional


def slack_edge_blind(config):
    """actor_beta.slack_edge_blind_seconds (0-3, default 0.5; 0 = off): when no later onset was detected, a take's tail may not
    run into the last N seconds of the analysed audio. The next window may find a line starting there (F01)."""
    value=(_beta.beta_settings(config) or {}).get('slack_edge_blind_seconds',SLACK_EDGE_BLIND_SECONDS)
    if isinstance(value,bool):return SLACK_EDGE_BLIND_SECONDS
    try:value=float(value)
    except (TypeError,ValueError):return SLACK_EDGE_BLIND_SECONDS
    return value if math.isfinite(value) and 0.<=value<=3. else SLACK_EDGE_BLIND_SECONDS


def prefer_own_seconds(config):
    """Cue length from which a line is cloned from its own audio (actor_beta.prefer_own_reference_seconds, validated)."""
    value=(_beta.beta_settings(config) or {}).get('prefer_own_reference_seconds',PREFER_OWN_REFERENCE_SECONDS)
    try:value=float(value)
    except (TypeError,ValueError):return PREFER_OWN_REFERENCE_SECONDS
    return value if math.isfinite(value) and value>=0.0 else PREFER_OWN_REFERENCE_SECONDS


def line_fit_target(seconds,span,window,*,max_speed=LINE_FIT_MAX_SPEED,tolerance=LINE_FIT_TOLERANCE_SECONDS):
    """Seconds a take of `seconds` is fitted to (F03). `window` is the hard limit (next onset, silence slack, committed
    window); `span` is the line's own length. A take that already ends within `tolerance` of the line, an unusable span, or
    max_speed <= 1 gives `window` (the earlier behaviour). Otherwise the target is the line end plus `tolerance`, or as near
    to it as a tempo of `max_speed` reaches, and never beyond `window`."""
    seconds,span,window=float(seconds),float(span),float(window)
    if max_speed<=1. or span<=0 or window<=0 or seconds<=0:return window
    line=min(window,span+tolerance)
    if seconds<=line+_fit.OVERRUN_TOLERANCE_SECONDS:return window
    reachable=seconds/max_speed+_fit.DEFAULT_MARGIN_SECONDS      # fit_take aims this margin inside its slot
    return min(window,max(line,reachable))


def window_fit_factor(receipt,window):
    """The tempo the WINDOW demanded of this take (1.0 when it fitted unfitted). choose_take calls a take 'fast' by this
    number: tempo spent beyond it only moves the end of the take onto the line (F03) and is not a sign of a poor take."""
    fit=receipt.get('fit') or {}
    factor=float(fit.get('factor') or 1.)
    try:before=float(fit.get('before_seconds') or 0)
    except (TypeError,ValueError):before=0.
    if not fit.get('applied') or before<=0 or window<=0:return factor
    if before<=window+_fit.OVERRUN_TOLERANCE_SECONDS:return 1.
    return min(factor,before/(window-min(_fit.DEFAULT_MARGIN_SECONDS,window/4)))


def fit_rendered_take(path,receipt,window,*,ffmpeg,runner=None,max_speed=TAKE_FIT_MAX_SPEED):
    """Owner decision 2026-10-19: a take that runs past its slot is fitted INTO it with one pitch-preserving atempo
    (<= TAKE_FIT_MAX_SPEED) instead of losing the whole cue to original audio. The fitted take is a NEW file named by the
    unfitted take's sha256 and the exact factor, with its own sha256 and receipt (fit receipt, unfitted length and hash
    kept), so claims, private copies, readback, the ledger and the mix see one consistent take. A take that fits, cannot
    be fitted (rate/channel mismatch, beyond the maximum speed) or whose fit fails (ffmpeg error, unreadable output) is
    returned UNCHANGED with the reason in receipt['fit']; the scheduler then reports its overrun for that cue only.
    Cancellation, resource waits and timeouts always propagate."""
    import soundfile as sf
    from .process import Cancelled
    seconds=float(receipt.get('seconds') or 0)
    if window<=0 or seconds<=window:return path,receipt
    try:
        import numpy as np
        samples,take_rate=sf.read(str(path),dtype='float32')
        if take_rate!=48000 or samples.ndim!=1:
            return path,dict(receipt,fit={'applied':False,'reason':'unsupported_take_format'})
        # E1 emits audio in fixed blocks. Spend only near-silent padding
        # before accelerating speech. Retain 40 ms at onset and 80 ms at
        # release and never cut an internal pause or a voiced sample.
        if not np.isfinite(samples).all():return path,dict(receipt,fit={'applied':False,'reason':'nonfinite_take'})
        active=np.flatnonzero(np.abs(samples)>0.00032)
        if not active.size:return path,dict(receipt,fit={'applied':False,'reason':'silent_take'})
        first=max(0,int(active[0])-round(.04*take_rate))
        last=min(len(samples),int(active[-1])+1+round(.08*take_rate))
        if receipt.get('engine')=='VoxCPM2/audio.cpp' and not receipt.get('singing'):
            from .take_quality import vox_fit_bounds
            first,last=vox_fit_bounds(samples,take_rate,window,first,last)
        edges=(first,len(samples)-last)
        trimmed=samples[first:last]
        needed=len(trimmed)/take_rate/window
        if needed>max_speed*1.02:
            # Far too long: tighten as far as still sounds natural instead of not at all. It keeps counting as an overrun (another
            # seed and a shorter wording are tried first); a quick exchange can absorb the rest (schedule_around_protection).
            slot=len(trimmed)/take_rate/max_speed+_fit.DEFAULT_MARGIN_SECONDS
        else:slot=window
        fitted,fit=_fit.fit_take(trimmed,take_rate,slot,max_speed=max_speed,ffmpeg=ffmpeg,runner=runner)
        if slot!=window:fit=dict(fit,partial=True,needed=round(needed,3))
        if not fit.get('applied') and not any(edges):return path,dict(receipt,fit=fit)
        if any(edges):fit=dict(fit,removed_silent_edge_frames=list(edges))
        unfitted=str(receipt.get('sha256') or file_hash(Path(path)))
        target=Path(path).with_name('%s-fit-%s-%04d-%d-%d.wav'%(Path(path).stem[:44],unfitted[:16],round(fit['factor']*1000),*edges))
        temp=target.with_name(target.name+'.%d.tmp'%os.getpid())
        try:
            # libsndfile stamps a wall-clock PEAK chunk, so identical samples written a second apart differ in bytes. Reuse an
            # existing fit whenever its PCM is identical, and only write (atomically) when it is not there yet.
            reuse=False
            if target.exists():
                import numpy as np
                try:
                    existing,existing_rate=sf.read(str(target),dtype='float32')
                    reuse=existing_rate==take_rate and existing.shape==fitted.shape and bool(np.array_equal(existing,fitted))
                except (RuntimeError,ValueError,OSError):reuse=False       # unreadable stale file: replace it
            if not reuse:
                sf.write(str(temp),fitted,take_rate,subtype='FLOAT',format='WAV')
                os.replace(temp,target)
        finally:
            if temp.exists():temp.unlink()
        new_seconds=len(fitted)/take_rate
        fitted_receipt=dict(receipt,seconds=new_seconds,sha256=file_hash(target),timing_overrun=new_seconds>window,
                            fit=fit,unfitted_seconds=seconds,unfitted_sha256=unfitted)
        if 'audio' in receipt:fitted_receipt['audio']=str(target)
        return target,fitted_receipt
    except (Cancelled,ResourceYield,TimeoutError):raise
    except (ValueError,RuntimeError,OSError) as error:
        return path,dict(receipt,fit={'applied':False,'reason':'fit_failed','error':'%s: %s'%(type(error).__name__,str(error)[:200])})


def deess_rendered_take(path,receipt):
    """Lower the hot fricative bursts of a rendered take (relay/take_deess.py: Vox \"s/sh/f\" bursts are 5 dB hotter than the
    actors' own and read as static when played loudly). Same contract as fit_rendered_take: the result is a NEW file named by
    the source take's sha256, with its own sha256 and receipt (the de-ess receipt and the earlier sha256 kept), so claims,
    private copies, readback, the ledger and the mix see one consistent take. A take with no hot burst, a format the
    de-esser does not handle, or any failure is returned UNCHANGED (the reason is in receipt['deess'])."""
    import soundfile as sf
    try:
        samples,take_rate=sf.read(str(path),dtype='float32')
        shaped,info=_deess.deess(samples,take_rate)
        if not info.get('applied'):return path,dict(receipt,deess=info)
        source=str(receipt.get('sha256') or file_hash(Path(path)))
        target=Path(path).with_name('%s-ds-%s.wav'%(Path(path).stem[:48],source[:16]))
        temp=target.with_name(target.name+'.%d.tmp'%os.getpid())
        try:
            reuse=False
            if target.exists():
                import numpy as np
                try:
                    existing,existing_rate=sf.read(str(target),dtype='float32')
                    reuse=existing_rate==take_rate and existing.shape==shaped.shape and bool(np.array_equal(existing,shaped))
                except (RuntimeError,ValueError,OSError):reuse=False
            if not reuse:
                sf.write(str(temp),shaped,take_rate,subtype='FLOAT',format='WAV')
                os.replace(temp,target)
        finally:
            if temp.exists():temp.unlink()
        shaped_receipt=dict(receipt,sha256=file_hash(target),deess=info,pre_deess_sha256=source)
        if 'audio' in receipt:shaped_receipt['audio']=str(target)
        return target,shaped_receipt
    except (ValueError,RuntimeError,OSError) as error:
        return path,dict(receipt,deess={'version':_deess.VERSION,'applied':False,'reason':'deess_failed','error':'%s: %s'%(type(error).__name__,str(error)[:200])})


# Owner decision 2026-10-19: Vox take length AND clarity vary with the sampling seed (the same words ran 3.8 s and read back
# perfectly on one seed, 1.3 s and read back as other words on another), so a take that does not fit its slot or does not
# read back clean is re-rendered on these seeds before the cue is given up.
TAKE_RETRY_SEEDS=(7,1234,2024)
READBACK_ORDINARY_ERROR=.25
PREFERRED_FIT_FACTOR=1.06      # a take sped up more than this is a poorer (rushed) take: other seeds are tried before accepting it (was 1.30, 2026-10-20)
UNINTELLIGIBLE_ERROR=1.0       # readback word error at or above this: the take says other words altogether
UNINTELLIGIBLE_SIMILARITY=.5   # ... and its letters resemble the intended words less than this


CONCISE_WORDS_PER_SECOND=3.4
CONCISE_SEEDS=(42,7,1234)


TRANSLATION_RETRY_CODES=frozenset({'translation_truncated','translation_empty','translation_unfaithful'})

# Language of each recognized segment (owner decision 2026-10-20: lines already in English are never dubbed, and Russian
# speech must never be mistaken for English). A window is recognized in ONE language; a window with an English scene
# makes Whisper write the Russian speech around it down as English words (and the reverse). The spoken language of each
# segment is therefore read from the audio itself, and a segment whose audio language differs with confidence is decoded
# again in that language.
LINES_BESIDE=3                       # lines whose takes are checked and reworded at once (asr_cpu_check_model)
LID_MIN_SECONDS=.6
LID_MIN_PROBABILITY=.85
LID_PAD_SECONDS=.1
# Languages a segment may be re-decoded into: a short Russian aside was once identified as Chinese (p .85) and replaced by
# '不客气'. The detector's answer must be a language a film of this kind plausibly speaks, and the new decoding must look at
# least as confident as the one it replaces.
LID_ALLOWED=frozenset(('en','ru','uk','be','bg','sr','pl','cs','sk','es','pt','fr','it','de','nl','ro','ca','tr','el','hu','sv','da','no','fi'))
LID_MAX_CONFIDENCE_DROP=.05
# A re-decoding must also be a confident reading in its own right: two clean Spanish lines of a Spanish-language test film became Turkish
# ('Elbette. Elbette.') and English ('But hey, that's you.') at word confidence .56-.59, while the corrections that were right
# read .72 and above. Replacements that carry no word confidences (no word timestamps) are judged by the drop rule alone.
LID_MIN_REPLACEMENT_CONFIDENCE=.70


def shift_segments(segments,offset):
    """Copies of recognizer segments with every time moved by `offset` seconds."""
    return [{**seg,'start':float(seg['start'])+offset,'end':float(seg['end'])+offset,
             'words':[{**word,'start':float(word['start'])+offset,'end':float(word['end'])+offset} for word in seg.get('words') or []]}
            for seg in segments]


def mean_word_probability(segments):
    """Mean recognizer confidence over every word of the given segments (0 when there are none)."""
    values=[float(word.get('probability',0.)) for seg in segments for word in seg.get('words') or []]
    return sum(values)/len(values) if values else 0.


# F02 film language lock: in a film decoded in ITS language, a segment whose words came out poorly (mean word probability
# under FILM_GUARD_MAX_CONFIDENCE) in a window whose own detected language is another one (at least FILM_GUARD_MIN_DETECTION
# sure) is read a second time in that language; the second reading replaces the first only when it is clearly recognized
# (LID_MIN_REPLACEMENT_CONFIDENCE). This is what keeps a short English line in a Russian film from being dubbed as gibberish.
FILM_GUARD_MAX_CONFIDENCE=.5
FILM_GUARD_MIN_DETECTION=.5


def film_guard_ids(segments,ids,detected,window_language,*,max_confidence=FILM_GUARD_MAX_CONFIDENCE,
                   min_detection=FILM_GUARD_MIN_DETECTION):
    """ids (one per segment, see apply_language_corrections) with {'language','probability','guard':True} filled in for
    every poorly recognized segment that the per-segment audio check does not already send to another language. `detected`
    is the window's own language detection ({'language','probability'}) or None. Pure; returns a new list."""
    out=list(ids)+[None]*max(0,len(segments)-len(ids))
    found=str((detected or {}).get('language') or '');probability=float((detected or {}).get('probability') or 0.)
    if found not in LID_ALLOWED or found==window_language or probability<min_detection:return out
    for index,segment in enumerate(segments):
        ident=out[index]
        if (ident and str(ident.get('language') or '') in LID_ALLOWED and ident.get('language')!=window_language
                and float(ident.get('probability') or 0.)>=LID_MIN_PROBABILITY):continue      # the audio check decides this one
        if not str(segment.get('text','')).strip() or not segment.get('words'):continue
        if mean_word_probability([segment])<max_confidence:
            out[index]={'language':found,'probability':probability,'guard':True}
    return out


def apply_language_corrections(segments,ids,redecode,window_language,*,min_probability=LID_MIN_PROBABILITY):
    """segments: recognizer segments (seconds from the window origin); ids[i]: {'language','probability'} of segment i's
    audio or None; redecode(i, language) -> replacement segments or None. Returns (segments, corrections, spans) where
    spans are (start, end, language) of every re-decoded stretch. An id marked 'guard' (film_guard_ids) is a second reading
    of a poorly recognized segment: it needs no audio-id probability, and it wins only when its own words are clearly
    recognized."""
    out,corrections,spans=[],[],[]
    for index,segment in enumerate(segments):
        ident=ids[index] if index<len(ids) else None
        found=str((ident or {}).get('language') or '')
        probability=float((ident or {}).get('probability') or 0.)
        guard=bool(ident) and ident.get('guard') is True
        if ident and found in LID_ALLOWED and found!=window_language and (probability>=min_probability or guard):
            replacement=redecode(index,found)
            if guard:
                accepted=bool(replacement) and mean_word_probability(replacement)>=LID_MIN_REPLACEMENT_CONFIDENCE
            else:
                accepted=bool(replacement and mean_word_probability(replacement)>=mean_word_probability([segment])-LID_MAX_CONFIDENCE_DROP
                              and (not any(item.get('words') for item in replacement)
                                   or mean_word_probability(replacement)>=LID_MIN_REPLACEMENT_CONFIDENCE))
            if accepted:
                out.extend(replacement)
                corrections.append({'start':segment['start'],'end':segment['end'],'window_language':window_language,
                                    'detected':found,'probability':round(probability,3),'before':segment.get('text'),
                                    'after':' '.join(str(item.get('text','')) for item in replacement),
                                    **({'basis':'film-lock-guard'} if guard else {})})
                spans.append((min(item['start'] for item in replacement),max(item['end'] for item in replacement),found))
                continue
        out.append(segment)
    out.sort(key=lambda item:(item['start'],item['end']))
    return out,corrections,spans


# F16: a segment the recognizer was unsure about, inside the detector's speaking windows, is read once more without VAD.
SECOND_READING_MIN_SECONDS=.3
SECOND_READING_MIN_COVERAGE=.5        # share of the segment the detector marks as speech
SECOND_READING_MIN_CONFIDENCE=.5      # the new reading's mean word confidence must reach this ...
SECOND_READING_MIN_GAIN=.15           # ... and beat the first reading by this much
SECOND_READING_MAX_PER_WINDOW=6
SECOND_READING_PAD=.35
_SECOND_READING_JUNK=frozenset(('credits_hallucination','sound_tag','music_mark','foreign_script','no_text'))


def weak_segments(segments,turns,origin,*,minimum_probability,word_floor,low_word_share,whisper_no_speech=False):
    """Indices of recognizer segments (times relative to `origin`) that plan_dialogue would mark unclear on confidence alone
    (mean word probability under `minimum_probability`, or more than `low_word_share` of the words under `word_floor`), that
    last at least SECOND_READING_MIN_SECONDS and lie inside the detector's speaking windows (`turns`, absolute) for at least
    SECOND_READING_MIN_COVERAGE of their length. The lowest-confidence SECOND_READING_MAX_PER_WINDOW, in time order."""
    picks=[]
    for index,segment in enumerate(segments):
        if is_no_speech(segment,whisper_no_speech) or segment.get('recognition_pass'):continue      # never a rescued segment
        words=segment.get('words') or []
        if not words:continue
        a,b=float(segment['start'])+origin,float(segment['end'])+origin
        if b-a<SECOND_READING_MIN_SECONDS:continue
        values=[float(word.get('probability',0.)) for word in words]
        mean=sum(values)/len(values)
        low=sum(1 for value in values if value<word_floor)
        if not (mean<minimum_probability or low>low_word_share*len(values)):continue
        spans=merge_spans([(max(a,float(t['start'])),min(b,float(t['end']))) for t in turns if min(b,float(t['end']))>max(a,float(t['start']))])
        if sum(y-x for x,y in spans)<SECOND_READING_MIN_COVERAGE*(b-a):continue
        picks.append((mean,index))
    return sorted(index for _,index in sorted(picks)[:SECOND_READING_MAX_PER_WINDOW])


def apply_second_readings(segments,picks,redecode):
    """(segments, records). redecode(index) -> replacement segments (relative times) or None. A replacement is taken only when
    it has words, its mean word confidence reaches SECOND_READING_MIN_CONFIDENCE and beats the first reading by
    SECOND_READING_MIN_GAIN, and its text is not an invented credit line, tag or foreign script. Otherwise the first reading
    stays, exactly as it was."""
    out=list(segments);records=[]
    for index in picks:
        first=segments[index]
        before=mean_word_probability([first])
        replacement=redecode(index) or []
        replacement=[item for item in replacement if item.get('words') and str(item.get('text','')).strip()]
        after=mean_word_probability(replacement)
        text=' '.join(str(item.get('text','')).strip() for item in replacement)
        taken=bool(replacement) and after>=SECOND_READING_MIN_CONFIDENCE and after>=before+SECOND_READING_MIN_GAIN \
            and nonverbal_reason(text) not in _SECOND_READING_JUNK
        records.append({'start':first['start'],'end':first['end'],'before':first.get('text'),'after':text or None,
                        'before_confidence':round(before,3),'after_confidence':round(after,3),'taken':taken})
        if taken:
            out[index]=[dict(item,recognition_pass='second-reading-no-vad') for item in replacement]
    flat=[]
    for item in out:
        flat.extend(item if isinstance(item,list) else [item])
    flat.sort(key=lambda item:(item['start'],item['end']))
    return flat,records


cue_script_language='ru'


def cue_language(cue,spans,origin,default):
    """(language, from_audio): that of the re-decoded stretch covering most of the cue (confirmed by its audio), else the
    window's (not confirmed)."""
    begin,stop=float(cue['start'])-origin,float(cue['end'])-origin
    best,best_overlap,confirmed=default,0.,False
    letters=[ch for ch in str(cue.get('text') or '') if ch.isalpha()]
    if letters and default=='en' and sum(1 for ch in letters if 'Ѐ'<=ch<='ӿ')/len(letters)>=.7:
        best=cue_script_language   # Cyrillic words in a window labelled English are Russian, whatever the label says
    for a,b,found in spans:
        covered=max(0.,min(stop,b)-max(begin,a))
        if covered>best_overlap and covered>=.5*max(stop-begin,1e-6):best,best_overlap,confirmed=found,covered,True
    return best,confirmed


def nonverbal_evidence(cue_speech,rate_in,events):
    """Acoustic features of one cue's ORIGINAL vocals (any rate, mono or multichannel) merged with the pitch-recitation
    features the chant rule reads; {} when the excerpt is too short."""
    x=_evidence.to_mono_16k(cue_speech,rate_in)
    features=_evidence.cue_features(x,16000)
    if features:
        extra=tone_features(x,16000)
        if extra:features={**features,**extra}
    return features


def text_similarity(expected,heard):
    """0..1 resemblance of the letters of two texts (case, spacing and punctuation ignored)."""
    import difflib
    def plain(text):return re.sub(r'[\W_]+','',str(text).casefold())
    a,b=plain(expected),plain(heard)
    return difflib.SequenceMatcher(None,a,b).ratio() if a and b else 0.


def already_english(source,english):
    """True when the translation is the source text itself (ignoring case, punctuation and spacing): the line was English
    already, so re-speaking it would only replace the real actor's English with a copy."""
    def plain(text):return re.sub(r'[\W_]+',' ',str(text).casefold()).strip()
    return bool(plain(source)) and plain(source)==plain(english)


def spoken_word_target(seconds):
    """Soft target for conversational English, about 165 words per minute (2.25 a second cut the meaning of long lines)."""
    return max(2,min(60,round(seconds*2.75)))


def overlong_translation(english, seconds):
    """(fewest, most) words to ask for when a complete translation cannot be said in the line's own time, else None. The first
    request never carries a limit: told to be quick, the translator cut far below it and answered questions instead of asking them."""
    words=english_word_count(english)
    if seconds<=0 or words<=max(3, seconds*3.1):return None
    most=spoken_word_target(seconds)
    return (max(2,round(most*.8)),most) if most<words else None


_NEGATIVE=re.compile(r"n't\b|\b(?:not|no|never|cannot|without|nothing|nobody|nowhere|none|neither|nor|nope|nah)\b")


def rewording_changes(english,shorter):
    """critical_readback_changes for another WORDING instead of a reading: "you don't want to?" -> "no?" says the same, so a
    line that was negative only has to stay negative (and the other way round); numbers stay strict."""
    negative=[bool(_NEGATIVE.search(str(x).lower().replace('’',"'"))) for x in (english,shorter)]
    return [x for x in critical_readback_changes(english,shorter) if x!='negation_changed' or negative[0]!=negative[1]]


def original_dialogue_rows(cues, fallback):
    """A refused voice is not a refused transcript. Keep display text separate
    from the synthesis queue, its claims, and the lists of published audio.
    """
    rows = []
    for c in cues:
        if set(fallback.get(c['id']) or ()) != {'actor_reference_unavailable'}:
            continue
        if (not _units.non_english_source(c.get('language')) or c.get('nonverbal')
                or c.get('singing') or c.get('unclear') or not c.get('text')
                or nonverbal_reason(c['text']) or (c.get('probability') or 0) < .6):
            continue
        rows.append({k: c[k] for k in ('id', 'text', 'language')})
    return rows


def review_budget(store, job_id, revision, start, end, enabled):
    """Never wait for lead. Reserve playback time before optional review."""
    from .playback_lead import seconds
    spent = 0.
    def available(cost=0., *, gap=False):
        nonlocal spent
        if not enabled or end <= start:
            return False
        lead = seconds(store,job_id,revision,time.time())
        # The shared renderer still needs time for the next scene. As the
        # lead grows, more checks fit. Recheck each time, including on seeks.
        # Small, isolated speech probes can start sooner than the more
        # expensive translation and synthesis retries. They still debit
        # the same budget and require a fresh, playing TV position.
        reserve = min(end-start, 20.) if gap else end-start
        if lead <= reserve or spent+cost > (lead-reserve)*.15:
            return False
        spent += cost
        return True
    return available


def gap_hold(store, job_id, revision, owner):
    """Why the basic missed-speech check may not run now (seek, stall), or None. Cancellation raises."""
    from .playback_lead import hold_reason
    def held():
        owner.check()
        return hold_reason(store,job_id,revision,time.time())
    return held


def caption_reserve(store, job_id, revision, now):
    """No extra translator work at startup, on stale heartbeats or near a stall."""
    import sqlite3
    requested = False
    try:
        for record in store.records('sessions'):
            session = record['payload']
            if (session.get('job_id') != job_id or not session.get('dub')
                    or session.get('job_revision') != revision):
                continue
            age = now - session['observed']
            if not 0 <= age <= 6:
                continue
            if (session.get('state') != 'playing'
                    or session['ready_through'] - session['position'] - age < 30):
                return False
            requested |= session.get('caption_request') in ('dub', 'dub_gaps')
    except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
        return False
    return requested


def _check_caption_failure(error):
    from .movie_faults import MovieCancelled, MovieResourceWait
    from .process import Cancelled
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if (isinstance(error, (Cancelled, MovieCancelled, MovieResourceWait, MemoryError))
                or getattr(error, 'fault_kind', None) in ('resource', 'cancelled')):
            raise error
        error = error.__cause__ or error.__context__


def translate_original_dialogue(rows, extra, cues, translate, report, *, batched=None):
    """Optional text is isolated from speech decisions, retries and failure handling."""
    if (not rows and batched is None) or not extra:
        return  # Do not cold-start a translator solely for display text.
    if batched is None:
        extra = extra[:3]
    try:
        if batched is None:
            by_id = {row['id']: dict(row) for row in rows}
            by_id.update({row['id']: dict(row) for row in extra})
            combined = [by_id[c['id']] for c in cues if c['id'] in by_id]
            russian.add_context(combined, cues)
            russian.add_neighbours(combined, cues)
            _units.add_dialogue_context(combined, cues)
        # A bare numeric transcript already displays in English. Never invent
        # an interjection, unit, time or currency around an isolated number.
        display = {r['id']: r['text'].strip() for r in extra
                   if re.fullmatch(r'[0-9]{1,12}[.!?]?', r['text'].strip())}
        extra = [r for r in extra if r['id'] not in display]
        if batched is not None:
            answers = [batched[r['id']] for r in extra]
        else:
            answers = translate([russian.request(by_id[r['id']]) for r in extra]) if extra else []
        if len(answers) != len(extra):
            raise ValueError('Incomplete optional translation batch')
        for row, answer in zip(extra, answers):
            if isinstance(answer, Exception):
                _check_caption_failure(answer)
                continue
            source = row['text']
            english = russian.spoken_marks(source, answer[0].strip(), row['language'])
            if (not english or translation_artifact_reason(english, source)
                    or (already_english(source, english) and any(c.isalpha() for c in source))
                    or (row['language'] in ('ru','rus') and
                        (russian.problem(source, english) or russian.says_more(source, english)))):
                continue
            if row['language'] in ('ru','rus'):
                from . import dialogue_review
                english = dialogue_review.repair_months(source, english)
            display[row['id']] = english
        if display:
            report['original_dialogue_english'] = display
    except Exception as error:
        _check_caption_failure(error)
        report['optional_caption_error'] = type(error).__name__


def live_dialogue_batch(rows, extra, cues, translate, report):
    """Batch short unvoiced replies alongside spoken lines, never synthesize them.

    Restore chronological context for both speakers. Return only the requested
    spoken answers, in their original order, including per-line failures.
    """
    by_id = {row['id']:row for row in rows}
    by_id.update({row['id']:row for row in extra})
    sequence = [by_id[c['id']] for c in cues if c['id'] in by_id]
    russian.add_context(sequence,cues)
    russian.add_neighbours(sequence,cues)
    _units.add_dialogue_context(sequence,cues)
    # Keep spoken lines first for scheduling, and use the same model request.
    batch = rows + extra
    requests = [russian.request(row) for row in batch]
    try:
        answers = list(translate(requests))
    except MovieContentFallback as error:
        if not extra:
            raise
        _check_caption_failure(error)
        report['optional_caption_error'] = error.fault_code
        answers = []
    if extra and len(answers) != len(batch):
        report.setdefault('optional_caption_error','incomplete_batch')
        extra = []
        batch = rows
        answers = list(translate(requests[:len(rows)])) if rows else []
    if len(answers)!=len(batch):
        raise MovieConfigurationError('translation_batch_mismatch','Incomplete dialogue translation batch')
    if extra:
        translate_original_dialogue(rows,extra,cues,None,report,
            batched={row['id']:value for row,value in zip(extra,answers[len(rows):])})
    return answers[:len(rows)]


def loses_spoken_meaning(english, shorter):
    """Timing must not turn a sentence into a fragment or delete a second command."""
    full,short=[re.findall(r"[a-z]+(?:'[a-z]+)?",line.lower().replace("’","'")) for line in (english,shorter)]
    if not full or not short:
        return True
    if (short == full[:len(short)] and len(short)<len(full)
            and full[len(short)] in ('and','then','but')):
        return True
    if len(short)<=3 and len(full)>=4 and set(short)<=set(full):
        if re.match(r"^(?:we|you|i|she|he|they)(?:'|$)",full[0]) and short[0]!=full[0]:
            return True
    if re.search(r'(?i)\b(?:besides|except|instead of|apart from|as well as|in addition to)\b',english):
        if full[-1] not in short:
            return True
    from . import dialogue_review
    return dialogue_review.broken_wording(english,shorter)


def keeps_the_line(source,english,shorter,language='ru'):
    """A shorter wording is used only when it is shorter, still asks what was asked and changes nothing critical."""
    # A budget can cause an otherwise fluent translation to discard an
    # entire reply or a name. Check the full English before accepting it.
    clauses=lambda s: len(re.findall(r'[.!?]+\s+(?=[A-Z])',s))
    if clauses(shorter)<clauses(english):return False
    if language in ('ru','rus'):
        from . import dialogue_review
        if loses_spoken_meaning(english,shorter) or dialogue_review.drops_setup(source,english,shorter):
            return False
    names=re.findall(r"(?<=[a-z,] )([A-Z][a-z]{2,})\b",english)
    if any(not re.search(r'\b'+name+r'\b',shorter,re.I) for name in names):return False
    return (0<english_word_count(shorter)<english_word_count(english) and not translation_artifact_reason(shorter,source)
            and ('?' not in english or '?' in shorter) and not rewording_changes(english,shorter)
            and (language not in ('ru','rus') or
                 (not russian.problem(source,shorter) and not russian.lost_detail(english,shorter))))


def shorter_russian(source,english,shorter):
    """The shorter wording of a Russian line with the months of its dates checked, or None when it loses part of the line."""
    from . import dialogue_review
    shorter=russian.spoken_marks(source,shorter)
    shorter=dialogue_review.repair_months(source,russian.short_question(source,english,shorter))
    return shorter if keeps_the_line(source,english,shorter) else None


def shorter_spoken_budget(english,seconds,window):
    """Use the actual actor's pace and allow room for a breath."""
    words=english_word_count(english)
    if words<3 or window<=0 or seconds<=0:return None
    return max(2,min(words-1,spoken_word_target(window),int(words*.95*window/seconds)))


def translation_retry_budget(seconds):
    """Word budget for translating a line again after a truncated or empty answer: its own duration at a brisk pace, with a
    little room, never fewer than 4 words."""
    return max(4,min(60,int(float(seconds)*CONCISE_WORDS_PER_SECOND)+2))


def translation_retry_row(row,answer,seconds):
    """The one retry of a line whose answer cannot be spoken. An answer left in Cyrillic, or spelled in Latin letters, is named
    in the request (russian.RETRY_NOTES): asked the same way again, the translator tends to repeat it."""
    question=row.get('language') in ('ru','rus') and '?' in row['text']
    reason=translation_artifact_reason(answer[0],row['text']) if isinstance(answer,tuple) else None
    return dict(russian.alone(row) if question else russian.request(row),max_words=translation_retry_budget(seconds),
                **({'retry_reason':reason} if reason in russian.RETRY_NOTES else {}))


# F13 length-aware translation, step A (before the first render). Measured on the 906 published takes of the reference
# film: a take lasts about TAKE_SECONDS_BASE + TAKE_SECONDS_PER_WORD x English words (median error 16 %). From the text alone
# only "far too short" can be told with useful precision (72 % at a predicted 70 % of the line); "too long" cannot
# (10-25 %), so that side is left to the measured step after the first take. The constants below were chosen on a model of
# those 906 takes: 141 lines asked, 119 end nearer their line, 10 further away.
TAKE_SECONDS_BASE=.55
TAKE_SECONDS_PER_WORD=.26
TIMED_MIN_SPAN_SECONDS=1.5      # shorter lines have nothing to gain and are the most fragile
TIMED_SHORT_RATIO=.70           # predicted take under this share of the line: the plain translation is too short
TIMED_LOW_RATIO=.85             # the range asked for: a predicted take of 85 % ...
TIMED_HIGH_RATIO=1.0            # ... to 100 % of the line (the slow-down closes the rest; never aim past the line)
TIMED_MAX_GROWTH=1.4            # never ask for more than 1.4 x the plain words on a prediction (the measured step may go to 1.6)
TIMED_MIN_EXTRA_WORDS=2
TIMED_OVERSHOOT_WORDS=2         # an answer more than this many words over the range is not used


def english_word_count(text):
    return _slot.count_words(text)


def predicted_take_seconds(words):
    """Seconds the cloned voice needs for `words` English words (the measured line TAKE_SECONDS_BASE + PER_WORD x words)."""
    return TAKE_SECONDS_BASE+TAKE_SECONDS_PER_WORD*max(0,int(words))


def timed_word_range(english,span):
    """(low, high): the word range to ask the translator for when the plain translation `english` is clearly too short for a
    line of `span` seconds; None when the line is under TIMED_MIN_SPAN_SECONDS, the translation is long enough, or the range
    would not add at least TIMED_MIN_EXTRA_WORDS words."""
    try:span=float(span)
    except (TypeError,ValueError):return None
    count=english_word_count(english)
    if not math.isfinite(span) or span<TIMED_MIN_SPAN_SECONDS or count<1:return None
    if predicted_take_seconds(count)>=TIMED_SHORT_RATIO*span:return None
    cap=min(60,math.ceil(count*TIMED_MAX_GROWTH))
    high=min(cap,int((TIMED_HIGH_RATIO*span-TAKE_SECONDS_BASE)/TAKE_SECONDS_PER_WORD))
    low=min(high,math.ceil((TIMED_LOW_RATIO*span-TAKE_SECONDS_BASE)/TAKE_SECONDS_PER_WORD))
    return (low,high) if low>=count+TIMED_MIN_EXTRA_WORDS else None


def timed_adoptable(plain,timed,high):
    """None when the timed wording may replace the plain one, else the reason it may not: it must be a different, longer
    wording and no more than TIMED_OVERSHOOT_WORDS words over the range."""
    before,after=english_word_count(plain),english_word_count(timed)
    if not str(timed or '').strip() or str(timed).strip()==str(plain).strip():return 'same_wording'
    if after<=before:return 'not_longer'
    if after>int(high)+TIMED_OVERSHOOT_WORDS:return 'too_long'
    return None


def concise_budget(english,window):
    """Words an English line may use to fit `window` seconds (about 2.6 words/s natural pace plus the tempo fit), or None when the
    line already fits that budget or the slot is unusable."""
    count=english_word_count(english)
    budget=int(window*CONCISE_WORDS_PER_SECOND)
    return budget if window>0 and 1<=budget<count else None


# Tail check (owner report 2026-10-20, "people are cut off mid sentence"): Vox sometimes stops early and never speaks the last
# word ('my cat.' for 'my captain.', 'down' missing), which is only 1 wrong word in 4-7 and passes READBACK_ORDINARY_ERROR.
# The last TAIL_WORDS intended words must therefore still be heard near the end of the readback.
TAIL_WORDS=2
TAIL_MIN_LETTERS=3             # shorter words ('my', 'me', 'to') are too easily lost or added by the recognizer
TAIL_MATCH_SIMILARITY=.6       # difflib ratio: a recognizer's spelling of a name ('Ophelia' for 'Ofelia') still matches
TAIL_SLACK_WORDS=2             # readback words examined at the end, beyond the number of tail words wanted
_TAIL_NUMBER_WORDS=frozenset(('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
                              'seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand '
                              'million').split())


def _tail_tokens(text):
    """Words of `text` (case, punctuation and apostrophes ignored: "Don't" -> "dont")."""
    return re.findall(r'[^\W_]+',str(text or '').casefold().replace("'",'').replace('’',''))


def _tail_similar(wanted,heard):
    """difflib ratio of two words, 0 when one is under half the length of the other (a fragment such as 'cat' of 'captain' is
    not the word: the ratio alone, .6, would accept it)."""
    import difflib
    if not wanted or not heard or 2*min(len(wanted),len(heard))<max(len(wanted),len(heard)):return 0.
    return difflib.SequenceMatcher(None,wanted,heard).ratio()


def _tail_compound(wanted,heard):
    """True when `heard` is `wanted` joined to at least 3 more letters ('under water' written 'underwater')."""
    return len(heard)>=len(wanted)+3 and (heard.startswith(wanted) or heard.endswith(wanted))


def missing_tail_words(intended,heard):
    """The words among the last TAIL_WORDS of `intended` (only those of >= TAIL_MIN_LETTERS letters) that cannot be found, at
    fuzzy ratio >= TAIL_MATCH_SIMILARITY, among the final words of `heard`; each heard word accounts for one intended word. A
    spelled-out number is satisfied by any numeral at the end of the readback. None when there is nothing to compare (no
    readback text or no intended text); [] when the tail was heard."""
    if intended is None or heard is None:return None
    wanted=_tail_tokens(intended)[-TAIL_WORDS:]
    if not wanted:return None
    tail=_tail_tokens(heard)[-(len(wanted)+TAIL_SLACK_WORDS):]
    numeral=any(any(ch.isdigit() for ch in word) for word in tail)
    free=list(tail)
    missing=[]
    for word in reversed(wanted):
        if sum(1 for ch in word if ch.isalpha())<TAIL_MIN_LETTERS:continue
        if numeral and word in _TAIL_NUMBER_WORDS:continue
        if any(_tail_compound(word,other) for other in free):continue      # inside a compound that may also hold the next word
        scores=[(_tail_similar(word,other),index) for index,other in enumerate(free)]
        best,index=max(scores,default=(0.,-1))
        if best>=TAIL_MATCH_SIMILARITY:free.pop(index)
        else:missing.append(word)
    return missing[::-1]


def fit_clear_fast_speech(path, receipt, *, text, span, window, lead, cfg, check, pitch_distance, ffmpeg, runner=None):
    """Use one verified, pitch-preserving stretch before spending another synthesis.

    The render window may include an optimistic early start. Use only time
    available from the real onset. Never stretch a take that was sped up.
    """
    words = english_word_count(text)
    seconds = float(receipt.get('seconds') or 0.)
    available = window - max(0., lead)
    if (words < 5 or not cfg.get('dubbed') or not cfg.get('enabled')
            or not 0 < seconds < words / 3.1 <= available
            or (receipt.get('fit') or {}).get('applied') or receipt.get('slot_fill')):
        return None
    target = min(available, max(span, min(span + LINE_FIT_TOLERANCE_SECONDS, words / 3.0)))
    plan = _slot.plan(seconds, target, available, words=words, cfg=cfg)
    if not plan['applied'] or seconds * plan['duration_factor'] < words / 3.1:
        return None
    # Preserve the ordinary second-seed comparison for uncertain pitch or
    # deviations large enough for choose_take to prefer a different voice.
    if pitch_distance is None:
        return None
    delta = pitch_distance(path)
    if delta is None or not 0 <= delta < 3:
        return None
    original = check(path, receipt)
    before = _slot.summarize(original, receipt, missing_tail_words)
    if not _slot.readback_accepted(before, READBACK_ORDINARY_ERROR) or before['tail_ok'] is not True:
        return None
    take = _slot.slot_fill_rendered_take(path, receipt, span_seconds=target, window=available,
        cfg=cfg, ffmpeg=ffmpeg, runner=runner, words=words,
        check=lambda p, r: original if p == path and r is receipt else check(p, r),
        ordinary_error=READBACK_ORDINARY_ERROR, tail_missing=missing_tail_words)
    result = take[1].get('slot_fill') or {}
    if not result.get('applied') or take[1]['seconds'] < words / 3.1:
        return None
    after = result['readback']['after']
    if after['tail_ok'] is not True or after['error'] > before['error'] or after['critical']:
        return None
    final_delta = pitch_distance(take[0])
    if final_delta is None or not 0 <= final_delta < 3:
        return None
    return take[0], dict(take[1], paced_before_retry=True, paced_pitch_delta_st=final_delta)


def voice_rescue_text(english):
    """The same words with only the closing punctuation changed, or None without words. The engine samples a different reading
    for it on an already approved seed; a question stays a question."""
    text=str(english or '').strip()
    body=text.rstrip('.!?…')
    end=text[len(body):]
    body=body.rstrip(' ,;:-–—')
    if not _tail_tokens(body):return None
    if '?' in end:return body+('...?' if end=='?' else '?')
    return body+('...' if end=='.' else '.')


def take_verdict(cue,path,receipt,*,read,voice_check=None,voice_first=False):
    """The check(path,receipt) verdict of choose_take. read() -> the readback entry of this take (the slow part). With
    voice_first a take with a voice fault is not read back: choose_take never publishes it, whatever its words."""
    problem=voice_check.issue(cue,path,receipt) if voice_check else None
    if problem and voice_first:
        return {'critical':True,'voice_issue':problem,'readback_skipped':True}
    entry=read()
    # 'readback' + 'intended' let choose_take check that the LAST words of the line were actually spoken (a take that stops early
    # passes the word-error gate at .25 when only one word is missing)
    return {'critical':bool(entry['critical_readback_issues'] or problem),'voice_issue':problem,
            'voice_unmeasured':bool(voice_check and not voice_check.measured(path,receipt)),
            'review_voicing':bool(voice_check and voice_check.review(cue,path,receipt)),
            'error':entry['readback_word_error'],
            'readback':entry['readback'],'intended':receipt.get('requested_text') or cue['english']}


def choose_take(path,receipt,window,*,render,fit,check=None,seeds=TAKE_RETRY_SEEDS,recoverable=lambda error:False,concise=None,line_span=None,concise_seeds=CONCISE_SEEDS,shorten_first=False,pitch_distance=None,repair_failed_voice=False,review_pitch=None,rescue_budget=None):
    """(path,receipt) is a take already passed through fit_rendered_take. It is accepted when it fits `window` and, if a
    `check(path,receipt) -> {'critical': bool, 'error': float}` (readback) is given, reads back with no critical change, an
    ordinary word error <= READBACK_ORDINARY_ERROR and, when the verdict also carries the readback transcript
    (`'readback'`: str) and the intended words are known (`'intended'`: str in the verdict, else the receipt's
    requested_text, else the shorter wording being rendered), its last intended words still heard at the end of that
    transcript (missing_tail_words); a verdict without 'readback' skips that tail check. Otherwise the same words are
    rendered on the next seed
    (render(seed) -> raw (path,receipt); fit(path,receipt) -> (path,receipt)) until one is accepted. When every attempt is too
    long for the slot and `concise() -> str | None` offers a shorter English wording of the same line, that wording is
    rendered the same way (render(seed,text)). With shorten_first, rushed takes try that wording before a seed retry; its receipt records the change in receipt['concise']. When nothing is
    accepted the best attempt is kept: no critical readback change and not unintelligible, then fitting the slot, then
    clear speech, then its last word heard, then a natural pace (tempo fit <= PREFERRED_FIT_FACTOR), then the LOWEST tempo
    factor. For tied fallback takes with a known line span, prefer lower word error then the closest ending.
    When the first take has a voice fault and no attempt is safe, rescue_budget(cost_seconds) -> bool may allow ONE more take
    of the same words (voice_rescue_text) on the first take's seed, judged like every other attempt. The same budget may allow
    seed 7 for an accepted take whose last sentence sounds cut short; that alone never rejects the accepted take. The new take
    must read back exactly, or as the very same words as the first with the last TAIL_WORDS words exact.
    A retry failing with an error `recoverable` accepts leaves the attempts so far; cancellation, resource
    waits and every other error propagate. A changed result records every attempt in receipt['seed_retry'] (seed, seconds,
    overrun, critical, error, factor, fast, accepted, plus text / tail_ok / tail_missing when they apply)."""
    if window<=0:return path,receipt
    readings={}      # seed -> (intended, readback), only to compare two takes
    def judge(seed,got,text=None):
        seconds=float(got[1].get('seconds') or 0)
        verdict=check(*got) if check is not None else {'critical':False,'error':0.}
        entry={'seed':seed,'seconds':round(seconds,3),'overrun':seconds>window+1e-6,
               'critical':bool(verdict.get('critical')),'error':round(float(verdict.get('error') or 0.),3)}
        if verdict.get('voice_issue'):
            entry['voice_issue']=verdict['voice_issue']
            entry['critical']=True
        if verdict.get('readback_skipped'):
            entry['readback_skipped']=True      # 'error' was not measured
        if repair_failed_voice and (got[1].get('pitch_burst') or verdict.get('review_voicing')):
            entry['pitch_burst']=True
        if verdict.get('voice_unmeasured'):
            entry['voice_unmeasured']=True
        factor=float((got[1].get('fit') or {}).get('factor') or 1.)
        entry['factor']=round(factor,3)
        entry['fast']=window_fit_factor(got[1],window)>PREFERRED_FIT_FACTOR      # F03: the window's demand, not the line-end fit
        if text is not None:entry['text']=text
        intended=verdict.get('intended') or got[1].get('requested_text') or text
        readings[seed]=intended,verdict.get('readback')
        if repair_failed_voice and intended and verdict.get('readback') and entry['error']>0:
            requested,heard=_tail_tokens(intended),_tail_tokens(verdict['readback'])
            if (0<len(heard)<len(requested) and not any(w.isdigit() for w in heard)
                    and all(w in requested for w in heard)):
                entry['possible_omission']=True
        if shorten_first:
            words=english_word_count(intended)
            if words>=5 and 0<seconds and words>3.1*min(seconds,window):entry['fast']=True
        missing=missing_tail_words(intended,verdict.get('readback')) if check is not None else None
        if review_pitch and intended and verdict.get('readback'):
            entry['exact_words'] = word_error(intended,verdict['readback']) == 0
        if missing is not None:
            entry['tail_ok']=not missing
            if missing:entry['tail_missing']=missing
        # A shorter take needs positive evidence of its ending, even when
        # the ordinary fallback ranking would favor its shorter duration.
        if repair_failed_voice and text is not None and entry.get('tail_ok') is not True:
            entry['shortening_unverified']=True
        entry['accepted']=(not entry['overrun'] and not entry['critical'] and entry['error']<=READBACK_ORDINARY_ERROR
                           and not entry['fast'] and entry.get('tail_ok',True) and not entry.get('shortening_unverified'))
        return entry
    primary=receipt.get('requested_seed',42)
    attempts=[(judge(primary,(path,receipt)),(path,receipt),None)]
    def attempt(seed,text=None,varied=None):
        spoken=text if varied is None else varied
        try:got=fit(*(render(seed) if spoken is None else render(seed,spoken)))
        except Exception as error:
            if not recoverable(error):raise
            attempts.append(({'seed':seed,'error':type(error).__name__,'accepted':False,'unusable':True,
                              **({'text':text} if text is not None else {}),
                              **({'voice_rescue':varied} if varied is not None else {})},None,text))
            return False
        if varied is not None:
            # Same words: the line keeps its own text, as on a seed retry, and
            # the receipt records the punctuation that was rendered.
            kept={key:receipt['requested_text'] for key in ('requested_text','text') if got[1].get(key)==varied}
            got=got[0],dict(got[1],**kept,voice_rescue={'text':varied})
        judged=judge(seed,got,text)
        if varied is not None:judged['voice_rescue']=varied
        if initial.get('voice_issue') and (judged.get('voice_unmeasured') or judged.get('tail_ok') is not True):
            judged['accepted']=False
        attempts.append((judged,got,text))
        return attempts[-1][0]['accepted']
    def try_shorter():
        shorter=concise()
        if isinstance(shorter,str) and shorter.strip() and shorter.strip()!=str(receipt.get('requested_text') or '').strip():
            original=receipt.get('requested_text') or receipt.get('text')
            if (shorten_first or repair_failed_voice) and original and loses_spoken_meaning(original,shorter):
                return
            for seed in concise_seeds:
                if (attempt(seed,shorter.strip()) and not attempts[-1][0].get('pitch_burst')
                        and not attempts[-1][0].get('possible_omission')):break
                if clear_but_word_limited(attempts[-1][0],shorter):break
    def clear_but_word_limited(entry,text):
        # A second seed cannot get this many words below the rate limit even
        # using the entire window. Only skip it for an exact readback at
        # a tempo that already meets our preferred limit.
        if not shorten_first or not text:return False
        words=english_word_count(text)
        return (words>=5 and words>3.1*window and
                entry.get('tail_ok') is True and not entry['overrun'] and
                not entry['critical'] and entry['error']==0 and entry['factor']<=PREFERRED_FIT_FACTOR)
    initial=attempts[0][0]
    tried_shorter=shorten_first and concise is not None and (initial['fast'] or initial['overrun'])
    if tried_shorter:try_shorter()
    for seed in seeds:
        if seed==primary:continue
        if (attempts[-1][0]['accepted'] and not attempts[-1][0].get('pitch_burst')
                and not attempts[-1][0].get('possible_omission')):break
        if clear_but_word_limited(initial,receipt.get('requested_text')):break
        attempt(seed)
    # The recognizer can complete a chopped last sentence from context. When
    # its sound is too short, spend spare lead on the approved alternate. The
    # first take stays accepted unless that one is provably complete.
    completed=False
    if (rescue_budget and len(attempts)==1 and initial['accepted'] and initial.get('tail_ok') is True
            and primary != 7 and 7 in seeds):
        from .voice_integrity import short_ending_file
        spoken=receipt.get('requested_text') or receipt.get('text')
        if short_ending_file(path,spoken):
            initial['short_ending']=True
            if rescue_budget(max(.75,window*.4)):
                attempt(7)
                alternate,got,_=attempts[-1]
                def off_register(audio):
                    delta=pitch_distance(audio) if pitch_distance else None
                    return delta if delta is not None and delta>=3 else 0.
                def same_words():
                    (asked,first),(_,second)=readings[primary],readings[7]
                    first,second=_tail_tokens(first),_tail_tokens(second)
                    return bool(second) and first==second and second[-TAIL_WORDS:]==_tail_tokens(asked)[-TAIL_WORDS:]
                # A name can be misspelled in every readback. The very same
                # words, with an exact ending, are no worse than the first take.
                if alternate['accepted'] and alternate['error']!=0:
                    alternate['same_readback']=alternate['error']<=initial['error'] and same_words()
                completed=(alternate['accepted'] and alternate.get('tail_ok') is True
                           and not alternate.get('voice_unmeasured')
                           and (alternate['error']==0 or alternate['same_readback'])
                           and not alternate.get('pitch_burst') and not alternate.get('possible_omission')
                           and alternate['factor']<=max(PREFERRED_FIT_FACTOR,initial['factor']+.02)
                           and short_ending_file(got[0],spoken) is False
                           and off_register(got[0])<=off_register(path))
                if not completed and (alternate.get('voice_unmeasured') or alternate['error']!=0):
                    # Not for its pitch either, in the comparison below.
                    alternate.update(accepted=False,pitch_review_rejected=True)
    # With a confirmed playable lead, also check an otherwise accepted but
    # off-register line. Use the same actor, text and approved alternate. The
    # ordinary winner stays first until the stricter pitch comparison below.
    if (len(attempts)==1 and initial['accepted'] and initial.get('tail_ok') is True
            and not initial.get('voice_unmeasured') and pitch_distance and review_pitch and review_pitch(0.)):
        delta=pitch_distance(path)
        if delta is not None and 3 <= delta <= 9 and primary != 7 and 7 in seeds and review_pitch(max(.75,window*.4)):
            attempt(7)
            alternate=attempts[-1][0]
            if alternate.get('voice_unmeasured') or not alternate.get('exact_words'):
                # No optional pitch improvement can displace words.
                alternate.update(accepted=False,pitch_review_rejected=True)
    usable=[attempts[-1]] if completed else [item for item in attempts if item[1] is not None]
    # A bad reading can survive both approved seeds even at a normal
    # speaking rate. Try a different faithful wording on the same actor.
    def safe_voice(entry):
        return (not entry['critical'] and not entry['overrun'] and not entry.get('voice_unmeasured')
                and entry['error']<=READBACK_ORDINARY_ERROR and entry.get('tail_ok') is True)
    # A retry can fix the voice yet misread words. In that case use the
    # same actor with another faithful rendering before giving up the line.
    def clean_repair(entry):
        return safe_voice(entry) and not entry.get('pitch_burst') and not entry.get('possible_omission')
    exhausted = repair_failed_voice and (
        (initial.get('voice_issue') and not any(clean_repair(item[0]) for item in usable))
        or all(item[0]['critical'] or item[0].get('tail_ok') is False
               or item[0]['error'] >= UNINTELLIGIBLE_ERROR for item in usable))
    if not tried_shorter and concise is not None and (exhausted or all(item[0]['overrun'] for item in usable)):
        try_shorter()
        usable=[item for item in attempts if item[1] is not None]
    usable=[item for item in usable if not item[0].get('shortening_unverified')]
    # Last step before the original voice: one more reading by the same actor.
    # Useless when no take fits the slot, and only with spare playback lead
    # (asked last, because asking reserves it).
    if (rescue_budget and initial.get('voice_issue') and not any(safe_voice(item[0]) for item in usable)
            and any(not item[0]['overrun'] for item in usable)):
        varied=voice_rescue_text(receipt.get('requested_text'))
        if varied and rescue_budget(max(.75,window*.4)):
            attempt(primary,varied=varied)
            if attempts[-1][1] is not None:usable.append(attempts[-1])
    accepted=[item for item in usable if item[0]['accepted']]
    target=min(window,line_span) if line_span is not None and 0<line_span<math.inf else None
    # A clean-sounding retry is no substitute if words went missing. Never
    # trade a voice fault for a failed readback, even in the fallback ranking.
    if initial.get('voice_issue'):
        # Deliberately require a positive tail check to replace a failed
        # primary. Missing readback evidence does not establish completeness.
        clear=[item for item in usable if safe_voice(item[0])]
        if clear:
            # Do not demote a usable reading to silence when every alternate
            # is imperfect. Prefer a clean, complete reading if it exists.
            strong=[item for item in clear if clean_repair(item[0]) and item[0]['accepted']]
            if strong:clear=strong
            usable=clear
            accepted=[item for item in clear if item[0]['accepted']]
        else:
            return path,dict(receipt,voice_retry_unsafe=True,seed_retry={
                'window':round(window,3),'chosen_seed':primary,'accepted':False,
                'attempts':[item[0] for item in attempts]})
    else:
        # An unusable alternate cannot disqualify a healthy primary.
        usable=[item for item in usable if not item[0].get('voice_issue')]
    best=accepted[0] if accepted else min(usable,key=lambda item:(item[0]['critical'] or item[0]['error']>=UNINTELLIGIBLE_ERROR,
        item[0]['overrun'],item[0]['error']>READBACK_ORDINARY_ERROR,item[0].get('tail_ok') is False,item[0]['fast'],
        item[0]['factor'],item[0]['error'] if target else 0,
        abs(item[0]['seconds']-target) if target else 0,item[0]['seconds']))
    if best[0].get('possible_omission'):
        complete=[item for item in usable if item[2]==best[2] and safe_voice(item[0])
                  and not item[0].get('pitch_burst') and not item[0]['error']
                  and item[0]['fast']<=best[0]['fast'] and item[0]['factor']<=best[0]['factor']+.02]
        if complete:
            best=complete[0]
    # A short high-register excursion can be expressive. Prefer a proven
    # cleaner take of the same words, but never sacrifice a word for pitch.
    if best[0].get('pitch_burst') and not best[0]['critical']:
        alternatives=[item for item in usable if item[2]==best[2] and not item[0].get('pitch_burst')
                      and safe_voice(item[0]) and item[0]['fast']<=best[0]['fast']
                      and not item[0].get('possible_omission')
                      and not item[0].get('voice_unmeasured') and item[0].get('tail_ok') is True
                      and item[0]['error']<=best[0]['error'] and item[0]['factor']<=best[0]['factor']+.02]
        if alternatives:
            best=alternatives[0]
    if len(attempts)==1:return best[1]
    # A retry already exists. Prefer a materially closer pitch for the same
    # words only if readback, tempo demand and the timing gate do not regress.
    if pitch_distance and not best[0]['critical'] and not best[0]['overrun']:
        def comparable_timing(entry):
            if entry['factor']<=best[0]['factor']+.02:
                return True
            # A small line-end fit can cost more than .02 even when the
            # unmodified take fits the window. Allow the preferred range
            # only for clear speech with a comparable ending.
            return (target is not None and entry['error']<=READBACK_ORDINARY_ERROR
                    and entry['factor']<=PREFERRED_FIT_FACTOR
                    and abs(entry['seconds']-target)<=abs(best[0]['seconds']-target)+LINE_FIT_TOLERANCE_SECONDS)
        peers=[item for item in usable if item[2]==best[2] and not item[0]['critical']
               and not item[0].get('pitch_review_rejected')
               and not item[0].get('pitch_burst')
               and not item[0]['overrun'] and item[0]['error']<=best[0]['error']
               and item[0].get('tail_ok') is True and item[0]['fast']<=best[0]['fast']
               and comparable_timing(item[0])]
        if len(peers)>1 and not best[0].get('pitch_burst') and best[0].get('tail_ok') is True:
            for entry,take,_ in peers:
                entry['pitch_delta_st']=pitch_distance(take[0])
            current=best[0].get('pitch_delta_st')
            if current is not None and 3<=current<=9:
                closer=[item for item in peers if item[0]['pitch_delta_st'] is not None
                        and item[0]['pitch_delta_st']<=current-1.5]
                if closer:best=min(closer,key=lambda item:item[0]['pitch_delta_st'])
    chosen=dict(best[1][1],seed_retry={'window':round(window,3),'chosen_seed':best[0]['seed'],'accepted':best[0]['accepted'],
                                     'attempts':[item[0] for item in attempts]})
    if best[2] is not None:chosen['concise']={'text':best[2],'requested':receipt.get('requested_text')}
    return best[1][0],chosen


def adopt_spoken_text(cue,receipt):
    """A take of a shortened wording becomes the cue's English (so the readback and the ledger compare the words that were
    spoken), as adopt_fitted_text does for the Vox duration fit. Reused takes carry the same record."""
    concise,basis=receipt.get('concise'),'concise-retranslation'
    if not isinstance(concise,dict):concise,basis=receipt.get('fuller'),'fuller-retranslation'      # actor_beta.fuller_retranslation (slot_fill.py)
    if isinstance(concise,dict) and concise.get('text') and concise['text']!=cue.get('english'):
        cue.setdefault('english_requested',cue.get('english'))
        cue['english']=concise['text'];cue['english_basis']=basis


# protect_dialogue_mix fades edits over 10 ms outside each protected span.
PROTECTION_TRANSITION_SECONDS=.01
# Same guard schedule_lines keeps between generated lines.
PROTECTION_SCHEDULE_GAP_SECONDS=.04

# beta.5 ASR regression fix (actor_beta only; every legacy path is unchanged).
BETA5_ASR_FIX_VERSION='beta5-asr-gain-fix-v4'
# The two v3 helper modules are bound to this file: config.engine_fingerprint hashes actor_pipeline.py but not
# them, so their reviewed sha256 values live here and a drifted helper fails closed (caption_targets only).
OWNERSHIP_MODULE_SHA256={'beta_dialogue_ownership.py':'f88ea64c278c06fc35ef8a52c676847eccad2bb04e409cb8307092e2e53cd4d5','beta_line_ledger.py':'c89081ade561b743ff61079ee3d2c1f08aa755b1c49eff4ad1a3c0050114c2a0'}
# A window whose line-ledger commit lost a race re-renders from a fresh snapshot at most this often.
LINE_COMMIT_ATTEMPTS=3
# v3 published == heard: before commit, every new or reused take must be audible in the RENDERED mix inside this
# window's render range. Measured on (rendered mix - the same mix without generated speech): per 20 ms block of the
# take's in-window placement, the take's own component (projection onto the expected placed take) must keep at least
# -6 dB of the expected level and exceed -60 dBFS, in >= 90% of the blocks where the take itself is above -60 dBFS.
AUDIBLE_BLOCK_SECONDS=.02
AUDIBLE_FLOOR_DBFS=-60.
AUDIBLE_MAX_LOSS_DB=6.
AUDIBLE_MIN_BLOCK_FRACTION=.9
# ... AND it must be heard over the rest of the rendered mix (W2 P3-3: not attenuated is not the same as audible). In
# the take's voiced blocks (within 20 dB of its loudest block) the take component must be no more than 6 dB below
# everything else in the output at that moment (mix minus the take), in >= 80% of them.
AUDIBLE_VOICED_RANGE_DB=20.
AUDIBLE_MIN_TAKE_TO_REST_DB=-6.
AUDIBLE_MIN_VOICED_FRACTION=.8
AUDIBLE_POLICY='rendered-take-projection-v2'
# A take that starts a few milliseconds before the window ends has a sliver of itself in this window; judged on that sliver it was
# boosted by up to 24 dB and carried into the next window at that gain (chunk 205 of the 2026-10-20 run, +18 LU). The window that
# holds the rest of the take judges it.
AUDIBLE_MIN_IN_WINDOW_SECONDS=.5
# Owner decision 2026-10-19: a take masked by loud music or effects, or so quiet that it sits below the audibility floor (a
# whisper the original mix barely carries), is raised, not dropped. Each re-render lifts it by this step until it is heard over
# the rest of the mix, never beyond the cap (a take attenuated by the mix itself is still dropped).
# Dialogue starts one step above the matched source level. Count that step against
# the same 4 dB ceiling when the audibility check requests a further lift.
DUB_DIALOGUE_LIFT_DB=2.
AUDIBLE_BOOST_STEP_DB=2.
AUDIBLE_BOOST_MAX_DB=4.   # owner rule 2026-10-21: never more than 4 dB louder than the original line (a take that would need more keeps the original audio instead); was 12
AUDIBLE_BOOST_REASONS=frozenset({'take masked by the rest of the rendered mix','take is silent inside the render range'})
# The no-speech bed for that measurement comes out of the window's own mix (protect_dialogue_mix bed_out, F08): one mix per
# attempt. _bed_mix stays bound for tools and tests that still call it; the pipeline no longer does.
_bed_mix=protect_dialogue_mix
# plan_dialogue caption-edge split (caption_targets only): a real pause of at
# least this length that contains a caption start or end starts a new cue.
CAPTION_EDGE_PAUSE_SECONDS=.25
LINE_REFERENCE_VERSION='line-own-reference-v1'
BANK_REFERENCE_MIN_SECONDS=3.0
VOICE_POLICY_VERSION='own-line-every-cue-v1'


def line_voice_config(config):
    """Use the existing caption_targets switch for this lane without changing owner configuration.

    Callers still use the original switch for cross-window ownership and line ledgers.
    This view selects per-cue caption wording and the stable per-cue admission gate.
    """
    if _beta.beta_settings(config) is None:return config
    view=_beta.ConfigView(config)
    view.data=view
    view['actor_beta']={**view['actor_beta'],'caption_targets':False}
    return view
# relay.first_pass.processing_stereo (selected by source layout; the label is
# relay.first_pass_key.TRANSFORMS[layout]) gives a centre-panned source this
# coefficient in mean(L,R): mono m -> [m/sqrt2]*2; stereo phantom centre
# L=R=c -> identity; 5.1/5.1(side) FC -> 2**-.5*C/(1+2**.5) in both L and R
# (ITU, no LFE). The candidate tests re-derive every value through processing_stereo.
FIRST_PASS_CENTRE_COEFFICIENT={'mono':2**-.5,'stereo':1.0,'5.1':2**-.5/(1+2**.5),'5.1(side)':2**-.5/(1+2**.5)}


def first_pass_centre_gain(source_layout):
    """Gain returning centre-channel dialogue in mean(L,R) of the first-pass
    processing stereo to unity. An unknown source layout fails closed."""
    coefficient=FIRST_PASS_CENTRE_COEFFICIENT.get(source_layout)
    if coefficient is None:
        raise ValueError('No centre-gain derivation for first-pass source layout %r'%(source_layout,))
    return 1/coefficient


def ownership_modules_verified():
    """caption_targets: the two v3 helper modules must be the reviewed bytes bound in OWNERSHIP_MODULE_SHA256."""
    for module in (_own,_lines):
        name=Path(module.__file__).name
        if file_hash(Path(module.__file__))!=OWNERSHIP_MODULE_SHA256.get(name):
            raise ValueError('%s does not match the version bound to actor_pipeline.py'%name)
    return True


# Channel-aware ASR input (first pass only). The mid (L+R)/2 is used only when
# the window's channels are in phase and the mid keeps the stronger channel's
# energy; otherwise the strongest single channel (the beta.5 selection, which
# never cancels phase-opposed dialogue). Thresholds are on the 48 kHz raw vocals.
ASR_INPUT_POLICY='channel-aware-centre-gain-v1'
ASR_MID_MIN_CORRELATION=.4       # window L/R correlation below this: single channel
ASR_MID_MAX_DEFICIT_DB=-3.       # window mid energy this far below the stronger channel: single channel
ASR_BLOCK_SECONDS=.5             # local check: any active block whose mid loses
ASR_BLOCK_CANCEL_DB=-9.          # more than 9 dB against its stronger channel
ASR_BLOCK_ACTIVE_RANGE_DB=30.    # active = within 30 dB of the loudest block
ASR_BLOCK_FLOOR_DBFS=-60.        # and above -60 dBFS (stronger channel, before gain)
# Limiter at the 16 kHz analysis signal: identity up to the knee, then a tanh
# knee bounded by the ceiling (one PCM_16 step below full scale).
ASR_LIMITER_KNEE=.9
ASR_LIMITER_CEILING=32767/32768
# A mid that cancels completely is reported at this finite floor (strict JSON receipts).
ASR_DEFICIT_FLOOR_DB=-300.
# Level of a one-sided source in the mid: (s+0)/2 keeps a quarter of the energy, 20*log10(1/2) = -6.02 dB. Any
# block whose mid is lower than that has negatively correlated channels (cancellation); ASR_BLOCK_CANCEL_DB only
# fires there. One-sided lines inside an in-phase window stay on the mid at -6.02 dB (+4.65 dB after the centre
# gain) on purpose: switching the whole window to one channel would drop a line on the other side completely.
ASR_ONE_SIDED_MID_DB=-6.020599913279624


def _energy_db(value):
    import math
    return 10*math.log10(value) if value>0 else None


def _deficit_db(mid,strong):
    import math
    return max(ASR_DEFICIT_FLOOR_DB,10*math.log10(mid/strong)) if mid>0 else ASR_DEFICIT_FLOOR_DB


def asr_channel_metrics(data,rate):
    """L/R correlation, per-channel and mid energy, and the worst active block."""
    import numpy as np
    left,right=data[:,0],data[:,1]
    el,er=float(np.mean(left*left)) if len(left) else 0.,float(np.mean(right*right)) if len(right) else 0.
    mid=(left+right)*.5
    em=float(np.mean(mid*mid)) if len(mid) else 0.
    strong=max(el,er)
    correlation=float(np.sum(left*right)/np.sqrt(np.sum(left*left)*np.sum(right*right))) if el>0 and er>0 else 0.
    step=max(1,int(round(ASR_BLOCK_SECONDS*rate)));blocks=[]
    for start in range(0,len(left),step):
        l,r=left[start:start+step],right[start:start+step]
        a,b=float(np.mean(l*l)),float(np.mean(r*r));m=float(np.mean(((l+r)*.5)**2))
        blocks.append((start/rate,a,b,m))
    loudest=max([max(a,b) for _,a,b,_ in blocks],default=0.)
    active=[(t,a,b,m) for t,a,b,m in blocks if loudest>0 and max(a,b)>0 and
            10*np.log10(max(a,b)/loudest)>=-ASR_BLOCK_ACTIVE_RANGE_DB and 10*np.log10(max(a,b))>=ASR_BLOCK_FLOOR_DBFS]
    worst=None
    for t,a,b,m in active:
        deficit=_deficit_db(m,max(a,b))
        if worst is None or deficit<worst['mid_deficit_db']:
            worst={'offset_seconds':t,'mid_deficit_db':float(deficit),'stronger_dbfs':float(10*np.log10(max(a,b)))}
    return {'correlation':correlation,'left_db':_energy_db(el),'right_db':_energy_db(er),'mid_db':_energy_db(em),
            'mid_deficit_db':_deficit_db(em,strong) if strong>0 else None,
            'stronger_channel':0 if el>=er else 1,'silent':strong<=0,'blocks':len(blocks),'active_blocks':len(active),
            'worst_active_block':worst}


def asr_channel_choice(metrics):
    """('mid'|'channel', reason) from asr_channel_metrics."""
    if metrics['silent']:return 'mid','silent window (nothing to cancel)'
    if metrics['correlation']<ASR_MID_MIN_CORRELATION:return 'channel','L/R correlation %.3f below %.2f'%(metrics['correlation'],ASR_MID_MIN_CORRELATION)
    if metrics['mid_deficit_db']<ASR_MID_MAX_DEFICIT_DB:return 'channel','mid %.2f dB below the stronger channel'%metrics['mid_deficit_db']
    worst=metrics['worst_active_block']
    if worst and worst['mid_deficit_db']<ASR_BLOCK_CANCEL_DB:
        return 'channel','active block at +%.1f s loses %.2f dB in the mid'%(worst['offset_seconds'],worst['mid_deficit_db'])
    return 'mid','in phase (correlation %.3f, mid %.2f dB)'%(metrics['correlation'],metrics['mid_deficit_db'])


def asr_soft_limit(signal):
    """Identity up to ASR_LIMITER_KNEE; above it a tanh knee bounded by ASR_LIMITER_CEILING."""
    import numpy as np
    out=np.array(signal,dtype=np.float64,copy=True)
    magnitude=np.abs(out);over=magnitude>ASR_LIMITER_KNEE
    room=ASR_LIMITER_CEILING-ASR_LIMITER_KNEE
    out[over]=np.sign(out[over])*(ASR_LIMITER_KNEE+room*np.tanh((magnitude[over]-ASR_LIMITER_KNEE)/room))
    return out,int(np.count_nonzero(over)),float(magnitude.max()) if len(magnitude) else 0.


ASR_LOCAL_GAIN_VERSION='asr-local-gain-v1'


def asr_local_gain(signal,rate=16000,*,target_db=-23.0,gate_db=-58.0,max_gain_db=30.0):
    """Owner design: quiet dialogue is amplified so the recognizer can hear it (analysis input only; the mix, references and
    dub level never use this). A slow, smoothed gain per quarter-second raises each speech-bearing stretch toward target_db
    RMS by at most max_gain_db and never lowers anything; stretches below gate_db (silence, noise floor) are not boosted.
    Returns (float64 signal of the same length, receipt)."""
    import numpy as np
    x=np.asarray(signal,dtype=np.float64)
    hop=int(rate)//4
    empty={'version':ASR_LOCAL_GAIN_VERSION,'applied':False,'target_db':target_db,'gate_db':gate_db,'max_gain_db':max_gain_db,
           'mean_gain_db':0.0,'max_applied_db':0.0,'boosted_seconds':0.0}
    if x.ndim!=1 or len(x)<2*hop or not np.isfinite(x).all():return x,empty
    count=len(x)//hop+1
    level=np.full(count,-120.0)
    for index in range(count):
        window=x[index*hop:(index+2)*hop]
        if len(window):level[index]=20*np.log10(float(np.sqrt(np.mean(window**2)))+1e-9)
    active=level>gate_db
    if not active.any():return x,empty
    positions=np.arange(count)
    wanted=np.clip(target_db-level,0.0,max_gain_db)
    wanted=np.interp(positions,positions[active],wanted[active])      # inactive frames inherit the nearest speech frame's gain
    wanted=np.convolve(np.pad(wanted,2,mode='edge'),np.ones(5)/5,mode='valid')[:count]
    per_sample=10.0**(np.interp(np.arange(len(x))/hop,positions,wanted)/20.0)
    # Silence between speech must stay silence: fade the inherited gain out below the gate (no pumped noise floor).
    quiet=np.interp(np.arange(len(x))/hop,positions,(level<=gate_db).astype(float))
    per_sample=1.0+(per_sample-1.0)*(1.0-quiet)
    boosted=wanted>0.5
    return x*per_sample,{'version':ASR_LOCAL_GAIN_VERSION,'applied':True,'target_db':target_db,'gate_db':gate_db,
        'max_gain_db':max_gain_db,'mean_gain_db':float(np.mean(wanted[active])),'max_applied_db':float(np.max(wanted)),
        'boosted_seconds':float(np.count_nonzero(boosted&active))*hop/rate}


def asr_local_gain_enabled(config):
    """actor_beta.asr_local_gain (default on): amplify quiet dialogue for the recognizer."""
    return (_beta.beta_settings(config) or {}).get('asr_local_gain',True) is not False


def first_pass_recognition(raw_vocals,source_layout,transform,rate=48000,*,local_gain=False):
    """16 kHz ASR/speaker analysis input from the first-pass vocals stem.

    Channel-aware: the gain-corrected mid for in-phase windows, else the
    strongest single channel (asr_channel_choice). Both carry the centre
    compensation of the processing downmix (the centre coefficient is the same
    in L, R and the mid), then the soft limiter at 16 kHz. Only analysis
    changes: mix, references and pan still use raw_vocals.
    """
    import math
    import numpy as np
    from scipy.signal import resample_poly
    data=np.asarray(raw_vocals,dtype=np.float64)
    if data.ndim!=2 or data.shape[1]!=2:raise ValueError('First-pass vocals must be stereo')
    # Analysis only: a non-finite sample becomes silence (counted) so metrics, ASR input and receipt stay finite.
    finite=np.isfinite(data);nonfinite=int(data.size-np.count_nonzero(finite))
    if nonfinite:data=np.where(finite,data,0.)
    gain=first_pass_centre_gain(source_layout)
    metrics=asr_channel_metrics(data,rate)
    choice,reason=asr_channel_choice(metrics)
    if choice=='mid':
        recognition=resample_poly((data[:,0]+data[:,1])*(.5*gain),1,3);mix='(L+R)/2 of first-pass raw_vocals'
    else:
        channel=metrics['stronger_channel']
        recognition=resample_poly(data[:,channel]*gain,1,3);mix='strongest single channel %s of first-pass raw_vocals'%'LR'[channel]
    gain_receipt=None
    if local_gain:recognition,gain_receipt=asr_local_gain(recognition,16000)
    recognition,limited,peak=asr_soft_limit(recognition)
    return recognition.astype('float32'),{'version':BETA5_ASR_FIX_VERSION,'policy':ASR_INPUT_POLICY,'choice':choice,'local_gain':gain_receipt,
        'reason':reason,'mix':mix,'metrics':metrics,'thresholds':{'min_correlation':ASR_MID_MIN_CORRELATION,
        'max_mid_deficit_db':ASR_MID_MAX_DEFICIT_DB,'block_seconds':ASR_BLOCK_SECONDS,'block_cancel_db':ASR_BLOCK_CANCEL_DB,
        'block_active_range_db':ASR_BLOCK_ACTIVE_RANGE_DB,'block_floor_dbfs':ASR_BLOCK_FLOOR_DBFS},
        'source_layout':source_layout,'transform':transform,'centre_gain':gain,'centre_gain_db':20*math.log10(gain),
        'limiter':'identity to %.2f, tanh knee to %.6f, at 16 kHz'%(ASR_LIMITER_KNEE,ASR_LIMITER_CEILING),'limited_samples':limited,
        'peak_before_limiter':peak,'clipped_samples':0,'nonfinite_samples':nonfinite,'samples':int(len(recognition)),
        'one_sided_mid_db':ASR_ONE_SIDED_MID_DB}


def keep_caption_issue(caption,render_start,render_end,*,speech_regions=None,by_speech_start=False):
    """Legacy: a caption issue counts in every window its caption overlaps.
    by_speech_start (caption_targets): only the window holding the caption's
    speech start, the same speech-start rule that owns every cue
    (beta_dialogue_ownership.keep_caption_issue)."""
    if by_speech_start:return _own.keep_caption_issue(caption,speech_regions,render_start,render_end)
    return caption['end']>render_start and caption['start']<render_end


def classify_original_audio(all_cues,speech_regions,issues,*,origin,end,render_start,render_end,canonical=()):
    """Plan kept-original exceptions over every source cue and every issue.

    ``issues`` is the complete cumulative issue list and is extended in place
    with cue-scoped blockers for a keep that this window cannot own safely:
    its protected span plus transition must lie inside the render range (the
    only output this window publishes), and it must not coincide with a
    canonical generated take already committed by another window. Such a cue
    is then not kept, so its original issues remain blockers.
    """
    while True:
        policy=plan_original_audio(all_cues,speech_regions,issues,origin=origin,end=end)
        blockers=[]
        for row in policy['protected_intervals']:
            begin,stop=row['start']-PROTECTION_TRANSITION_SECONDS,row['end']+PROTECTION_TRANSITION_SECONDS
            if begin<render_start or stop>render_end:
                blockers.append({'kind':'kept_original_crosses_render_range','cue':row['cue'],
                                 'start':row['start'],'end':row['end'],
                                 'render_start':render_start,'render_end':render_end})
                continue
            for item in canonical:
                left=min(item['start'],item['replacement_start'],item['source_start'])
                right=max(item['end'],item['replacement_end'],item['source_end'])
                if min(stop,right)>max(begin,left):
                    blockers.append({'kind':'kept_original_conflicts_with_canonical_take','cue':row['cue'],
                                     'canonical_id':item['id'],'start':row['start'],'end':row['end']})
                    break
        if not blockers:return policy
        issues.extend(blockers)


def ownership_accounted(report,all_cues):
    """v2 (caption_targets): source cues in the render range that another window owns.

    The policy validator requires every render-range source cue to be
    synthesized or explicitly kept. With ownership, a non-owned cue is instead
    accounted by a boundary item of this window (protected original or the
    owner's published take, decided per span); it is presented to the
    validator as accounted, never synthesized. Without ownership: [].
    """
    ownership=(report or {}).get('beta_dialogue_ownership')
    if ownership is None:return []
    render_start,render_end=report['render_start'],report['render_end']
    listed={ident for item in ownership['items'] for ident in item['cue_ids']}
    accounted=[]
    for cue in all_cues or ():
        row=ownership['cues'].get(cue['id'])
        if row is None:raise ValueError('A source cue has no dialogue-ownership decision')
        if row['owned'] or not (cue['end']>render_start and cue['start']<render_end):continue
        if cue['id'] not in listed:raise ValueError('A non-owned render-range cue is not accounted by a boundary item')
        accounted.append({'id':cue['id'],'start':cue['start'],'end':cue['end']})
    return accounted


def boundary_render_plan(report,ownership,cues,all_cues,canonical,ledger,source_identity,claim=None):
    """v3 (caption_targets): per-span boundary decisions at render time.

    Decided against the canonical takes that exist now (a reused plan may
    predate the owner's publication). Only this window's own canonical take
    of a line is reused; an owned unit whose source is the same line as any
    other canonical take is not synthesized again (a second claim, e.g. ASR
    start jitter at a boundary), and its span is decided like a boundary item
    (covered by that take, else protected original). Every other owned unit
    that needs a new take is claimed in the atomic line ledger BEFORE any
    synthesis (``claim``: beta_line_ledger.claim_lines); a unit whose line is
    held or published by another claimant is not synthesized either and is
    decided the same way. Protected fallback spans join the runtime walls, and
    a synthesis cue overlapping one keeps original (cascading like the beta
    fallback). Returns (cues, spans, line records, claim results by cue id).
    """
    render_start,render_end=report['render_start'],report['render_end']
    window=[render_start,render_end]
    lines={c['id']:_own.line_record(c,render_start=render_start,render_end=render_end,source_identity=source_identity)
           for c in cues}
    line_ids={ident:row['line_id'] for ident,row in lines.items()}
    def prior(cue):
        return _own.own_prior(cue,canonical,window=window,line_ids=line_ids,match=ledger.match)
    conflicts=_own.canonical_conflicts(cues,canonical,prior=prior)
    items=list(ownership['items'])
    def item(cue,kind,**extra):
        caption=_own.unit_caption(cue)
        spans=[[float(a),float(b)] for a,b in cue.get('authorized_audio_spans') or [[cue['start'],cue['end']]]]
        return {'item_id':line_ids[cue['id']],'kind':kind,'line_start':float(cue['start']),
                'owner':'this_window_by_its_own_asr','caption':None if not caption else
                {'start':float(caption['start']),'end':float(caption['end'])},
                'caption_key':lines[cue['id']]['line_caption_key'],
                'cue_ids':[cue['id']]+[c for c in cue.get('source_cue_ids') or () if c!=cue['id']],
                'cue_spans':spans,'speech_pieces':_own.clip(spans,render_start,render_end),
                'speech_inside_owned_cues':[],'speech_basis':'owned unit source span',**extra}
    for cue,ids in conflicts:
        items.append(item(cue,'owned_cue_canonical_overlap',conflicting_canonical_ids=ids))
    dropped={cue['id'] for cue,_ in conflicts}
    claimed={}
    if claim is not None:
        wanted=[c for c in cues if c['id'] not in dropped and prior(c) is None]
        results=claim([{'line_id':lines[c['id']]['line_id'],'source_span':list(lines[c['id']]['line_source_span']),
                        'take_id':c['id'],'line_window':lines[c['id']]['line_window'],
                        'line_caption_key':lines[c['id']]['line_caption_key']} for c in wanted]) if wanted else {}
        for cue in wanted:
            result=results[line_ids[cue['id']]]
            claimed[cue['id']]=result
            if result['status'] in ('held','published'):
                items.append(item(cue,'owned_unit_claimed_elsewhere',claim_status=result['status'],
                                  blocking_claim=result['blocking']))
                dropped.add(cue['id'])
        ownership['line_claims']=[{'cue':ident,'line_id':r['line_id'],'status':r['status'],'token':r['token'],
                                   'blocking':r['blocking'],'artifacts':sorted(r.get('artifacts') or ())}
                                  for ident,r in claimed.items()]
    cues=[c for c in cues if c['id'] not in dropped]
    decisions,walls=_own.decide(items,canonical,render_start=render_start,render_end=render_end,
        canonical_intervals=_ctf.canonical_intervals,take_span=take_span,evaluated_at='render')
    ownership['decisions']=decisions
    ownership['render_canonical_conflicts']=[{'cue':cue['id'],'canonical_ids':ids} for cue,ids in conflicts]
    runtime=report.setdefault('beta_runtime_fallback',{})
    spans=list(walls)
    if walls:
        prepared=report.get('beta_original_fallback') or {}
        while True:
            spans=merge_spans(walls,_beta.fallback_spans({**prepared,**runtime},all_cues))
            hit=[c for c in cues if c['id'] not in runtime and
                 any(min(float(c['end']),b)>max(float(c['start']),a) for a,b in spans)]
            if not hit:break
            for cue in hit:runtime.setdefault(cue['id'],[]).append('overlaps_boundary_original_fallback')
        report['beta_fallback_intervals']=[list(s) for s in spans]
        cues=[c for c in cues if c['id'] not in runtime]
    ownership['protected_intervals']=[list(s) for s in walls]
    return cues,spans,{ident:row for ident,row in lines.items() if ident not in dropped},claimed


# Claim results that allow this window to synthesize a line (beta_line_ledger.claim_lines).
SYNTHESIS_GRANTS=('acquired','reacquired','taken_over')


def chunk_fence(store,job_id,revision=1):
    """v4: the coordinator's chunk claim this worker runs under (job id, chunk index, claim token, job revision), or
    None. coordinator._ClaimedStore holds it. Every line-ledger write, receipt write and speaker-bank write re-checks
    it inside its own transaction (beta_line_ledger.Superseded), and every claim stores it."""
    key,token=getattr(store,'_key',None),getattr(store,'_token',None)
    if not isinstance(key,tuple) or len(key)!=2 or isinstance(token,bool) or not isinstance(token,int):return None
    if key[0]!=job_id:return None
    return _lines.fence_of(key[0],key[1],token,revision)


class FencedStore:
    """v4 (W2 P2-5): the store a fenced window's speaker bank writes through. put_speaker runs Store.put_speaker's
    exact statement inside one IMMEDIATE transaction that first re-checks the chunk fence, so a superseded worker
    cannot write actor identity rows. Every other attribute is the wrapped store, unchanged."""
    def __init__(self,store,fence):
        self._inner,self._fence=store,fence

    def __getattr__(self,name):
        return getattr(self._inner,name)

    def put_speaker(self,job_id,ident,payload):
        with self._inner.connect() as db:
            _lines._begin(db,self._fence)
            db.execute("INSERT INTO speakers VALUES(?,?,?) ON CONFLICT(job_id,id) "
                       "DO UPDATE SET payload=excluded.payload",(job_id,ident,json.dumps(payload)))


def fenced_json(store,fence,path,payload):
    """v4 (W2 P2-4): a receipt/plan JSON write under the chunk fence (beta_line_ledger.fenced_write)."""
    return _lines.fenced_write(store,fence,lambda:atomic_json(path,payload))


class LineClaimLost(Exception):
    """v3: this run's line claim was released or taken over while it synthesized; the take is not published."""


class InaudibleTakes(Exception):
    """v3: a take that would be published is not audible in the rendered mix; the window re-renders with it kept
    original (it is never committed)."""
    def __init__(self,cue_ids,rows):
        super().__init__('takes not audible in the rendered mix: %s'%sorted(cue_ids))
        self.cue_ids,self.rows=list(cue_ids),rows


def _placed(samples,left,pan,gain,a,b):
    """Frames [a, b) (window-relative) of a mono take placed at ``left`` with pan/gain, zero elsewhere."""
    import numpy as np
    pan=np.asarray(pan,dtype=np.float64)
    out=np.zeros((max(0,b-a),len(pan)))
    lo,hi=max(a,left),min(b,left+len(samples))
    if hi>lo:out[lo-a:hi-a]=np.asarray(samples[lo-left:hi-left],dtype=np.float64)[:,None]*pan[None,:]*float(gain)
    return out


def _audible_at(blocks,gain,floor,keep,margin,rest_gain=1.):
    """rendered_audibility's rule for the same take mixed `gain` times louder, from its per-block measurements
    [(expected rms, projection coefficient, expected energy, rest rms)], blocks under the floor included. With the take's
    own component scaled by `gain` the projection coefficient c becomes (c + gain - 1) / gain and the rest is unchanged.
    `rest_gain` < 1 (F26) is the rest of the mix lowered by a bed duck (an estimate: another take in the same block is not
    lowered; the re-measurement after the duck decides)."""
    rows=[]
    for exp_rms,coefficient,_,rest_rms in blocks:
        expected=exp_rms*gain
        if expected<floor:continue
        scaled=(coefficient+gain-1.)/gain
        rows.append((expected,scaled,max(0.,scaled)*expected,rest_rms*rest_gain))
    if not rows:return False
    good=sum(1 for _,scaled,take,_ in rows if scaled>=keep and take>=floor)
    if good/len(rows)<AUDIBLE_MIN_BLOCK_FRACTION:return False
    loudest=max(row[0] for row in rows)
    voiced=[row for row in rows if row[0]>=loudest*10**(-AUDIBLE_VOICED_RANGE_DB/20)]
    heard=sum(1 for _,_,take,rest in voiced if take>0 and take>=margin*rest)
    return bool(voiced) and heard/len(voiced)>=AUDIBLE_MIN_VOICED_FRACTION


def rendered_audibility(mixed,bed,origin,rate,render_start,render_end,takes,duck_db=0.,*,speech_review=False):
    """v3: measure each take in the RENDERED output. ``bed`` is the same protect_dialogue_mix call with no generated
    speech, so mixed - bed is exactly the generated speech the viewer hears (after protection masks and headroom
    limiting). ``takes``: [{'take_id','kind','start','end','samples','left','pan','gain','gating'}] with ``left`` the
    window-relative frame where the mix placed it. Per 20 ms block of the take's in-render-range placement the take's
    own component is projected out of mixed - bed; see AUDIBLE_* for the rule. Strict JSON floats only."""
    import math
    import numpy as np
    floor=10**(AUDIBLE_FLOOR_DBFS/20);keep=10**(-AUDIBLE_MAX_LOSS_DB/20)
    step=max(1,int(round(AUDIBLE_BLOCK_SECONDS*rate)))
    def db(x):return round(20*math.log10(x),3) if x>0 else None
    rows={}
    for take in takes:
        s,e=float(take['start']),float(take['end'])
        lo,hi=max(s,float(render_start)),min(e,float(render_end))
        row={'take_id':take['take_id'],'kind':take['kind'],'start':s,'end':e,'gating':bool(take['gating']),
             'in_window':[lo,hi] if hi>lo else None,'policy':AUDIBLE_POLICY}
        a,b=max(0,int(round((lo-origin)*rate))),min(len(mixed),int(round((hi-origin)*rate)))
        if take['kind']=='generated' and 0<hi-lo<AUDIBLE_MIN_IN_WINDOW_SECONDS and e-s>=2*(hi-lo):
            rows[take['take_id']]={**row,'audible':True,'reason':'only a sliver of the take is inside this window; the window holding the rest judges it',
                                   'active_blocks':0,'audible_blocks':0,'sliver_seconds':round(hi-lo,3)}
            continue
        if hi<=lo or b<=a:
            # A carried take may touch this window only through its removal envelope: nothing to hear here.
            rows[take['take_id']]={**row,'audible':None if take['kind']=='carried' else False,
                                   'reason':'no part of the take is inside the render range',
                                   'active_blocks':0,'audible_blocks':0}
            continue
        expected=_placed(take['samples'],int(take['left']),take['pan'],take['gain'],a,b)
        heard=np.asarray(mixed[a:b],dtype=np.float64)-np.asarray(bed[a:b],dtype=np.float64)
        output=np.asarray(mixed[a:b],dtype=np.float64)
        blocks=[];quiet=[]
        for k in range(0,b-a,step):
            x,y,z=expected[k:k+step],heard[k:k+step],output[k:k+step]
            ee=float(np.sum(x*x))
            if ee<=0.:continue
            exp_rms=math.sqrt(ee/len(x))
            coefficient=float(np.sum(x*y))/ee
            rest=z-max(0.,coefficient)*x                       # everything else the viewer hears in this block
            measured=(exp_rms,coefficient,ee,math.sqrt(float(np.sum(rest*rest))/len(x)))
            # F08: blocks under the audibility floor are kept apart; they start to count once the take is lifted (_audible_at)
            (blocks if exp_rms>=floor else quiet).append(measured)
        active=len(blocks);good=0;proj_energy=exp_energy=0.
        loudest=max([e for e,_,_,_ in blocks],default=0.)
        voiced=heard_over=0;margin=10**(AUDIBLE_MIN_TAKE_TO_REST_DB/20);ratios=[]
        for exp_rms,coefficient,ee,rest_rms in blocks:
            take_rms=max(0.,coefficient)*exp_rms
            proj_energy+=max(0.,coefficient)**2*ee;exp_energy+=ee
            if coefficient>=keep and take_rms>=floor:good+=1
            if exp_rms>=loudest*10**(-AUDIBLE_VOICED_RANGE_DB/20):
                voiced+=1
                ratios.append(20*math.log10(take_rms/rest_rms) if take_rms>0 and rest_rms>0 else (99. if take_rms>0 else -99.))
                if take_rms>0 and take_rms>=margin*rest_rms:heard_over+=1
        fraction=good/active if active else 0.
        voiced_fraction=heard_over/voiced if voiced else 0.
        total_rendered=math.sqrt(float(np.sum(heard*heard))/(b-a))
        total_expected=math.sqrt(float(np.sum(expected*expected))/(b-a))
        kept=active>0 and fraction>=AUDIBLE_MIN_BLOCK_FRACTION
        over=voiced>0 and voiced_fraction>=AUDIBLE_MIN_VOICED_FRACTION
        audible=kept and over
        ratios.sort()
        # F08: the first step of the lift ladder at which this take WOULD pass this same rule (0.0 = it passes now; None = not
        # even at AUDIBLE_BOOST_MAX_DB). Lifting a take scales its own component and leaves the rest of the mix as it is.
        lift_needed=0. if audible else None
        if not audible:
            for n in range(1,int(round(AUDIBLE_BOOST_MAX_DB/AUDIBLE_BOOST_STEP_DB))+1):
                if _audible_at(blocks+quiet,10**(n*AUDIBLE_BOOST_STEP_DB/20),floor,keep,margin):
                    lift_needed=n*AUDIBLE_BOOST_STEP_DB;break
        # F26: when no permitted lift is enough, the smallest lift (0 .. AUDIBLE_BOOST_MAX_DB, in ladder steps) at which the
        # take would pass with the bed lowered by duck_db; absent when not even the full lift does.
        duck_lift={}
        if not audible and lift_needed is None and duck_db>0:
            for n in range(0,int(round(AUDIBLE_BOOST_MAX_DB/AUDIBLE_BOOST_STEP_DB))+1):
                if _audible_at(blocks+quiet,10**(n*AUDIBLE_BOOST_STEP_DB/20),floor,keep,margin,rest_gain=10**(-duck_db/20)):
                    duck_lift['%g'%duck_db]=n*AUDIBLE_BOOST_STEP_DB;break
        rows[take['take_id']]={**row,'audible':audible,'not_attenuated':kept,'heard_over_mix':over,
                               'active_blocks':active,'audible_blocks':good,
                               'audible_fraction':round(fraction,4),'voiced_blocks':voiced,'voiced_heard_over_mix':heard_over,
                               'voiced_heard_fraction':round(voiced_fraction,4),
                               'take_to_rest_db_median':round(ratios[len(ratios)//2],3) if ratios else None,
                               'lift_needed_db':lift_needed,'duck_lift_db':duck_lift,
                               'rendered_dbfs':db(total_rendered),
                               'expected_dbfs':db(total_expected),
                               'take_component_loss_db':db(math.sqrt(proj_energy/exp_energy)) if exp_energy>0 and proj_energy>0 else None,
                               **({} if audible else {'reason':'take is silent inside the render range' if not active
                                                       else 'take attenuated in the rendered mix' if not kept
                                                       else 'take masked by the rest of the rendered mix'})}
        if speech_review and kept and not over and rate>=16000 and hi-lo>=.3 and take['kind']=='generated':
            _review_masking(rows[take['take_id']],take,output,bed[a:b],expected,rate,a,duck_db)
    return rows


def _review_masking(row,take,output,background,expected,rate,left,duck_db):
    """Check bass-heavy scores in the speech band. Never filter or edit the actual mix.

    Require the full-range take to survive projection first. Re-run both the
    projection and masking tests on the same passband for all three signals.
    The second pass uses the same block thresholds and the same lift ceiling.
    """
    import numpy as np
    from scipy.signal import butter, sosfilt
    residual=output-expected
    energy=float(np.sum(residual**2))
    if not energy or not math.isfinite(energy):
        return
    bass=sosfilt(butter(3,300,fs=rate,output='sos'),residual,axis=0)
    if float(np.sum(bass**2)) < .5*energy:
        return
    filters=butter(3,(300,6500),btype='bandpass',fs=rate,output='sos')
    def band(x):
        return sosfilt(filters,x,axis=0)
    length=len(output)
    mono=_placed(take['samples'],int(take['left'])-left,[1.],1.,0,length)[:,0]
    clipped=dict(take,start=0.,end=length/rate,samples=band(mono),left=0)
    check=rendered_audibility(band(output),band(background),0.,rate,0.,length/rate,
                              [clipped],duck_db=duck_db)[take['take_id']]
    if (not check.get('not_attenuated') or check['voiced_blocks']<5
            or check.get('rendered_dbfs') is None or check['rendered_dbfs'] < -42
            or check['expected_dbfs'] is None or check['expected_dbfs'] < row['expected_dbfs']-16):
        return
    row['speech_band_review']={k:check[k] for k in ('audible','voiced_heard_fraction',
        'take_to_rest_db_median','rendered_dbfs','voiced_blocks','voiced_heard_over_mix')}
    if check['audible']:
        row.update(audible=True,heard_over_mix=True,full_band_heard_over_mix=False,
                   masking_basis='300-6500Hz',lift_needed_db=0.,duck_lift_db={})
        row.pop('reason',None)
    elif check.get('lift_needed_db') is not None and (row['lift_needed_db'] is None
                                                     or check['lift_needed_db']<row['lift_needed_db']):
        row['lift_needed_db']=check['lift_needed_db']
    elif check.get('duck_lift_db') and not row['duck_lift_db']:
        row['duck_lift_db']=check['duck_lift_db']


def bed_duck_db(config):
    """actor_beta.bed_duck_db (0-3, default 3.0; 0 = off): how far the music/effects bed is lowered under a take that is still
    masked after the permitted voice lift (F26, decided 2026-11-11 on the owner's behalf (he delegated design choices)). Never above cinematic.BED_DUCK_MAX_DB."""
    from .cinematic import BED_DUCK_MAX_DB
    value=(_beta.beta_settings(config) or {}).get('bed_duck_db',BED_DUCK_MAX_DB)
    if isinstance(value,bool):return BED_DUCK_MAX_DB
    try:value=float(value)
    except (TypeError,ValueError):return BED_DUCK_MAX_DB
    return value if math.isfinite(value) and 0.<=value<=BED_DUCK_MAX_DB else BED_DUCK_MAX_DB


def audible_duck_step(row,current,depth_db):
    """dB of voice lift to ADD together with a bed duck of `depth_db`, or None when even the full permitted lift plus the duck
    would not make the take heard (it then keeps the original audio). `row` is the take's rendered_audibility row measured
    with a lift of `current` dB and no duck; its 'duck_lift_db' holds, per duck depth, the smallest lift at which it would pass."""
    if not isinstance(row,dict) or row.get('reason') not in AUDIBLE_BOOST_REASONS or depth_db<=0:return None
    needed=(row.get('duck_lift_db') or {}).get('%g'%depth_db)
    room=AUDIBLE_BOOST_MAX_DB-float(current)
    if not isinstance(needed,(int,float)) or isinstance(needed,bool) or needed>room+1e-9:return None
    return float(needed)


def audible_lift_step(row,current,*,one_pass=True):
    """dB to ADD to a take's audibility lift after a failed measurement; 0.0 = the take keeps the original audio.

    `row` is the take's rendered_audibility row, `current` the lift it was mixed with. Only AUDIBLE_BOOST_REASONS are lifted and
    the total never exceeds AUDIBLE_BOOST_MAX_DB (owner rule). F08 one pass: the row's 'lift_needed_db' is the ladder step at
    which the take would pass (rendered_audibility works it out from the take's own blocks); that step is applied at once,
    and a take that would not pass within the cap (None, or more than the room left) goes to original now instead of after
    every step was tried. A row without that key (older receipts) or one_pass off climbs one step, as before."""
    if not isinstance(row,dict) or row.get('reason') not in AUDIBLE_BOOST_REASONS:return 0.
    room=AUDIBLE_BOOST_MAX_DB-float(current)
    if room<AUDIBLE_BOOST_STEP_DB-1e-9:return 0.
    if not one_pass or 'lift_needed_db' not in row:return AUDIBLE_BOOST_STEP_DB
    needed=row['lift_needed_db']
    if not isinstance(needed,(int,float)) or isinstance(needed,bool) or needed>room+1e-9:return 0.
    return max(AUDIBLE_BOOST_STEP_DB,float(needed))


class LineCommitRace(Exception):
    """v3: another window committed first (beta_line_ledger.races); the window re-renders from a fresh snapshot."""
    def __init__(self,races):
        super().__init__('line ledger commit lost a race: %s'%sorted({r['kind'] for r in races}))
        self.races=races


def line_ledger_state(store,job_id,revision,report,origin,end,canonical):
    """v3 (caption_targets): what other windows had committed when this render started. A new take may end after
    render_end only up to the first other committed window there (it rendered without the take)."""
    render_start,render_end=report['render_start'],report['render_end']
    key=_lines.window_key(render_start,render_end)
    windows=_lines.windows(store,job_id,revision,origin-1.,end+1.)
    others=[w for w in windows if w['window_key']!=key]
    state={'version':_lines.VERSION,'window_key':key,'placement_floor':float(render_start),
           'new_take_end_limit':_own.overrun_limit(windows,window_key=key,render_end=render_end,end=end),
           'snapshot_canonical_ids':sorted(i['id'] for i in canonical),
           'committed_other_windows':[{'window_key':w['window_key'],'render':[w['render_start'],w['render_end']]}
                                      for w in others]}
    report.setdefault('beta_line_ledger',{}).update(state)
    return {**state,'windows':windows,'audibility':{}}


def line_audibility_gate(report,cues,lines,placements,all_cues,line_state):
    """v3: before the mix, every scheduled take must be audible where it is placed: not before this window's render
    start and not ending inside a committed window that did not mix it. Any other placement keeps its cue original
    (cascading like the beta fallback). By construction (floor, end limit) this only guards reused takes."""
    render_start,render_end=report['render_start'],report['render_end']
    runtime=report.setdefault('beta_runtime_fallback',{});moved=False
    for cue,line,placement in zip(cues,lines,placements):
        take=line.get('canonical_id')
        limit=(_own.overrun_limit(line_state['windows'],window_key=line_state['window_key'],render_end=render_end,
                                  end=report['end'],take_id=take) if take else line_state['new_take_end_limit'])
        heard=_own.audibility(placement,render_start=render_start,render_end=render_end,limit=limit)
        line_state['audibility'][cue['id']]=heard
        if heard['problems']:
            runtime.setdefault(cue['id'],[]).extend('placement_not_audible:'+p for p in heard['problems']);moved=True
    if not moved:return cues,lines,placements,[]
    cues,lines,placements,spans=_beta._cascade(report,cues,lines,placements,all_cues)
    report['placements']=placements
    return cues,lines,placements,spans


def line_window_record(report,line_state,origin,end,lines,carry,pending):
    reused=sorted({line['canonical_id'] for line in lines if line.get('canonical_id')})
    return {'window_key':line_state['window_key'],'render_start':float(report['render_start']),
            'render_end':float(report['render_end']),'origin':float(origin),'end':float(end),
            'new_take_end_limit':line_state['new_take_end_limit'],
            'mixed_canonical_ids':sorted(set(reused)|{item['id'] for item in carry}),
            'new_take_ids':[cue['id'] for cue,*_ in pending],'attempt':(report.get('beta_line_ledger') or {}).get('attempt'),
            'owned_unit_spans':line_state.get('owned_unit_spans',[])}


def line_claims(pending,line_state,claimed):
    """The line claims this window publishes: one per new take, with the token it was granted before synthesis."""
    out=[]
    for cue,line,placement,_,_ in pending:
        if not line.get('line_id'):raise ValueError('A new owned take has no line record')
        grant=claimed.get(cue['id'])
        if grant is None or grant['status'] not in SYNTHESIS_GRANTS:raise ValueError('A new owned take has no held line claim')
        out.append({'line_id':line['line_id'],'take_id':cue['id'],'token':grant['token'],
                    'source_span':list(line['line_source_span']),
                    'line_window':line['line_window'],'line_caption_key':line.get('line_caption_key'),
                    'placement':[float(placement['start']),float(placement['end'])],
                    'audible':line_state['audibility'].get(cue['id']),
                    'rendered':line_state['rendered'].get(cue['id'])})
    return out


def boundary_claims(ownership):
    return [{'item_id':d['item_id'],'decision':d['decision'],'reason':d.get('reason'),'spans':d['protected']}
            for d in ownership.get('decisions') or () if d.get('protected')]


def annotate_line_audibility(report,line_state):
    """v3: each published placement carries where it is heard and the rendered-mix measurement that proved it.
    'published' means audible: placed at or after this window's render start, measured audible in this window's
    rendered output (rendered_audibility), and any part after render_end committed for a later window's carry with no
    committed window rendered without it. A row without that proof is demoted (published False) everywhere it is
    listed; the gate before commit makes that a fail-safe that should never fire."""
    rows,bad=[],[]
    for row in report.get('placements') or ():
        if not row.get('published'):continue
        heard=line_state['audibility'].get(row['cue_id']);rendered=line_state['rendered'].get(row['cue_id'])
        row['audible']=None if heard is None else {**heard,'rendered':rendered}
        if (heard is None or heard['problems'] or not heard['in_window'] or rendered is None
                or not rendered['audible']):bad.append(row['cue_id'])
        rows.append(row['cue_id'])
    if bad:
        for row in report.get('placements') or ():
            if row['cue_id'] in bad:row.update(published=False,fallback=['not_audible_in_render'])
        report['published_cue_ids']=[c for c in report.get('published_cue_ids') or () if c not in bad]
        report['published_utterances']=[u for u in report.get('published_utterances') or () if u['cue_id'] not in bad]
        mapping=report.get('published_mapping') or {}
        # The take was already mixed and committed, so the receipt cannot claim original audio for it: the mapping is
        # marked inconsistent and B's scorer (it requires status 'ok') refuses the whole receipt. Fail closed.
        if mapping.get('status')=='ok':
            mapping.update(published=len(report['published_cue_ids']),not_audible_demoted=bad,status='inconsistent',
                           reason='published take(s) without rendered audibility proof: %s'%sorted(bad))
    for row in report.get('published_utterances') or ():
        row['rendered_audibility']=line_state['rendered'].get(row['cue_id'])      # read by B's scorer (RESULTS.md)
    carried=[r for r in line_state['rendered'].values() if r['kind']=='carried']
    report['beta_line_ledger'].update(status='inconsistent' if bad else 'committed',published_checked=rows,
                                      published_not_audible=bad,audible_policy=AUDIBLE_POLICY,
                                      rendered_audibility=sorted(line_state['rendered'].values(),key=lambda r:r['start']),
                                      carried_not_audible=[r['take_id'] for r in carried if r['audible'] is False])


def record_no_dialogue_window(store,job_id,revision,report,origin,end,claimant=None,fence=None):
    """v3: commit the window record of a no-dialogue window (no speech, no cues, no canonical take in its range).
    False when a relevant canonical take was committed after this window read the ledger; it must render."""
    key=_lines.window_key(report['render_start'],report['render_end'])
    window={'window_key':key,'render_start':float(report['render_start']),'render_end':float(report['render_end']),
            'origin':float(origin),'end':float(end),'new_take_end_limit':float(end),'mixed_canonical_ids':[],
            'new_take_ids':[],'attempt':1,'owned_unit_spans':[],'mode':'no-dialogue'}
    problems,races=_lines.commit(store,job_id=job_id,revision=revision,window=window,snapshot_ids=[],utterances=[],
                                 line_claims=[],protected=[],same_line=_own.significant_overlap,
                                 claimant=claimant or _lines.new_claimant(key),fence=fence)
    report['beta_line_ledger']={'version':_lines.VERSION,'window_key':key,'mode':'no-dialogue',
                                'status':'committed' if not (problems or races) else 'canonical_arrived','races':races}
    return not (problems or races)


def schedule_within_limit(limit):
    """v3: schedule_around_protection, plus a timing overrun for any take ending after ``limit`` (the start of a
    committed window that rendered without it). The beta reschedule then keeps that cue original, exactly like
    any other overrun; canonical reused lines drop their timing issues afterwards as before."""
    def schedule(cues,durations,*,origin,end,protected):
        placements,problems=schedule_around_protection(cues,durations,origin=origin,end=end,protected=protected)
        flagged={i.get('cue') for i in problems}
        for cue,placement in zip(cues,placements):
            if placement['end']>limit+.0001 and cue['id'] not in flagged:
                placement['timing_overrun']=True
                problems.append({'kind':'speech_timing_overrun','cue':cue['id'],'seconds':placement['end']-placement['start'],
                                 'available_seconds':max(0.,limit-placement['start']),
                                 'limit':'start of a committed window rendered without this take','limit_seconds':limit})
        return placements,problems
    return schedule


def protected_spans(policy):
    return sorted((row['start'],row['end']) for row in (policy or {}).get('protected_intervals',()))


# F01 (2026-11-11). A take another window already committed is immutable. Two rules follow from that.
COMMITTED_WALL_MIN_SECONDS=.3   # a kept-original remainder shorter than this is not worth a wall


def carried_take_fix(config):
    """actor_beta.carried_take_fix (default on; false restores the earlier behaviour exactly)."""
    return (_beta.beta_settings(config) or {}).get('carried_take_fix') is not False


def carried_floor(cue,canonical,gap=PROTECTION_SCHEDULE_GAP_SECONDS):
    """Earliest second a NEW take of `cue` can start: the cue's own start, or `gap` after the end of a committed take of
    another line that began before the cue and is still playing at its start (the scheduler's floor for the same cue)."""
    start=float(cue['start'])
    busy=[float(item['end']) for item in canonical
          if item.get('id')!=cue.get('id') and float(item['source_start'])<start<float(item['end'])]
    return max([start]+[stop+gap for stop in busy])


def clear_committed_takes(protected,committed,*,keep=(),transition=PROTECTION_TRANSITION_SECONDS,
                          minimum=COMMITTED_WALL_MIN_SECONDS):
    """(spans, cuts). `protected` kept-original spans with the stretches that `committed` takes [(start, end)] occupy
    (plus the mix transition) cut out, then joined with `keep` (spans that are never cut: the owner-policy and persisted
    keeps, whose conflict with a committed take is reported before any work). A remainder shorter than `minimum` seconds
    is dropped. `cuts` lists {'wall': [a, b], 'take': [c, d]} for the receipt."""
    out=[];cuts=[]
    for begin,stop in protected:
        pieces=[(float(begin),float(stop))]
        for a,b in committed:
            a,b=float(a),float(b)
            kept=[]
            for x,y in pieces:
                if b+transition<=x or a-transition>=y:kept.append((x,y));continue
                cuts.append({'wall':[x,y],'take':[a,b]})
                if a-transition>x:kept.append((x,a-transition))
                if b+transition<y:kept.append((b+transition,y))
            pieces=kept
        out.extend(piece for piece in pieces if piece[1]-piece[0]>=minimum)
    return merge_spans(out,list(keep)),cuts


def _quiet_reply_extension(start, finish, origin, vocal_stem, rate):
    """Check every channel of the actual extension, even past the last detected turn."""
    import math
    import numpy as np
    from .nonverbal import INAUDIBLE_DB
    if (not isinstance(vocal_stem, np.ndarray) or vocal_stem.ndim not in (1, 2)
            or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0
            or not origin <= start < finish):
        return False
    first = math.floor((start-origin)*rate)
    stop = math.ceil((finish-origin)*rate)
    if stop > len(vocal_stem):
        return False
    tail = vocal_stem[first:stop]
    if not tail.size or not np.isfinite(tail).all():
        return False
    # A short shout can disappear in an average over the whole pause, or
    # cancel in a stereo downmix. Include the partial last block as well.
    block = max(1, round(rate*.010))
    limit = 10**(INAUDIBLE_DB/10)
    for i in range(0, len(tail), block):
        power = np.mean(np.square(tail[i:i+block], dtype=np.float64), axis=0)
        if np.any(power > limit):
            return False
    return True


def _verified_exchange(cue, following, finish, report, analysis_origin, vocal_stem, rate):
    """Confirm a word-aligned handoff inside one continuous detected turn."""
    from .nonverbal import SING_LABELS, SING_LABEL_MIN, _events_dict
    a, b = cue['end'], following['start']
    if not 0 <= b-a <= .0101:
        return False
    takes = {u.get('cue'):u for u in report.get('utterances') or ()}
    for c in (cue, following):
        key = c['id']
        take = takes.get(key)
        evidence = (report.get('nonverbal_evidence') or {}).get(key) or {}
        labels, _ = _events_dict(evidence.get('events'))
        if (not labels or c.get('singing') or c.get('nonverbal') or evidence.get('reason')
                or any(labels.get(name, 0.) >= SING_LABEL_MIN for name in SING_LABELS)):
            return False
        if (key not in report.get('synthesis_cue_ids', ()) or key in report.get('kept_original_cue_ids', ())
                or key in report.get('beta_runtime_fallback', {}) or key in report.get('beta_original_fallback', {})
                or c.get('overlapped') or c.get('turn_overlap') or c.get('overlap_intervals')):
            return False
        if (not c.get('translation') or not c.get('english') or not c.get('text')
                or already_english(c['text'], c['english']) or not take or take.get('canonical_id')
                or take.get('text') != c['english'] or not take.get('readback')
                or take.get('critical_readback_issues') != [] or take.get('readback_ordinary_mismatch')
                or not isinstance(take.get('readback_word_error'), (float, int))
                or not 0 <= take['readback_word_error'] <= .25
                or missing_tail_words(c['english'], take['readback'])):
            return False
        words = c.get('words')
        if not words:
            return False
        for word, edge in ((words[0], 'start'), (words[-1], 'end')):
            if not isinstance(word.get(edge), (int, float)) or not abs(word[edge]-c[edge]) <= .001:
                return False
    turns = [t for t in (report.get('raw_turns') or ()) if t['start'] < finish and t['end'] > a]
    if (len(turns) != 1 or not turns[0].get('speaker') or turns[0]['start'] >= a
            or turns[0]['end'] < following['end']):
        return False
    # The previous transcript segment may also contain earlier words. The
    # reply must account for the entire next segment, with no third speech.
    segments = [s for s in (report.get('transcript') or ())
                if analysis_origin+s['start'] < finish and analysis_origin+s['end'] >= a-.001]
    return (len(segments) == 2 and abs(analysis_origin+segments[0]['end']-a) <= .001
            and abs(analysis_origin+segments[1]['start']-b) <= .001
            and abs(analysis_origin+segments[1]['end']-following['end']) <= .001
            and _quiet_reply_extension(following['end'], finish, analysis_origin, vocal_stem, rate))


def exchange_tail(cue, following, placement, next_placement, metadata, *, all_cues, protected, canonical, limit,
                  report=None, analysis_origin=0., reply_slack=None, unscheduled=(), vocal_stem=None, rate=None):
    """A rapid reply can share at most 180 ms with the preceding English line.

    Both finished takes must already fit the scheduler without collisions.
    Never use this for unrecognized speech in a gap, a protected original,
    a committed take or a new window.
    """
    a, b = cue['end'], placement['end']
    if (not 0 < b-a <= .1801 or b > limit
            or cue.get('language') != following.get('language')
            or any(not _units.non_english_source(c.get('language')) or c.get('unclear') for c in (cue, following))
            or placement.get('timing_overrun') or next_placement.get('timing_overrun')
            or next_placement['start'] < b + TIGHT_GAP_SECONDS - .0001
            or next_placement['start'] > following['start'] + .24
            or next_placement['end'] > limit + .0001
            or metadata.get('onset_source') not in ('raw_speech','transcript','other_cue')):
        return False
    if abs(following['start']-a) > .001 or next_placement['end'] > following['end'] + .0001:
        # A verified reply may use its own measured slack. No take moves,
        # and the ordinary 150 ms guard after the pair remains in force.
        if (not report or not reply_slack or reply_slack['next_onset'] is None
                or next_placement['end'] > reply_slack['allowed_end'] + .0001
                or any(c['start'] < next_placement['end'] and c['end'] > placement['start'] for c in unscheduled)
                or not _verified_exchange(cue, following, next_placement['end'], report, analysis_origin,
                                          vocal_stem, rate)):
            return False
        b = next_placement['end']
    if any(x < b and y > a for x,y in protected):
        return False
    if any(t['start'] < b and t['end'] > a or t.get('cue',t.get('id')) in (cue['id'],following['id'])
           for t in canonical):
        return False
    return not any(c['id'] not in (cue['id'],following['id']) and c['start'] < b and c['end'] > a
                   for c in all_cues)


def schedule_with_silence_slack(schedule,*,report,all_cues,analysis_origin,analysis_end,window_limit,canonical,edge_blind=0.,
                                vocal_stem=None,rate=None):
    """Apply measured tail bounds inside the existing protection/reschedule path."""
    def bounded(cues,durations,*,origin,end,protected):
        placements,issues=schedule(cues,durations,origin=origin,end=end,protected=protected)
        canonical_ids={item.get('cue',item.get('id')) for item in canonical}
        scheduled_ids={c['id'] for c in cues}
        unscheduled=[c for c in all_cues if c.get('id') not in scheduled_ids]

        def covers_original(row,prev):
            # Unclear or refused speech may not yet have a protection wall.
            return row['start']<prev['start'] and any(
                c['start']<prev['start'] and c['end']>row['start'] for c in unscheduled)

        def retry_exchange(last,allowed):
            # The original backward pass knows about walls and late starts, but
            # not the measured tail deadline. Give it that deadline on the
            # shortest possible run of movable takes. Commit the run atomically.
            for first in range(last-1,-1,-1):
                prior=cues[first]
                if (prior['id'] in canonical_ids or prior.get('language')!=cues[last].get('language')
                        or prior.get('unclear') or placements[first].get('timing_overrun')
                        or 'exchange_tail_seconds' in placements[first]['timing_slack']):
                    break
                floor=origin if not first else max(origin,placements[first-1]['end']+PROTECTION_SCHEDULE_GAP_SECONDS)
                try:
                    rows,problems=schedule(cues[first:last+1],durations[first:last+1],origin=floor,
                        end=min(end,allowed+PROTECTION_SCHEDULE_GAP_SECONDS),protected=protected)
                except ValueError:
                    break
                # The scheduler can switch to tight gaps, including the trailing
                # gap. Match that gap to the deadline before rejecting the run.
                if rows and not problems and rows[-1]['end']>allowed+.0001:
                    try:
                        rows,problems=schedule(cues[first:last+1],durations[first:last+1],origin=floor,
                            end=min(end,allowed+TIGHT_GAP_SECONDS),protected=protected)
                    except ValueError:
                        continue
                old=placements[first:last+1]
                if problems or len(rows)!=len(old):continue
                if any(covers_original(row,prev) or row['end']>min(prev['end'],prev['timing_slack']['allowed_end'])+.0001
                       for row,prev in zip(rows,old)):
                    continue
                # A carried take may not be a member of this schedule. Check
                # the whole interval swept by every move, including its gap.
                if any(t['start']<prev['end'] and t['end']+PROTECTION_SCHEDULE_GAP_SECONDS>row['start']+.0001
                       for row,prev in zip(rows,old) for t in canonical):
                    continue
                placements[first:last+1]=[dict(row,timing_slack=prev['timing_slack']) for row,prev in zip(rows,old)]
                return True
            return False

        # New takes already have a scheduling gap. Only committed audio is
        # immovable. Both sides of a rapid exchange need their own bounds.
        obstacles=[dict(item,cue_id=item.get('cue',item.get('id'))) for item in canonical]
        def slack(cue):
            return _units.silence_slack(cue,raw_turns=report.get('raw_turns') or (),
                transcript=report.get('transcript') or (),all_cues=all_cues,protected=protected,placements=obstacles,
                origin=analysis_origin,analysis_end=analysis_end,window_limit=window_limit,edge_blind=edge_blind)

        for index,(cue,duration) in enumerate(zip(cues,durations)):
            placement=placements[index]
            metadata=slack(cue)
            placement['timing_slack']=metadata
            if cue['id'] in canonical_ids:continue   # canonical placement remains the committed placement
            allowed=metadata['allowed_end']
            if placement['end']<=allowed+.0001:continue
            # Preserve the existing early-start allowance and prior-take gap.
            # A narrower slot can move a take earlier; it never crosses a wall.
            exchange=(index>0 and cues[index-1]['id'] not in canonical_ids
                    and all(_units.non_english_source(c.get('language')) and not c.get('unclear')
                            for c in (cues[index-1],cue)))
            gap=TIGHT_GAP_SECONDS if exchange else PROTECTION_SCHEDULE_GAP_SECONDS
            floor=max(origin,placements[index-1]['end']+gap) if index else origin
            if not any(i.get('cue')==cue['id'] for i in issues):
                try:
                    retry,problems=schedule([cue],[duration],origin=floor,
                        end=min(end,allowed+PROTECTION_SCHEDULE_GAP_SECONDS),protected=protected)
                except ValueError:
                    retry,problems=[],[{'kind':'speech_timing_overrun'}]
                if retry and not problems and retry[0]['end']<=allowed+.0001 and not covers_original(retry[0],placement):
                    placements[index]={**retry[0],'timing_slack':metadata}
                    continue
                if index+1<len(cues) and exchange_tail(cue,cues[index+1],placement,placements[index+1],metadata,
                        all_cues=all_cues,protected=protected,canonical=canonical,limit=min(end,window_limit),
                        report=report,analysis_origin=analysis_origin,reply_slack=slack(cues[index+1]),
                        unscheduled=unscheduled,vocal_stem=vocal_stem,rate=rate):
                    metadata.update(exchange_tail_seconds=round(placement['end']-cue['end'],4),
                                    silence_limit=allowed,allowed_end=placement['end'])
                    continue
                if exchange and retry_exchange(index,allowed):
                    continue
            placement['timing_overrun']=True
            if not any(i.get('cue')==cue['id'] for i in issues):
                issues.append({'kind':'speech_timing_overrun','cue':cue['id'],'seconds':duration,
                    'available_seconds':max(0.,allowed-floor),'timing_slack':metadata})
        return placements,issues
    return bounded


def dialogue_line_fields(cue):
    fields=_ctf.line_fields(cue)
    if cue.get('dialogue_unit'):
        fields.update(source_cue_ids=list(cue['source_cue_ids']),dialogue_unit=copy.deepcopy(cue['dialogue_unit']))
    return fields


TIGHT_GAP_SECONDS=.005
CHAIN_LATE_SECONDS=.6           # a line of a quick exchange may start this much late (its sentence order and speaker stay clear)


def schedule_around_protection(cues,durations,*,origin,end,protected,max_late_seconds=CHAIN_LATE_SECONDS):
    """_schedule_around_protection; a line that misses by a few hundredths of a second gets the small safety gaps between lines first
    (15 ms once threw a finished sentence away). The mix transition around protected speech stays."""
    options=dict(origin=origin,end=end,protected=protected,max_late_seconds=max_late_seconds)
    placed=_schedule_around_protection(cues,durations,**options)
    if placed[1]:
        tight=_schedule_around_protection(cues,durations,**options,gap_seconds=TIGHT_GAP_SECONDS)
        if len(tight[1])<len(placed[1]):return tight
    return placed


def _schedule_around_protection(cues,durations,*,origin,end,protected,max_late_seconds,gap_seconds=PROTECTION_SCHEDULE_GAP_SECONDS):
    """Schedule generated lines between protected original spans.

    Protected spans plus their transition and the normal line gap are hard
    walls: a line that cannot fit before the next wall is reported as an
    overrun by schedule_lines, never moved across or truncated into it.
    Without protection this is exactly the previous schedule_lines call.
    """
    if not protected:return schedule_lines(cues,durations,origin=origin,end=end,max_late_seconds=max_late_seconds,gap_seconds=gap_seconds)
    pad=PROTECTION_TRANSITION_SECONDS+gap_seconds
    segments=[];cursor=origin
    for begin,stop in protected:
        # A later wall must not widen a single-line retry's deadline.
        segments.append((cursor,min(end,begin-pad),begin,stop))
        cursor=max(cursor,stop+pad)
    segments.append((cursor,end,end,end))
    placements=[None]*len(cues);issues=[]
    assigned=set()
    previous_stop=float('-inf')
    for floor,limit,wall_start,wall_stop in segments:
        members=[i for i,c in enumerate(cues) if i not in assigned and c['start']<wall_start]
        for i in members:
            if cues[i]['end']>wall_start or cues[i]['start']<previous_stop:
                raise ValueError('A synthesis cue overlaps protected original audio')
        assigned.update(members)
        previous_stop=wall_stop
        if not members:continue
        rows,problems=schedule_lines([cues[i] for i in members],[durations[i] for i in members],origin=floor,end=limit,max_late_seconds=max_late_seconds,
            gap_seconds=gap_seconds)
        for i,row in zip(members,rows):placements[i]=row
        issues.extend(problems)
    if len(assigned)!=len(cues):raise ValueError('A synthesis cue was not scheduled')
    return placements,issues


def reference_unavailable_issues(ident,cues,reason):
    """Scope a missing actor reference to every affected selected cue.

    The kind stays non-waivable in review. Cue scope lets an explicit
    original-audio policy evaluate a short cue without clearing longer cues
    for the same speaker. No selected cue leaves an unscoped blocker.
    """
    affected=[c for c in cues if c.get('speaker')==ident]
    if not affected:
        return [{'kind':'actor_reference_unavailable','speaker':ident,'reason':reason}]
    return [{'kind':'actor_reference_unavailable','speaker':ident,'cue':c['id'],
             'source_start':c['start'],'source_end':c['end'],'reason':reason,
             'provenance':'actor_reference.make_reference'} for c in affected]


def dominant_reference_label(cue,speech_regions):
    """Raw label with uniquely greatest total overlap with the cue's word spans."""
    words=cue.get('words')
    if not isinstance(words,(list,tuple)) or not words:
        raise ValueError('reference_not_one_raw_speaker')
    scores={}
    try:
        for word in words:
            a,b=float(word['start']),float(word['end'])
            if not math.isfinite(a) or not math.isfinite(b) or a>=b:
                raise ValueError('reference_not_one_raw_speaker')
            for turn in speech_regions:
                left,right,label=float(turn['start']),float(turn['end']),turn['speaker']
                if not math.isfinite(left) or not math.isfinite(right) or left>=right or not isinstance(label,str) or not label:
                    raise ValueError('reference_not_one_raw_speaker')
                amount=max(0.,min(b,right)-max(a,left))
                if amount:scores[label]=scores.get(label,0.)+amount
    except (KeyError,TypeError,ValueError,OverflowError) as error:
        raise ValueError('reference_not_one_raw_speaker') from error
    ranked=sorted(scores.items(),key=lambda item:(-item[1],item[0]))
    if not ranked or (len(ranked)>1 and math.isclose(ranked[0][1],ranked[1][1],rel_tol=0.,abs_tol=1e-9)):
        raise ValueError('reference_not_one_raw_speaker')
    return ranked[0][0]


SPEECH_SPAN_CLIP_SECONDS=.15     # F14: how far a short line's speech span may stick out of the detector turn that holds it


def clip_speech_span_to_turn(cue,turns,tolerance=None,*,vocal_stem=None,origin=None,rate=None,neighbor_cues=()):
    """F14. A short line (speech span under one second, so it needs the reference extension) whose span sticks out of the
    detector turn holding it by at most `tolerance` seconds is clipped to that turn. 'The turn contains the line' (the test of
    line_reference_plan's extension and of the reviewed gate) is then decided by the detector's own edges, not by a recognizer
    word edge or the 40 ms pad of the utterance refinement. Only when exactly ONE turn of the line's dominant raw label
    overlaps the span. Sets cue['speech_start'/'speech_end'] and cue['speech_span_clipped']; returns that record or None."""
    try:
        begin=max(float(cue['start']),float(cue.get('speech_start') or cue['start']))
        stop=min(float(cue['end']),float(cue.get('speech_end') or cue['end']))
        if not 0<stop-begin<1.0:return None
        label=dominant_reference_label(cue,turns)
    except (KeyError,TypeError,ValueError):return None
    holders=[t for t in turns if t.get('speaker')==label and min(float(t['end']),stop)>max(float(t['start']),begin)]
    if len(holders)!=1:return None
    left,right=float(holders[0]['start']),float(holders[0]['end'])
    new_begin,new_stop=max(begin,left),min(stop,right)
    if (new_begin,new_stop)==(begin,stop) or new_stop<=new_begin:return None
    quiet_tail=None
    if tolerance is None:
        tolerance=SPEECH_SPAN_CLIP_SECONDS
        # A word timestamp can include a trailing breath. Trim only the
        # conditioning span, never the source words or playback placement.
        if (_units.non_english_source(cue.get('language')) and right-left>=1.
                and new_stop-new_begin>=max(.65,.7*(stop-begin))
                and not any(t['speaker']!=label and t['start']<max(stop,right)
                            and t['end']>min(begin,left) for t in turns)):
            tolerance=.25
        # For a short isolated YouTube word, discard only measured silence
        # beyond the normal allowance. Keep the source words and clock intact.
        elif (neighbor_cues and origin is not None and vocal_stem is not None
                and _units.non_english_source(cue.get('language')) and cue.get('basis')=='audio'
                and len(cue['words'])==1 and begin==cue['start'] and stop==cue['end']
                and (cue.get('probability') or 0)>=.6 and not any(cue.get(k) for k in (
                    'unclear','overlapped','turn_overlap','overlap_relaxed','overlap_intervals','singing','nonverbal'))
                and left<=begin and right-left>=1. and tolerance<stop-right<=.25
                and right-begin>=max(.4,.7*(right+tolerance-begin))
                and not any(t is not holders[0] and t['start']<stop and t['end']>left for t in turns)
                and not any(c['id']!=cue['id'] and c['start']<stop and c['end']>left for c in neighbor_cues)
                and not any(a<stop and b>left for c in neighbor_cues for a,b in c.get('overlap_intervals') or ())
                and _quiet_reply_extension(right+tolerance,stop,origin,vocal_stem,rate)):
            quiet_tail=[right+tolerance,stop]
            stop=right+tolerance
    if new_begin-begin>tolerance+1e-9 or stop-new_stop>tolerance+1e-9:return None
    record={'from':[begin,stop],'to':[new_begin,new_stop],'turn':[left,right],'tolerance':tolerance}
    if quiet_tail:record['quiet_tail']=quiet_tail
    cue['speech_start'],cue['speech_end']=new_begin,new_stop
    cue['speech_span_clipped']=record
    return record


def line_reference_plan(cue,speech_regions,*,origin,end,rate,limit,allow_extension=True,neighbor_cues=()):
    """A source-only span plan; labels describe raw turns, never accepted actor identity.

    The cue's word span bounds its own speech and selects its dominant raw label.
    Short references may extend only within ONE continuous turn of that label,
    stopping at every other-label turn; merged local labels forbid extension.
    Changed spans use reference-only conditioning because their complete ASR is unavailable.
    """
    begin=max(float(cue['start']),float(cue.get('speech_start') or cue['start']))
    stop=min(float(cue['end']),float(cue.get('speech_end') or cue['end']))
    if not all(math.isfinite(x) for x in (begin,stop,origin,end,limit)) or not origin<=begin<stop<=end:
        raise ValueError('reference_invalid_source_span')
    if cue.get('overlapped') or cue.get('turn_overlap') is True:
        raise ValueError('reference_overlapping_dialogue')
    dominant=dominant_reference_label(cue,speech_regions)
    turns=[t for t in speech_regions if min(float(t['end']),stop)>max(float(t['start']),begin)]
    labels={t.get('speaker') for t in turns}
    if not labels or None in labels:
        raise ValueError('reference_not_one_raw_speaker')
    a=math.ceil((begin-origin)*rate-1e-7);b=math.floor((stop-origin)*rate+1e-7)
    own=(a,b)
    cap=math.floor(float(limit)*rate);minimum=math.ceil(rate)
    if labels!={dominant}:
        # A sub-threshold overlap must not create a new whole-cue veto. Cut a
        # clean contiguous subset, without crossing any other raw speaker turn.
        clean=[]
        for label in (dominant,):
            pieces=[(begin,stop)]
            for other in turns:
                if other.get('speaker')==label:continue
                left,right=float(other['start']),float(other['end'])
                kept=[]
                for low,high in pieces:
                    if right<=low or left>=high:kept.append((low,high));continue
                    if left>low:kept.append((low,left))
                    if right<high:kept.append((right,high))
                pieces=kept
            for low,high in pieces:
                if not any(t.get('speaker')==label and min(high,float(t['end']))>max(low,float(t['start'])) for t in turns):continue
                x,y=inward_sample_span(low,high,origin,rate)
                if y-x>=minimum:clean.append((x,y))
        if not clean:raise ValueError('reference_too_short')
        a,b=min(clean,key=lambda span:(-(span[1]-span[0]),span[0]))
        # After a speaker change, a short overlapping lead-in can sound like
        # the previous actor. Prefer a long, uninterrupted second turn when
        # the same raw speaker resumes alone after a clear pause.
        if a>own[0] and _units.non_english_source(cue.get('language')):
            spans=sorted((max(a,math.ceil((float(t['start'])-origin)*rate-1e-7)),
                          min(b,math.floor((float(t['end'])-origin)*rate+1e-7)))
                         for t in turns if t['speaker']==dominant)
            spans=[(x,y) for x,y in spans if x<y]
            if len(spans)==2:
                (x,y),(u,v)=spans
                if x==a and y-x<.8*rate and u-y>=.4*rate and v-u>=1.75*rate:
                    a,b=u,v
    b=min(b,a+cap)
    raw_turn=None
    if b-a<minimum:
        if cap<minimum or not allow_extension:raise ValueError('reference_too_short')
        containers=[t for t in turns if t.get('speaker')==dominant
                    and float(t['start'])<=begin and float(t['end'])>=stop]
        candidates=[]
        for turn in containers:
            lo=max(origin,float(turn['start']));hi=min(end,float(turn['end']))
            for other in speech_regions:
                if other.get('speaker')==turn['speaker']:continue
                left,right=float(other['start']),float(other['end'])
                if right<=begin:lo=max(lo,right)
                elif left>=stop:hi=min(hi,left)
                elif min(right,hi)>max(left,lo):lo=hi
            low,high=inward_sample_span(lo,hi,origin,rate)
            if high-low<minimum:continue
            need=minimum-(b-a)
            x=max(low,a-need//2);y=min(high,x+minimum)
            x=max(low,y-minimum)
            # One raw label can span a rapid exchange. When the same solo
            # turn has room, put the extra audio on the side away from
            # neighboring words. Never shorten the line or leave the turn.
            if neighbor_cues:
                clean_low,clean_high=low,high
                for neighbor in neighbor_cues:
                    if neighbor['id']==cue['id']:continue
                    if neighbor['end']<=begin:
                        clean_low=max(clean_low,math.ceil((neighbor['end']-origin)*rate-1e-7))
                    elif neighbor['start']>=stop:
                        clean_high=min(clean_high,math.floor((neighbor['start']-origin)*rate+1e-7))
                    else:
                        clean_high=clean_low
                        break
                if clean_high-clean_low>=minimum:
                    left=max(clean_low,min(x,clean_high-minimum))
                    right=left+minimum
                    if left!=x and left<=a and right>=b and not any(start<origin+right/rate and origin+left/rate<stop_at
                            for row in neighbor_cues for start,stop_at in row.get('overlap_intervals') or ()):
                        x,y=left,right
            if x<=a and y>=b and y-x>=minimum:
                candidates.append((a-x+y-b,x,y,turn))
        if not candidates:raise ValueError('reference_too_short')
        _,a,b,turn=min(candidates,key=lambda item:(item[0],item[1],str(item[3]['speaker'])))
        raw_turn={k:turn[k] for k in ('start','end','speaker')}
    if b-a<minimum:raise ValueError('reference_too_short')
    interval=[origin+a/rate,origin+b/rate]
    reference_labels={t.get('speaker') for t in speech_regions
                      if min(float(t['end']),interval[1])>max(float(t['start']),interval[0])}
    if reference_labels!={dominant}:raise ValueError('reference_not_one_raw_speaker')
    exact=(begin==float(cue['start']) and stop==float(cue['end']) and (a,b)==own)
    basis=('reference-only-unclear' if cue.get('unclear') else
           'exact-cue-asr' if exact else 'reference-only-expanded-or-trimmed')
    return {'version':LINE_REFERENCE_VERSION,'cue_id':cue['id'],'cue_speech_span':[begin,stop],
            'source_interval':interval,'raw_turn':raw_turn,'transcript_basis':basis,
            'reference_text':cue['text'] if basis=='exact-cue-asr' else '', 'sample_span':[a,b]}


def make_line_reference(speech,cue,speech_regions,origin,rate,path,*,limit,allow_extension=True,neighbor_cues=(),verify_edges=None):
    """Write one untouched channel from this cue's isolated speech stem."""
    import numpy as np
    import soundfile as sf
    try:
        plan=line_reference_plan(cue,speech_regions,origin=origin,end=origin+len(speech)/rate,rate=rate,limit=limit,
                                 allow_extension=allow_extension,neighbor_cues=neighbor_cues)
    except ValueError as exc:
        if not (str(exc)=='reference_too_short' and allow_extension and limit>=1 and neighbor_cues
                and cue.get('language') in ('ru','rus')):
            raise
        plan=quiet_own_plan(cue,speech_regions,neighbor_cues,speech,origin,rate,verify_edges=verify_edges)
        if plan is None or plan['sample_span'][1]-plan['sample_span'][0] > limit*rate:
            raise
    # The diarizer can merge both sides of an exchange into one turn.
    # Never clone a short YouTube response from another line's syllables,
    # even if the raw label is identical and the plan has no cleaner cut.
    if neighbor_cues and plan.get('raw_turn') and _units.non_english_source(cue.get('language')):
        lo,hi = plan['source_interval']
        if any(row['id']!=cue['id'] and row['start']<hi-1/rate and row['end']>lo+1/rate
               for row in neighbor_cues):
            raise ValueError('reference_too_short')
    a,b=plan['sample_span'];excerpt=speech[a:b]
    if not np.all(np.isfinite(excerpt)):raise ValueError('reference_nonfinite_audio')
    channel=int(np.argmax(np.sum(np.square(excerpt,dtype=np.float64),axis=0)))
    audio=excerpt[:,channel]
    checked=validate_reference_audio(audio,rate,limit=limit)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    sf.write(path,audio,rate,subtype='FLOAT')
    return {'text':plan['reference_text'],'intervals':[plan['source_interval']],
            'seconds':checked['seconds'],'channel':channel,'line_reference':plan}


def _periodic_pitch(samples, rate, *, track=None):
    """Estimate pitch from repeating low harmonics when the first tracker follows an overtone."""
    import numpy as np
    from scipy.signal import butter, resample_poly, sosfilt
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if len(data) < rate * .28:
        return None
    x = resample_poly(data, 8000, rate)
    x = sosfilt(butter(3, [70, 900], btype='bandpass', fs=8000, output='sos'), x)
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::120].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    energy = (frames ** 2).sum(axis=1)
    active = energy > max(1e-5, np.quantile(energy, .90) * .025)
    frames = frames[active]
    if len(frames) < 12:
        return None
    # Normalize by the energy actually shared at each lag. The first strong
    # peak avoids treating two periods as a single cycle.
    power = np.abs(np.fft.rfft(frames, 1024, axis=1)) ** 2
    corr = np.fft.irfft(power, 1024, axis=1)[:, :119]
    sums = np.pad(np.cumsum(frames ** 2, axis=1), [(0, 0), (1, 0)])
    lag = np.arange(corr.shape[1])
    corr *= 2 / (sums[:, 400-lag] + sums[:, 400, None] - sums[:, lag] + 1e-9)
    peaks = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] > corr[:, 2:])
    score = corr[:, 1:-1] * peaks
    score[:, :19] = 0
    strength = score.max(axis=1)
    best = np.argmax(score >= np.maximum(.67, .9 * strength[:, None]), axis=1) + 1
    voiced = best[strength >= .67]
    if len(voiced) < max(10, len(frames) * .22):
        return None
    if track is not None:
        track.extend(zip(.025 + .015*np.flatnonzero(active)[strength >= .67], 8000/voiced))
    return round(float(np.median(8000 / voiced)), 1)


def retry_pitch_donors(cues, refused, picks, usable, turns, speech, origin, rate):
    """A second pitch comparison on separated vocals. Only rescue a nearby, unambiguous raw speaker."""
    targets = [c for c in cues if c['id'] not in picks and
               refused.get(c['id']) in ('reference_too_short', 'reference_not_one_raw_speaker')
               and not (c.get('unclear') or c.get('overlapped') or c.get('turn_overlap') or c.get('overlap_relaxed'))
               and .28 <= c['end'] - c['start'] <= 3]
    if not targets:
        return {}
    originals = {c['id']: c for c in cues}
    def measured(c):
        start, stop = (c.get('line_reference') or {}).get('source_interval') or (c['start'], c['end'])
        a = max(0, round((start-origin)*rate))
        b = min(len(speech), round((stop-origin)*rate), a+rate*6)
        return dict(c, f0_median_hz=_periodic_pitch(speech[a:b], rate))
    donors = [c for c in cues if c['id'] not in refused and not c.get('unclear')
              and not c.get('overlap_relaxed') and usable(c)
              and any(max(t['start']-c['end'], c['start']-t['end']) <= 8 for t in targets)]
    if not donors:
        return {}
    candidates = [measured(c) for c in targets + donors]
    reliable = [c for c in candidates if c['f0_median_hz']]
    result = choose_pure_reference_donors(reliable, set(refused), usable, turns, max_gap=8, strict=True)
    proof = {}
    for key, pick in result.items():
        if not pick['same_raw_label']:
            continue
        donor = pick['donor']
        original = originals[key]
        # Reject a winner with only a sliver of support or two voices sharing the line.
        try:
            speaker = dominant_reference_label(original, turns)
        except ValueError:
            continue
        span = original['end'] - original['start']
        support = [max(0, min(t['end'],original['end']) - max(t['start'],original['start']))
                   for t in turns if t['speaker'] == speaker]
        if max(support, default=0) < .65 * span:
            continue
        probe = next(c for c in reliable if c['id']==key)
        # Neither a label nor a pitch alone is enough for a second chance.
        if abs(12*math.log2(probe['f0_median_hz']/donor['f0_median_hz'])) > 5:
            continue
        picks[key] = dict(pick, donor=originals[donor['id']])
        proof[key] = dict(donor=donor['id'], probe_hz=probe['f0_median_hz'], donor_hz=donor['f0_median_hz'])
    return proof


def short_turn_probe(cue, turns, cues, label):
    """Recover the onset recognized by the speaker detector for matching only.

    The renderer still gets an independently admitted full-length reference.
    Do not extend across another cue, another turn or a competing label.
    """
    a,b=cue['start'],cue['end']
    if not label or b-a>=1 or cue.get('overlap_relaxed') or cue.get('overlap_intervals'):
        return a,b
    inside=[t for t in turns if t['start']<b and t['end']>a]
    if len(inside)!=1 or inside[0]['speaker']!=label:return a,b
    t=inside[0]
    if min(b,t['end'])-max(a,t['start']) < .6*(b-a):return a,b
    lo,hi=min(a,t['start']),max(b,t['end'])
    if hi-lo>1.25 or a-lo>.25 or hi-b>.25:return a,b
    if any(lo<t['end'] and t['start']<hi and t is not inside[0] for t in turns):return a,b
    if any(lo<c['end'] and c['start']<hi and c['id']!=cue['id'] for c in cues):return a,b
    return lo,hi


def _song_bed_levels(background, rate, origin, start, end):
    """Lower quintile and median energy of the existing bed in 100 ms blocks."""
    import numpy as np
    step = max(1, round(rate * .1))
    audio = background[max(0, round((start-origin)*rate)):max(0, round((end-origin)*rate))]
    count = len(audio) // step
    if not count:
        return None
    blocks = np.asarray(audio[:count*step], dtype=np.float32).reshape(count, -1)
    power = np.mean(blocks * blocks, axis=1)
    return tuple(round(float(db), 1) for db in 10*np.log10(1e-12 + np.percentile(power, [20, 50])))


def protect_song_phrases(cues, evidence, *, background=None, rate=None, origin=0., phrase_events=None, mix_events=None):
    """Keep a sung phrase intact across fragmented recognition results.

    The event model hears isolated vocals. Inspect the already separated bed
    only near singing. A loud bed alone never identifies a song.
    """
    from functools import lru_cache
    from .nonverbal import ROCK_LABELS, SING_LABELS, SING_LABEL_MIN, _events_dict

    anchors = [i for i, c in enumerate(cues)
               if c.get('nonverbal') in ('singing_label', 'singing_held_note', 'chant_monotone')]
    def record(i):
        return evidence.get(cues[i]['id']) or {}

    def features(i):
        return record(i).get('features') or {}

    @lru_cache(maxsize=None)
    def labels(i):
        ev, _ = _events_dict(record(i).get('events'))
        return ev.get('Speech'), max(ev.get(k, 0.) for k in SING_LABELS), ev.get('Music', 0.)

    def eligible(i):
        speech, song, _ = labels(i)
        return (not cues[i].get('unclear') and speech is not None and speech < .65
                and not (song >= SING_LABEL_MIN and speech >= .46))  # foreground speech over choir

    def backed(i):
        if background is None:
            return False
        row, c = record(i), cues[i]
        if 'song_bed_db' not in row:
            row['song_bed_db'] = _song_bed_levels(background, rate, origin, c['start'], c['end'])
        levels = row['song_bed_db']
        voice = features(i).get('rms_active_db')
        return (levels is not None and voice is not None and levels[0] >= voice - 26
                and levels[1] >= voice - 20)

    def melodic(i):
        # Most syllables have a steady portion. Require individual acoustic
        # support even between two confident singers, especially for speech.
        f = features(i)
        s, v, _ = labels(i)
        share = f.get('tone_share') or 0.
        run = f.get('tone_run_s') or 0.
        if s >= .45:
            return ((share >= .6 and run >= .2) or
                    (share >= .45 and run >= .3 and (f.get('longest_held_note_s') or 0) >= .16
                     and (f.get('voiced_fraction') or 0) >= .55))
        if s >= .35 and cues[i]['end'] - cues[i]['start'] > .35 and run < .2:
            return False
        return (v >= .05 or (share >= .5 and run >= .2)
                or (v >= .02 and cues[i]['end'] - cues[i]['start'] <= .35))

    def keep(indices, rule):
        for i in indices:
            cues[i].update(unclear=True, nonverbal='singing_continuation')
            record(i).update(reason='singing_continuation', song_rule=rule)

    def mix_labels(spans):
        """Labels of the original mix per span, {} for an unusable row. A failed or incomplete check gives []: dub normally."""
        from .process import Cancelled
        try:
            rows = []
            for events in mix_events(spans) or ():
                ev, _ = _events_dict(events)
                usable = events and len(ev) == len(events) and all(0. <= v <= 1. for v in ev.values())
                rows.append(ev if usable else {})
        except (Cancelled, ResourceYield):
            raise
        except (MovieConfigurationError, MovieContentFallback, OSError, RuntimeError, ValueError, TypeError) as exc:
            import logging
            logging.getLogger(__name__).warning('Song mix check failed: %s', type(exc).__name__)
            return []
        return rows if len(rows) == len(spans) else []

    # A short sung pickup can be the only recognized lyric in a scene.
    # Require a sustained melodic run, a singing event and an independently
    # audible accompaniment. Do not grow this decision into adjacent speech.
    for i,cue in enumerate(cues):
        if cue.get('language') not in ('ru','rus') or cue.get('unclear'):
            continue
        f=features(i)
        # A sung line can begin or end a window with no neighbouring
        # song label. Require independent accompaniment and a long held
        # note or exceptionally sustained melodic motion in the vocal.
        duration=cue['end']-cue['start']
        spoken,sung,music=labels(i)
        run=f.get('tone_run_s') or 0
        note=f.get('longest_held_note_s') or 0
        voiced=f.get('voiced_fraction') or 0
        if (duration>=1.4 and spoken is not None and sung>=.06 and music>=.10 and run>=.4
                and ((spoken<=.17 and ((note>=.26 and voiced>=.45) or (run>=.65 and sung>=.08 and voiced>=.30 and note>=.10)))
                     or (duration>=3 and spoken<=.32 and note>=.5 and voiced>=.70))
                and backed(i)):
            keep([i], 'sustained_song')
            continue
        if ((f.get('tone_run_s') or 0) < .6 or (f.get('tone_share') or 0) < .75
                or (f.get('longest_held_note_s') or 0) < .25
                or (f.get('voiced_fraction') or 0) < .60):
            continue
        if (spoken is not None and spoken < .25 and sung >= .04 and music >= .10 and backed(i)):
            keep([i], 'isolated_melodic_phrase')

    # Two separated melodic fragments may each sound like speech once
    # the accompaniment is removed. Recheck the entire phrase in the mix.
    # Require independent vocal evidence on BOTH sides. Do not extend the
    # verdict to adjacent dialogue or through an already protected cue.
    if mix_events is not None:
        def possible_lyric(i):
            speech, song, music = labels(i)
            f = features(i)
            return (cues[i].get('language') in ('ru','rus') and eligible(i)
                    and speech < .43 and song >= .015 and music >= .04
                    and (f.get('tone_run_s') or 0.) >= .30
                    and (f.get('tone_share') or 0.) >= .30)
        pairs = [(i,i+1) for i in range(len(cues)-1)
                 if 0 <= cues[i+1]['start'] - cues[i]['end'] <= 2.5
                 and 2 <= cues[i+1]['end'] - cues[i]['start'] <= 10
                 and possible_lyric(i) and possible_lyric(i+1)]
        if pairs:
            spans = [[cues[a]['start']-origin, cues[b]['end']-origin] for a,b in pairs]
            for pair, ev in zip(pairs, mix_labels(spans)):
                music, speech = ev.get('Music',0.), ev.get('Speech',1.)
                if (music >= .4 and speech < .38 and music >= speech + .14
                        and max(ev.get(k,0.) for k in SING_LABELS) >= .03):
                    keep(pair, 'melodic_pair_in_mix')

    # An isolated singer can be classified as ordinary speech throughout.
    # Require repeated, rhythmically aligned words AND an independent beat
    # in the accompaniment. Grow only through connected, backed vocal cues.
    from .chorus import scored_repeat, metered_stanzas, chanted_words, spaced_words, steady_beat, struck_bed
    for verse in metered_stanzas(cues,evidence):
        if all(eligible(i) and backed(i) for i in verse):
            keep(verse,'metered_verse')
    repeat = scored_repeat(cues, background, rate, origin)
    if repeat:
        def supported_voice(i):
            f = features(i)
            return (i in locked and not cues[i].get('unclear') and backed(i)
                    and (f.get('tone_run_s') or 0.) >= .15 and (f.get('tone_share') or 0.) >= .22)
        start, stop, locked, period = repeat
        chorus = [i for i,c in enumerate(cues) if c['end'] > start and c['start'] <= stop and supported_voice(i)]
        if chorus and sum(cues[i]['end']-cues[i]['start'] for i in chorus) >= 3:
            last = max(chorus)
            if (last+1 < len(cues) and not cues[last+1].get('unclear') and backed(last+1)
                    and cues[last+1]['start']-cues[last]['end'] <= .08
                    and not cues[last]['text'].rstrip().endswith(('.', '?', '!'))
                    and cues[last+1]['text'][:1].islower()
                    and cues[last+1]['end']-cues[last+1]['start'] <= 1
                    and (features(last+1).get('tone_run_s') or 0.) >= .18):
                chorus.append(last+1)
            for direction in (-1,1):
                edge = min(chorus) if direction < 0 else max(chorus)
                while 0 <= edge+direction < len(cues):
                    other = edge+direction
                    adjacent = cues[max(edge,other)]['start']-cues[min(edge,other)]['end']
                    if adjacent > .65:
                        break
                    if not supported_voice(other) or not start-2*period <= cues[other]['start'] <= stop+2*period:
                        # Carry a single run-on lyric split at a breath if
                        # the accompaniment drops out on its final syllables.
                        if (direction > 0 and adjacent <= .12 and other in locked
                                and not cues[other].get('unclear') and cues[other]['text'][:1].islower()
                                and not cues[edge]['text'].rstrip().endswith(('.', '?', '!'))
                                and cues[other]['end']-cues[other]['start'] <= 1.3
                                and (features(other).get('tone_run_s') or 0.) >= .2):
                            chorus.append(other)
                        break
                    chorus.append(other)
                    edge = other
            keep(chorus, 'rhythmic_refrain')

    # Shouted or rapped lyrics hold no note, and sound like speech once
    # isolated. Ask the original mix, but only about a loud, erratic voice
    # level with its accompaniment, or a word chanted on its beat. Every cue
    # is judged on its own audio. Only a long shouted line may be uncertain,
    # and then two sung lines must follow or precede it on a steady beat.
    # Without a measurable beat, both must follow it with a rock band
    # audible, and the second must be clearly sung. People also shout and
    # repeat themselves over rock, so a lyric always needs a vocal label.
    def check_lyrics_in_mix():
        if mix_events is None or background is None:
            return

        def level_with_bed(i):
            if cues[i].get('language') not in ('ru','rus') or not eligible(i) or not backed(i):
                return False
            voice, levels = features(i).get('rms_active_db'), record(i).get('song_bed_db')
            return (voice is not None and levels is not None and math.isfinite(voice)
                    and levels[1] >= voice - 12)

        def in_window(i):
            # A cue cut off at the window edge cannot be judged on its own audio.
            return (cues[i]['start'] >= origin - .05
                    and cues[i]['end'] <= origin + len(background)/rate + .05)

        def shouted(i):
            f, duration = features(i), cues[i]['end'] - cues[i]['start']
            return (duration >= 3 and (f.get('rms_active_db') or -99.) >= -24
                    and (f.get('pitch_range_semitones') or 0.) >= 14
                    and (f.get('jumps') or 0) >= 4 * duration
                    and (f.get('tone_run_s') or 0.) >= .25 and (f.get('voiced_fraction') or 0.) >= .25
                    and max(labels(i)[1:]) >= .04 and level_with_bed(i))

        def continues(i):
            speech, song, music = labels(i)
            return level_with_bed(i) and speech < .45 and song >= .02 and music + song >= .1

        def connected(starts, accept, rest=1):
            # `rest` is the longest pause after the first connected line.
            found = list(starts)
            for first in starts:
                for step in (-1, 1):
                    i = first + step
                    while (0 <= i < len(cues) and i not in found and accept(i)
                           and cues[max(i, i-step)]['start'] - cues[min(i, i-step)]['end']
                           <= (1 if i-step == first else rest)):
                        found.append(i)
                        i += step
            return found

        def mix_scores(ev):
            # Only the top labels are returned: a missing one is below them all.
            return (ev.get('Music', 0.), ev.get('Speech', min(ev.values(), default=1.)),
                    max(ev.get(k, 0.) for k in (*SING_LABELS, 'Rapping')),
                    max(ev.get(k, 0.) for k in ROCK_LABELS))

        def song_in_mix(music, speech, voice, band):
            # Low speech alone can be a shout buried under a loud score.
            return music >= .5 and speech < .2 and music >= speech + .35 and voice >= .03

        def lyric_in_mix(music, speech, voice, band):
            # Weaker: never counts without other evidence beside it.
            return music >= .4 and speech < .3 and music >= 1.6 * speech and voice >= .03

        def faint_lyric_with_band(music, speech, voice, band):
            # Only for lines after an uncertain one off the beat, judged together.
            return music >= .4 and speech < .3 and music >= 1.6 * speech and voice >= .02 and band >= .02

        def uncertain_in_mix(music, speech, voice, band):
            return music >= .4 and speech < .4 and music >= speech + .1 and voice > 0

        def hinted(i):
            _, song, music = labels(i)
            return song >= .02 and music + song >= .1

        def music_between(i):
            # The accompaniment must not stop in the rest after a line. Same limits as within one.
            levels = _song_bed_levels(background, rate, origin, cues[i]['end'], cues[i+1]['start'])
            voice = max(features(j)['rms_active_db'] for j in (i, i+1))
            return levels is None or (levels[0] >= voice - 26 and levels[1] >= voice - 20)

        def soft(i):
            # Too faint for a hint, but some singer is heard with the music.
            _, song, music = labels(i)
            return song > 0 and music + song >= .1

        def confirmed_singing(i):
            return cues[i].get('unclear') and cues[i].get('nonverbal') in (
                'singing_label', 'singing_held_note', 'chant_monotone', 'singing_continuation')

        def unbroken(indices):
            runs = []
            for i in indices:
                if not runs or runs[-1][-1] != i-1 or cues[i]['start'] - cues[i-1]['end'] > 2.5:
                    runs.append([])
                runs[-1].append(i)
            return runs

        def accompanied(chain):
            # A confirmed line is not judged again. It only needs its music.
            return (all(backed(i) if confirmed_singing(i) else level_with_bed(i) for i in chain)
                    and all(music_between(i) for i in chain[:-1]))

        def song_chains():
            """Connected lines that may be one song, as (lines to judge, fewest that must fit in the batch)."""
            # Compare labels first, so that ordinary dialogue never measures the bed.
            lines = [i for i in range(len(cues))
                     if cues[i].get('language') in ('ru','rus') and eligible(i) and in_window(i)]
            found, settled, skipped = [], set(), {}
            for run in unbroken(lines):
                hints = [i for i in run if hinted(i)]
                if not any(i+1 in hints and i+2 in hints for i in hints):
                    continue
                chain = range(hints[0], hints[-1]+1)
                if len(chain) < 4:
                    continue
                settled.update(chain)
                if accompanied(chain):
                    found.append((chain, 4))
                else:
                    skipped.update(dict.fromkeys(chain, 'accompaniment'))
            # Weaker evidence comes last, so it never takes room from the above.
            # Hints may alternate with single soft lines, but only beside singing
            # that is already confirmed. Three lines need a soft fourth. This
            # only selects what to measure: every line is judged in the mix.
            for run in unbroken([i for i in range(len(cues)) if i in lines or confirmed_singing(i)]):
                groups = []
                for i in run:
                    if confirmed_singing(i) or hinted(i):
                        if not groups or i - groups[-1][-1] > 2:
                            groups.append([])
                        groups[-1].append(i)
                for group in groups:
                    chain = list(range(group[0], group[-1]+1))
                    sung = any(confirmed_singing(i) for i in group)
                    if len(group) < 3 or not (sung or len(chain) == 3):
                        continue
                    if len(chain) == 3:
                        edges = [i for i in (chain[0]-1, chain[-1]+1) if i in run and soft(i)]
                        if not edges:
                            skipped.update(dict.fromkeys(chain, 'too_short'))
                            continue
                        chain = sorted([*chain, max(edges, key=lambda i: labels(i)[1])])
                    # Confirmed lines keep their decision and are not measured.
                    parts = [part for part in unbroken([i for i in chain if not confirmed_singing(i)])
                             if settled.isdisjoint(part) and any(soft(i) for i in part)]
                    if not parts:
                        continue
                    if accompanied(chain):
                        found.extend((part, 1 if sung else 4) for part in parts)
                    else:
                        skipped.update(dict.fromkeys(chain, 'accompaniment'))
            judged = {i for chain, _ in found for i in chain}
            for i in lines:
                if i not in judged and hinted(i):
                    record(i)['song_chain_skipped'] = skipped.get(i, 'too_few_hints')
            return found

        def sung_throughout(rows):
            # Measured in the mix of two unrelated songs, with 250 ms around each
            # line: music .45-.56, speech .06-.18, singing .02-.04. Talking over
            # music is near .48, .49, 0. One line outside the limits rejects all.
            return (all(music >= .44 and speech < .2 and singing >= .015 for music, speech, singing in rows)
                    and 4*sum(singing >= .025 for _, _, singing in rows) >= 3*len(rows))

        def beside_lyrics(chain):
            # Exactly three hints, directly before or after two or more
            # confirmed lyrics. Chants in between are fine, but never count.
            if len(chain) != 3 or not all(hinted(i) for i in chain):
                return False
            linked = next(run for run in unbroken([i for i in range(len(cues)) if i in chain or confirmed_singing(i)])
                          if chain[0] in run)
            if any(sum(cues[i]['nonverbal'] != 'chant_monotone' for i in side) >= 2
                   for side in ([i for i in linked if i < chain[0]], [i for i in linked if i > chain[-1]])):
                return True

            def bridged(edge, step):
                # One longer rest may follow the adjoining lyric, but only when a
                # confirmed chant leads from it to a second lyric. These are the
                # very next cues, and the music must continue all the way.
                near, chant, far = path = [edge + step*n for n in (1, 2, 3)]
                if near not in linked or not 0 <= far < len(cues) or not all(confirmed_singing(i) for i in path):
                    return False
                if [cues[i]['nonverbal'] == 'chant_monotone' for i in path] != [False, True, False]:
                    return False

                def rest(a, b):
                    return cues[max(a, b)]['start'] - cues[min(a, b)]['end']
                return (rest(near, chant) <= 3.5 and rest(chant, far) <= 2.5
                        and all(in_window(i) and backed(i) for i in path)
                        and all(music_between(min(i, i+step)) for i in (edge, near, chant)))
            return bridged(chain[0], -1) or bridged(chain[-1], 1)

        def sung_beside_lyrics(lines):
            # One of the three lines may be faint, but then every piece needs
            # clearer music and less speech than in a longer chain.
            return (all(music >= .48 and speech <= .12 and singing >= .015
                        for rows in lines for music, speech, singing in rows)
                    and sum(all(singing >= .025 for _, _, singing in rows) for rows in lines) >= 2)

        leads = [i for i in range(len(cues)) if shouted(i)]
        chanted = set()
        for run, step in chanted_words(cues):
            run = [i for i in run if cues[i].get('language') in ('ru','rus') and eligible(i) and backed(i)]
            if run and steady_beat(background, rate, origin, cues[run[0]]['start'], cues[run[-1]]['end'], step):
                chanted.update(run)
        spaced = [run for run in spaced_words(cues)
                  if all(cues[i].get('language') in ('ru','rus') and eligible(i) and backed(i) for i in run)
                  and struck_bed(background, rate, origin, cues[run[0]]['start'], cues[run[-1]]['end'])]
        chains = song_chains()
        # Decided before this check protects any line, so it cannot confirm itself.
        attached = [list(chain) for chain, _ in chains if beside_lyrics(chain)]
        if not leads and not chanted and not spaced and not chains:
            return
        on_beat = [i for i in leads if steady_beat(background, rate, origin, cues[i]['start'], cues[i]['end'])]
        off_beat = [[i, i+1, i+2] for i in leads if i not in on_beat and i+2 in connected([i], continues, 2.5)
                    and struck_bed(background, rate, origin, cues[i]['start'], cues[i]['end'])]
        # Check long cues in pieces, so a song cannot hide a spoken half.
        # One batch of at most 12 pieces. Anything beyond it is dubbed.
        # Groups come last, and are only worth checking whole.
        spans, pieces = [], {}
        single = sorted({*connected([*leads, *chanted], continues), *connected([*on_beat, *chanted], continues, 2.5)})
        for group in [*([i] for i in single), *off_beat, *spaced]:
            group = [i for i in group if i not in pieces]
            counts = [math.ceil((cues[i]['end'] - cues[i]['start']) / 6) for i in group]
            if len(spans) + sum(counts) > 12 or not all(in_window(i) for i in group):
                continue
            for i, count in zip(group, counts):
                start = max(0., cues[i]['start']-origin)
                duration = min(len(background)/rate, cues[i]['end']-origin) - start
                pieces[i] = range(len(spans), len(spans) + count)
                spans.extend([start + duration*n/count, start + duration*(n+1)/count] for n in range(count))
        # Chains only use the room left in the batch. They need pieces of their
        # own, since their limits were measured with 250 ms around each line.
        # Lines that no longer fit are not judged, and are dubbed.
        chain_pieces = []
        for chain, fewest in chains:
            found, extra = {}, []
            for i in chain:
                start = max(0., cues[i]['start']-origin-.25)
                duration = min(len(background)/rate, cues[i]['end']-origin+.25) - start
                count = math.ceil(duration / 6)
                if len(spans) + len(extra) + count > 12:
                    break
                first = len(spans) + len(extra)
                found[i] = range(first, first + count)
                extra.extend([start + duration*n/count, start + duration*(n+1)/count] for n in range(count))
            if len(found) >= fewest:
                spans.extend(extra)
                chain_pieces.append(found)
            else:
                found = {}
            for i in chain:
                if i in found:
                    record(i).pop('song_chain_skipped', None)
                else:
                    record(i)['song_chain_skipped'] = 'no_room'
        if not spans:
            return
        heard = mix_labels(spans)
        scores = [mix_scores(ev) for ev in heard]
        if not scores:
            return
        for i, rows in pieces.items():
            record(i)['song_mix_scores'] = [list(scores[n][:3]) for n in rows]  # music, speech, voice
            record(i)['song_mix_band'] = [scores[n][3] for n in rows]

        def passing(rule):
            return {i for i, rows in pieces.items() if all(rule(*scores[n]) for n in rows)}

        confirmed = passing(song_in_mix)
        keep(connected([i for i in leads if i in confirmed], confirmed.__contains__), 'shouted_lyrics_in_mix')

        # In a dense mix a lyric can score like speech over music. A long
        # line, uncertain in every one of its pieces, needs two sung lines
        # connected to it. A single uncertain window is always dubbed.
        lyrics = confirmed | passing(lyric_in_mix)
        uncertain = {i for i in passing(uncertain_in_mix) if len(pieces[i]) >= 2}
        passages = [connected([i], lyrics.__contains__, 2.5) for i in on_beat if i in lyrics | uncertain]
        passages = [p for p in passages if sum(i in lyrics for i in p) >= 2]
        # A chant repeats itself, and has already matched the beat.
        passages += [connected([i], lyrics.__contains__, 2.5) for i in sorted(chanted & lyrics)]
        for passage in passages:
            keep([i for i in passage if not cues[i].get('unclear')], 'lyrics_on_beat')

        # No beat was measured. Require some singer in every piece, the band
        # itself in both lines after the uncertain one, and an unmistakable
        # singer in the second. The first may be fainter than a lyric on its
        # own, but then the second must make up for it in their mean.
        banded = passing(faint_lyric_with_band)
        for lead, *after in off_beat:
            if lead not in uncertain or not banded.issuperset(after):
                continue
            voices = [scores[n][2] for i in after for n in pieces[i]]
            if (all(scores[n][2] > 0 for n in pieces[lead])
                    and all(scores[n][2] >= .08 for n in pieces[after[-1]])
                    and sum(voices) >= .06 * len(voices)):
                keep([i for i in (lead, *after) if not cues[i].get('unclear')], 'lyrics_with_band')
        # A word repeated with rests stands or falls as a whole.
        for run in spaced:
            if lyrics.issuperset(run):
                keep([i for i in run if not cues[i].get('unclear')], 'spaced_refrain')
        # A chain of soft or rapped lines stands or falls as a whole too. Only
        # the singing label itself was measured, so no other voice counts.
        for found in chain_pieces:
            rows = {i: [[*scores[n][:2], heard[n].get('Singing', 0.)] for n in ns] for i, ns in found.items()}
            for i in found:
                record(i)['song_chain_scores'] = rows[i]  # music, speech, singing
            if (sung_throughout([row for line in rows.values() for row in line])
                    or (list(found) in attached and sung_beside_lyrics(rows.values()))):
                keep([i for i in found if not cues[i].get('unclear')], 'song_chain_in_mix')

    # Every isolated line of a theatrical singer can sound like speech, so no
    # rule above considers it. Judge the whole passage in one more batch.
    def check_sung_passage():
        if mix_events is None or background is None or not rate:
            return
        from .sung_passage import (bridge_lines, bridged_in_mix, context_spans, passage_slices, sung_in_context,
                                   sung_lines)
        # Chosen before the passage protects any line, so its verdicts never enclose another one.
        held, doubtful = bridge_lines(cues, evidence)
        slices = passage_slices(cues, evidence, lambda a, b: _song_bed_levels(background, rate, origin, a, b),
                                origin, len(background)/rate)
        if slices:
            keep(sung_lines(cues, evidence, slices, mix_labels(slices), origin), 'sung_passage_in_mix')
        keep([i for i in held if not cues[i].get('unclear')], 'held_note_between_singing')
        # Each doubtful line is heard on its own, without the singers around it.
        doubtful = [i for i in doubtful if not cues[i].get('unclear')]
        if doubtful:
            heard = mix_labels([[cues[i]['start']-origin, cues[i]['end']-origin] for i in doubtful])
            keep(bridged_in_mix(cues, evidence, doubtful, heard), 'line_between_singing_in_mix')
            # Lines left open there are heard once more, together with the singing around them.
            spans = context_spans(cues, evidence, doubtful, origin, len(background)/rate)
            if spans:
                keep(sung_in_context(cues, evidence, spans, mix_labels(list(spans.values()))), 'line_within_song_in_mix')

    if not anchors:
        check_lyrics_in_mix()
        check_sung_passage()
        return

    def bridge(left, right, limit):
        if (cues[right]['start'] - cues[left]['end'] > limit
                or any(cues[i+1]['start'] - cues[i]['end'] > 3.5 for i in range(left, right))):
            return None
        return [i for i in range(left+1, right) if not cues[i].get('unclear')]

    # Retain the original label-to-label bridge even when a held note
    # or a chant splits the sequence into smaller pairs below.
    strong = [i for i in anchors if cues[i].get('nonverbal') == 'singing_label']
    for left, right in zip(strong, strong[1:]):
        middle = bridge(left, right, 9)
        if middle and all((s is None or s <= .2) and m >= .2 and v >= .04
                          for s, v, m in map(labels, middle)):
            keep(middle, 'music_labels')

    def supported(i):
        s, v, m = labels(i)
        # Some music is still audible in the vocal channel, particularly
        # where the accompaniment drops out or the separation is imperfect.
        return ((s < .45 and v >= .08) or (s <= .25 and m >= .1 and v >= .02)
                or (s < .45 and v >= .05 and cues[i]['end'] - cues[i]['start'] <= .35)
                or backed(i))

    # A long verse can have no confident per-cue labels for several
    # seconds. Recheck only the uncertain interior, WITHOUT its anchors,
    # so the surrounding singers cannot drown out a spoken interruption.
    # Reuse the resident event model in one bounded batch. No new audio.
    probes = []
    if phrase_events is not None:
        for left, right in zip(strong, strong[1:]):
            middle = bridge(left, right, 20)
            if (not middle or len(middle) < 2 or len(middle) != right-left-1
                    or not all(eligible(i) for i in middle)):
                continue
            if (cues[right]['start'] - cues[left]['end'] <= 12
                    and all(melodic(i) and supported(i) for i in middle)):
                continue
            groups = []
            for i in middle:
                if (not groups or cues[i]['start'] - cues[i-1]['end'] > 1.5
                        or cues[i]['end'] - cues[groups[-1][0]]['start'] > 9):
                    groups.append([])
                groups[-1].append(i)
            for group in groups:
                if len(group) < 2 or not any(labels(i)[1] >= .05 for i in group):
                    continue
                if all(melodic(i) or (labels(i)[1] >= .02 and (features(i).get('tone_run_s') or 0) >= .2
                                      and backed(i)) for i in group):
                    probes.append(group)
        probes = probes[:4]
        if probes:
            spans = [[cues[g[0]]['start']-origin, cues[g[-1]]['end']-origin] for g in probes]
            for group, events in zip(probes, phrase_events(spans)):
                ev, _ = _events_dict(events)
                song = max(ev.get(k, 0.) for k in SING_LABELS)
                if song >= .2 and song > ev.get('Speech', 1.):
                    keep(group, 'phrase_classifier')

    # Never use a newly protected fragment to establish another song.
    paired = set()
    for left, right in zip(anchors, anchors[1:]):
        if not any(cues[j].get('nonverbal') == 'singing_label' for j in (left, right)):
            continue
        # Longer spans require positive phrase classification throughout.
        limit = 20 if any(record(j).get('song_rule') == 'phrase_classifier'
                          for j in range(left+1, right)) else 12
        middle = bridge(left, right, limit)
        if limit > 12 and middle:
            continue
        if middle is None or not all(eligible(i) for i in middle):
            continue
        # A chorus in unison can lose its pitch track entirely. Accept
        # only a short response tightly surrounded by low-speech singers.
        if (len(middle) == 1 and right == left + 2 and cues[right]['start'] - cues[left]['end'] <= 2.5
                and all(labels(i)[0] is not None and labels(i)[0] < .12 and labels(i)[1] >= .2
                        for i in (left, right))
                and labels(left+1)[0] <= .2 and features(left+1).get('voiced_fraction') is not None
                and features(left+1)['voiced_fraction'] < .1):
            keep(middle, 'chorus_response')
            paired.update((left, right))
            continue
        if not all(melodic(i) and supported(i) for i in middle):
            continue
        if middle:
            if not any(labels(i)[0] < .45 and (labels(i)[1] >= .05 or
                       (labels(i)[1] >= .02 and (features(i).get('tone_share') or 0) >= .7))
                       for i in middle):
                continue
            keep(middle, 'verse')
        paired.update((left, right))

    def pickup(j):
        return (j >= 0 and eligible(j) and cues[j+1]['start'] - cues[j]['end'] <= 1
                and cues[j]['end'] - cues[j]['start'] <= .8
                and (features(j).get('tone_share') or 0) >= .8 and backed(j))

    for anchor in sorted(paired):
        # A cappella pickup or response: allow one brief low-speech stub
        # only when the outer syllable itself has a near-threshold label.
        for step in (-1, 1):
            edge = []
            for offset in (1, 2):
                i = anchor + step * offset
                if not 0 <= i < len(cues) or not eligible(i):
                    break
                left = min(i, i - step)
                if (cues[left+1]['start'] - cues[left]['end'] > 1 or labels(i)[0] > .25
                        or cues[i]['end'] - cues[i]['start'] > 1.25):
                    break
                edge.append(i)
                if labels(i)[1] >= .10 or (labels(i)[1] >= .05 and labels(i)[2] >= .2):
                    keep(edge, 'short_response')
                    break
                if labels(i)[0] > .10:
                    break

        # A reprise can begin as a run of short, strongly voiced syllables
        # before the first confident singing label. Stop at a speech break.
        lead = []
        for i in range(anchor-1, max(-1, anchor-6), -1):
            c = cues[i]
            if (cues[i+1]['start'] - c['end'] > 1.5 or cues[anchor]['start'] - c['start'] > 8
                    or not eligible(i) or not backed(i)):
                break
            s, v, _ = labels(i)
            if v >= .10 and s <= .25 and (features(i).get('tone_run_s') or 0) >= 1.:
                keep([i, *lead], 'sustained_note')
                # A short pickup immediately before a sustained sung note.
                j = i - 1
                if pickup(j):
                    keep([j], 'pickup')
                break
            if c['end'] - c['start'] > 2 or (features(i).get('voiced_fraction') or 0) < .45:
                break
            if not melodic(i) or (features(i).get('tone_share') or 0) < .4:
                break
            lead.append(i)
        # Two brief pitched syllables leading directly into a sustained note.
        if (len(lead) == 1 and (features(anchor).get('tone_run_s') or 0) >= 1.
                and (features(lead[0]).get('tone_share') or 0) >= .65
                and cues[lead[0]]['end'] - cues[lead[0]]['start'] <= 1.):
            j = lead[0] - 1
            if pickup(j):
                keep([j, *lead], 'pickup')
        if (len(lead) >= 3 and sum(labels(i)[1] >= .02 and labels(i)[0] < .45 and
                                    (features(i).get('tone_share') or 0) >= .6 for i in lead) >= 2):
            keep(lead, 'voiced_lead')

    # A solo singer without accompaniment has no bed to confirm the lines.
    from .chorus import melodic_chain, recurrent_verse
    keep(melodic_chain(cues, evidence), 'melodic_chain')
    keep(recurrent_verse(cues, evidence), 'recurrent_verse')
    check_lyrics_in_mix()
    check_sung_passage()

    # Recognize a clipped tail from either side of an overlapping window.
    # Use only local pre-roll, since seeks and parallel preparation mean
    # the previous window may not have run. Never propagate inferred labels.
    if background is None or not paired:
        return
    for anchor in anchors:
        i = anchor + 1
        if i >= len(cues) or not eligible(i) or cues[i]['start'] - cues[anchor]['end'] > .8:
            continue
        c, f = cues[i], features(i)
        run = f.get('tone_run_s') or 0.
        if run < .25:
            continue
        clear_bed = all([backed(i), backed(anchor)])
        levels = [record(k).get('song_bed_db') for k in (i, anchor)]
        if not all(levels) or abs(levels[0][1] - levels[1][1]) > 6:
            continue
        a, b = features(anchor).get('f0_median_hz'), f.get('f0_median_hz')
        if not a or not b:
            continue
        distance = abs(12 * math.log2(b/a))
        trailing = (anchor in paired and c['end'] >= origin + len(background)/rate - .1
                    and c['end'] - c['start'] <= 4 and distance <= 1.5)
        leading = (cues[anchor]['start'] <= origin + .1 and labels(anchor)[1] >= .25
                   and c['end'] - c['start'] <= 2 and distance <= 6
                   and labels(i)[0] < .5 and labels(i)[1] >= .03 and run >= .35)
        # Fading accompaniment at the close of a long verse. Require
        # three consecutive labels and a continuing, pitch-matched voice.
        fading = (i == len(cues)-1 and anchor >= 2 and all(j in strong for j in range(anchor-2, anchor+1))
                  and all(j in paired for j in range(anchor-2, anchor+1))
                  and labels(i)[0] < .4 and labels(i)[1] >= .02 and distance <= 1.5
                  and min(level[1] for level in levels) >= -60 and c['end'] - c['start'] <= 4)
        if fading or (clear_bed and (trailing or leading)):
            keep([i], 'verse_tail')


def recover_short_references(cues, refused, picks, turns, line_voices, speech, origin, rate, embed):
    """Compare a short turn to already admitted clean references in this window.

    A short excerpt can be long enough to identify an actor but too short for
    E1 conditioning. Reuse only a supported donor, never the mixed excerpt.
    Limit extra speaker requests and keep vectors out of the report.
    """
    targets=[c for c in cues if c['id'] not in picks and
             refused.get(c['id']) in ('reference_too_short','reference_not_one_raw_speaker')
             and not (c.get('unclear') or c.get('overlapped') or c.get('turn_overlap'))
             and .28 <= c['end']-c['start'] <= 2.5 and (c.get('probability') or 0)>=.6]
    if not targets:return {}
    donors=[d for d in cues if d.get('speaker') in line_voices and d['id'] not in refused
            and d.get('line_reference') and not (d.get('unclear') or d.get('overlapped') or d.get('turn_overlap'))]
    if not donors:return {}
    vectors={}
    pitches={}
    def pitch(c):
        key=c['id']
        if key not in pitches:
            a,b=(c.get('line_reference') or {}).get('source_interval') or (c['start'],c['end'])
            lo=max(0,round((a-origin)*rate))
            hi=min(len(speech),round((b-origin)*rate),lo+6*rate)
            pitches[key]=_periodic_pitch(speech[lo:hi],rate)
        return pitches[key]
    budget=min(24,8+2*len(targets))
    proof={}
    def vector(a,b):
        key=(max(0,round((a-origin)*rate)), min(len(speech),round((b-origin)*rate)))
        if key not in vectors and len(vectors)<budget:
            segment=speech[key[0]:key[1]]
            if len(segment)<rate*.4:return None
            vectors[key]=embed(_evidence.to_mono_16k(segment,rate))
        return vectors.get(key)
    for cue in targets:
        label=cue.get('local_speaker')
        try:raw=dominant_reference_label(cue,turns)
        except ValueError:raw=None
        # A tied raw turn requires independent agreement on the refined
        # speaker, a nearby matching pitch and a strong embedding match.
        tied=raw is None
        unheard=tied and not any(t['start']<cue['end'] and t['end']>cue['start'] for t in turns)
        if tied and (not label or not (cue.get('overlap_relaxed') or unheard)):continue
        if unheard and cue['end']-cue['start']<.45:continue
        candidates=[]
        for donor in donors:
            other=donor.get('local_speaker')
            if label and other and label!=other:continue
            if cue.get('film_speaker') and donor.get('film_speaker') and cue['film_speaker']!=donor['film_speaker']:continue
            gap=max(0.,donor['start']-cue['end'],cue['start']-donor['end'])
            if gap>15:continue
            try:source=dominant_reference_label(donor,turns)
            except ValueError:continue
            f1,f2=cue.get('f0_median_hz'),donor.get('f0_median_hz')
            delta=abs(12*math.log2(f1/f2)) if f1 and f2 and f1>0 and f2>0 else None
            if tied:
                if other!=label or gap>(2 if unheard else 3):continue
                if not unheard and not any(t['speaker']==source and min(cue['end'],t['end'])>max(cue['start'],t['start']) for t in turns):continue
                if unheard or delta is None:
                    f1,f2=pitch(cue),pitch(donor)
                    if not f1 or not f2:continue
                    delta=abs(12*math.log2(f1/f2))
                if delta>3:continue
            elif source!=raw:continue
            if cue.get('overlap_relaxed') and (not label or label!=other):continue
            if delta is not None and delta>5:continue
            candidates.append((gap,donor))
        if not candidates:continue
        original=(cue['start'],cue['end'])
        # Keep an existing confident match. Retry a weak or missing probe
        # with the clean turn boundary, within the same embedding budget.
        for interval in dict.fromkeys((original,short_turn_probe(cue,turns,cues,raw))):
            probe=vector(*interval)
            if probe is None:continue
            matches=[]
            for gap,donor in sorted(candidates,key=lambda row:row[0])[:3]:
                reference=vector(*donor['line_reference']['source_interval'])
                if reference is not None:matches.append((cosine(probe,reference),gap,donor))
            if not matches:continue
            matches.sort(key=lambda row:(-row[0],row[1]))
            score,gap,donor=matches[0]
            if score>=(.72 if tied else .64):break
        else:
            continue
        other=donor.get('local_speaker')
        if any(score-alt<.12 and (not other or d.get('local_speaker')!=other) for alt,_,d in matches[1:]):continue
        picks[cue['id']]=dict(donor=donor,same_raw_label=not tied,gap_seconds=round(gap,3),pitch_mismatch=False,
            label_relation='same' if label and label==other else 'unknown',adjacent=gap<=2,
            borrower_local_speaker=label,donor_local_speaker=other)
        proof[cue['id']]=dict(donor=donor['id'],similarity=round(score,3),raw_tie=tied,
                              no_raw_turn=unheard,probe_span=list(interval))
    return proof


def line_reference_outcomes(active,refusals,borrowed):
    """How each synthesis line got its voice (receipt, one entry per active cue): 'own' (its exact speech), 'own-trimmed' (a clean
    inner part of it), 'extended' (its own speech plus the adjacent audio of the SAME real raw turn; the exact source interval
    and raw turn are recorded), 'borrowed' (last resort: a pure donor line) or 'kept-original' (no own reference and no pure
    donor: the original audio stays). 'counts' totals them."""
    rows={}
    for cue in active:
        cid=cue['id'];plan=cue.get('line_reference') or {}
        if cid in borrowed:row={'kind':'borrowed','donor_cue':borrowed[cid]['donor_cue_id'],'refused_reason':borrowed[cid]['refused_reason']}
        elif cid in refusals:row={'kind':'kept-original','refused_reason':refusals[cid]}
        elif plan.get('raw_turn'):
            row={'kind':'extended','source_interval':plan.get('source_interval'),'raw_turn':plan.get('raw_turn'),
                 'cue_speech_span':plan.get('cue_speech_span')}
        elif plan:row={'kind':'own' if plan.get('transcript_basis')=='exact-cue-asr' else 'own-trimmed','source_interval':plan.get('source_interval')}
        else:continue                       # a cue on the legacy bank voice or one that never reached this stage
        rows[cid]=row
    counts={}
    for row in rows.values():counts[row['kind']]=counts.get(row['kind'],0)+1
    return {'cues':rows,'counts':counts}


def scope_bind_problems(problems,cues):
    """SpeakerBank.bind diagnostics (speaker_ambiguous, speaker_embedding_migration_required,
    speaker_reference_mismatch, speaker_embedding_invalid, ...) are identity uncertainty of ONE local speaker. Each
    becomes a cue-scoped speaker_unresolved issue on every affected cue (those cues keep original audio; no identity
    is invented) instead of a window-wide blocker. A problem that names no local speaker, or whose speaker has no
    affected cue, stays an explicit unscoped blocker. ``cues`` are the selected synthesis cues (local labels).
    The full diagnostics stay in report['speaker_bind_problems']."""
    out=[]
    for problem in problems:
        label=problem.get('local_speaker')
        affected=[c for c in cues if label is not None and c.get('speaker')==label]
        if not affected:
            out.append(problem);continue
        out.extend({'kind':'speaker_unresolved','cue':c['id'],'bind_problem':problem.get('kind'),
                    'local_speaker':label,'source_start':c['start'],'source_end':c['end'],
                    **({'detail':problem['detail']} if problem.get('detail') else {})} for c in affected)
    return out


LAYOUT_WAV_MASKS={layout:mask for mask,layout in WAV_MASK_LAYOUTS.items()}


def write_layout_wav(path,samples,rate,layout):
    """Write float PCM; six-channel output carries its explicit speaker mask.

    Mono and stereo keep the previous libsndfile output. 5.1 and 5.1(side)
    are written as WAVE_FORMAT_EXTENSIBLE IEEE float with dwChannelMask 0x3F
    or 0x60F so a later decoder cannot assume the other six-channel order.
    """
    import struct
    import numpy as np
    import soundfile as sf
    samples=np.asarray(samples)
    if samples.ndim!=2 or samples.shape[1]!={'mono':1,'stereo':2,'5.1':6,'5.1(side)':6}.get(layout):
        raise ValueError('Output PCM does not match its explicit channel layout')
    if samples.shape[1]<=2:
        sf.write(path,samples,rate,subtype='FLOAT');return
    data=np.ascontiguousarray(samples,dtype='<f4').tobytes()
    channels=samples.shape[1];align=channels*4
    fmt=struct.pack('<HHIIHH',0xFFFE,channels,rate,rate*align,align,32)
    fmt+=struct.pack('<HHI',22,32,LAYOUT_WAV_MASKS[layout])+bytes.fromhex('0300000000001000800000aa00389b71')
    fact=b'fact'+struct.pack('<II',4,len(samples))
    body=b'WAVE'+b'fmt '+struct.pack('<I',len(fmt))+fmt+fact+b'data'+struct.pack('<I',len(data))+data
    if len(body)+8>0xFFFFFFFF:raise ValueError('Window output exceeds the RIFF size limit')
    temp=Path(str(path)+'.tmp')
    temp.write_bytes(b'RIFF'+struct.pack('<I',len(body))+body)
    os.replace(temp,path)


def clear_russian(segments):
    """Real Russian sentences were recognized (several Cyrillic words), so the track's tag can be believed for this window."""
    words=re.findall(r'[а-яё]{2,}',' '.join(str(s.get('text') or '') for s in segments or ()).lower())
    return len(words)>=4


def confirmed_russian_batch(language, segments):
    """Independently detected Russian audio with no mixed-script cues.

    Per-word scores from the Russian recognizer can be constants. Never
    infer a language from them, the channel tag or the film lock alone.
    """
    detection = language.get('detected') if language.get('basis')=='film-lock' else language
    if (language.get('basis')=='declared' or language.get('language')!='ru'
            or (detection or {}).get('language')!='ru' or float(detection.get('probability') or 0)<.95
            or not clear_russian(segments)):
        return False
    for seg in segments:
        letters=''.join(ch for ch in str(seg.get('text') or '').lower() if ch.isalpha())
        if not re.fullmatch(r'[а-яё]+',letters):
            return False
    return True


class PreparedPlanRequired(Exception):
    """Internal scheduler signal: defer this render until fresh reference work can run serially."""


class ActorPipeline:
    def __init__(self,config,*,analysis_service=None,local_cpu_analysis=False):
        """No process-wide CUDA masking: this process loads no analysis model. The movie path injects the shared
        AnalysisService (set_analysis_service). local_cpu_analysis=True is the explicit CPU opt-in for tooling."""
        self.config=config
        self.separator=self.language=self.speakers=None
        self.renderer=None
        self.require_prepared_plan=False
        self.overlap_separator=None
        self.analysis_service=None
        self.local_cpu_analysis=local_cpu_analysis is True
        self._local_language=self._local_speakers=None
        if analysis_service is not None:self.set_analysis_service(analysis_service)

    def set_analysis_service(self,service):
        """Store the shared AnalysisService. Clients are refreshed for the CURRENT owner before every inference
        (_language_client/_speaker_client), including readback and reference-embedding calls."""
        if not callable(getattr(service,'language',None)) or not callable(getattr(service,'speakers',None)):
            raise MovieConfigurationError('analysis_service_invalid',
                                          'AnalysisService must provide language(owner) and speakers(owner)')
        self.analysis_service=service
        self.language=self.speakers=None
        return service

    def _no_service(self):
        return MovieConfigurationError('analysis_service_missing',
            'The movie path needs the injected AnalysisService (ActorPipeline.set_analysis_service); local CPU '
            'analysis is explicit opt-in only (ActorPipeline(config, local_cpu_analysis=True))')

    def _language_client(self,owner):
        if self.analysis_service is not None:
            self.language=self.analysis_service.language(owner)
        elif self.local_cpu_analysis:
            if self._local_language is None:
                from .language import LanguageTools
                self._local_language=LanguageTools(self.config,device='cpu')
            self.language=self._local_language
        else:raise self._no_service()
        return self.language

    def _speaker_client(self,owner):
        if self.analysis_service is not None:
            self.speakers=self.analysis_service.speakers(owner)
        elif self.local_cpu_analysis:
            if self._local_speakers is None:
                from .speakers import SpeakerAnalyzer
                self._local_speakers=SpeakerAnalyzer(self.config,cinematic=False,device='cpu',cache=None)
            self.speakers=self._local_speakers
        else:raise self._no_service()
        return self.speakers

    def _speaker_policy(self,owner):
        """The backend's EFFECTIVE clustering/embedding/device policy (SpeakerAnalyzer.policy_metadata()); never a
        constant of this module. Missing metadata is a configuration fault, not an assumed policy."""
        client=self._speaker_client(owner)
        report=getattr(client,'policy_metadata',None)
        policy=report() if callable(report) else None
        if not isinstance(policy,dict) or not policy:
            raise MovieConfigurationError('speaker_policy_unreported',
                                          'The speaker backend did not report policy_metadata()')
        return policy

    def _device_report(self,owner):
        if self.analysis_service is not None:
            report=getattr(self.analysis_service,'device_report',None)
            return report() if callable(report) else None
        return {'backend':'local-cpu-opt-in',
                'language':self._language_client(owner).device_report(),
                'speakers':self._speaker_client(owner).device_report()}

    def _speech(self,owner,wav,language=None,*,vad=True,beam_size=5,finished_line=False,intended=None):
        """ASR through the current owner's client, called directly. The ONE authoritative raw-inference cache
        (exact content + model identity) lives in the AnalysisService's GPU child; this process adds none."""
        extra={'finished_line':True} if finished_line and self._checks_beside() else {}
        if extra and intended is not None:extra['intended']=intended
        segments,info=self._language_client(owner).speech(wav,language,vad=vad,beam_size=beam_size,**extra)
        return segments,info

    def _checks_beside(self):
        """Finished lines are listened to by a small recognizer of their own (setting asr_cpu_check_model), several at a time."""
        return self.analysis_service is not None and bool(str(getattr(self.config,'data',self.config).get('asr_cpu_check_model') or ''))

    def _window_speech(self,owner,analysis_wav,total,job_id,render_start):
        # (the first windows of a film tagged Russian: _film.declared_lock)
        """(segments, language) of one window. F02 film language lock: once the film's confident windows agree on its
        language (film_language.decide), the window is decoded in that language and `language` is
        film_language.language_record(...) ('basis': 'film-lock', the window's own detection under 'detected'). Until then,
        and with actor_beta.film_language_lock false, this is the plain per-window detection. Either way the window casts
        its vote into <cache>/<job>/film-language.json. `total` is the length of analysis_wav in seconds."""
        film_path=_film.path_for(Path(self.config.cache)/str(job_id)) if _film.enabled(_beta.beta_settings(self.config)) else None
        if film_path is None:return self._speech(owner,analysis_wav)
        film_state=_film.load(film_path);film_lock=_film.decide(film_state)
        early=None if film_lock else _film.declared_lock(film_state,getattr(self,'_audio_stream',None),
            bool(self.config['russian_asr_model']),_film.window_key(render_start))
        if early:
            segments,_=self._speech(owner,analysis_wav,early['language'])
            if clear_russian(segments):
                _film.save(film_path,_film.note_declared(film_state,_film.window_key(render_start)))
                return segments,{'language':'ru','probability':1.0,'basis':'declared'}
        if film_lock:
            segments,_=self._speech(owner,analysis_wav,film_lock['language'])
            detected=None
            if segments:      # one language-id pass that starts at the first recognized word (not at the window's music)
                detected=(self._language_client(owner).language_id(
                    analysis_wav,[[max(0.,float(segments[0]['start'])-LID_PAD_SECONDS),float(total)]]) or [None])[0]
            language=_film.language_record(film_lock,detected)
        else:
            segments,language=self._speech(owner,analysis_wav);detected=language
        _film.save(film_path,_film.cast(film_state,_film.window_key(render_start),detected,segments))
        return segments,language

    def _timed_translations(self,owner,sources,translated_rows,spans):
        """F13 step A. sources: {id: {'text','language'}} of the lines sent to the translator; translated_rows: the clean
        plain translations of this window ([{'id','english','translation'}], changed IN PLACE); spans: {id: seconds of the
        line}. Every line whose plain translation is clearly too short for it (timed_word_range) is translated once more,
        all of them in ONE batched call, with that word range. A timed answer that is a clean, longer translation near the
        range replaces the plain one (the row keeps it as 'english_plain' and gets 'english_basis': 'timed-translation'); a
        fault, a non-translation, an English source or a wording that is not longer or far over the range leaves the row
        as it is. Returns the record {id: {...}} for the window's report ({} when nothing was asked)."""
        asked=[]
        for row in translated_rows:
            if row.get('translation')=='already-English':continue
            # A short English translation can leave a natural pause. Never pad it with extra words.
            if sources[row['id']].get('language') in ('ru','rus'):continue
            wanted=timed_word_range(row['english'],spans.get(row['id']))
            if wanted:asked.append((row,wanted))
        if not asked:return {}
        owner.check()
        second=self._language_client(owner).english_batch(
            [russian.request(sources[row['id']],min_words=low,max_words=high)
             for row,(low,high) in asked])
        if len(second)!=len(asked):
            raise MovieConfigurationError('translation_batch_mismatch','Translator answered %d rows for %d'%(len(second),len(asked)))
        record={}
        for (row,(low,high)),answer in zip(asked,second):
            source,plain=sources[row['id']]['text'],row['english']
            entry={'span_seconds':round(float(spans[row['id']]),3),'plain':plain,'plain_words':english_word_count(plain),
                   'predicted_seconds':round(predicted_take_seconds(english_word_count(plain)),3),'low':low,'high':high,'adopted':False}
            if isinstance(answer,MovieContentFallback):entry['reason']=answer.fault_code
            elif isinstance(answer,Exception):raise answer
            else:
                timed=str(answer[0]).strip()      # never Russian: those lines are skipped above
                entry.update(text=timed,words=english_word_count(timed))
                reason=(translation_artifact_reason(timed,source) or ('already_english' if already_english(source,timed) else None)
                        or timed_adoptable(plain,timed,high))
                if reason:entry['reason']=reason
                else:
                    entry['adopted']=True
                    row.update(english=timed,translation=answer[1],english_plain=plain,english_basis='timed-translation')
            record[row['id']]=entry
        return record

    def _correct_languages(self,owner,analysis_wav,recognition,segments,language,folder):
        """(segments, corrections, spans): segments whose AUDIO language differs from the window's (>= LID_MIN_PROBABILITY)
        are decoded again in that language. See apply_language_corrections."""
        eligible=[i for i,seg in enumerate(segments) if float(seg['end'])-float(seg['start'])>=LID_MIN_SECONDS
                  and str(seg.get('text','')).strip()]
        # F02: in a locked film the window's own detection is the second reading for poorly recognized segments
        window_detection=language.get('detected') if language.get('basis')=='film-lock' else None
        if not eligible and not window_detection:return segments,[],[]
        import soundfile as sf
        total=len(recognition)/16000.
        spans=[[max(0.,float(segments[i]['start'])-LID_PAD_SECONDS),
                min(total,float(segments[i]['end'])+LID_PAD_SECONDS)] for i in eligible]
        context={}
        if (len(spans)>=3 and (getattr(self,'_audio_stream',None) or {}).get('kevflix_youtube_id')
                and confirmed_russian_batch(language,segments)):
            context['confirmed_ru']=True
        raw=self._language_client(owner).language_id(analysis_wav,spans,**context) if eligible else []
        ids=[None]*len(segments)
        for i,ident in zip(eligible,raw):ids[i]=ident
        if window_detection:ids=film_guard_ids(segments,ids,window_detection,language['language'])
        def redecode(i,found):
            seg=segments[i];a=max(0.,float(seg['start'])-LID_PAD_SECONDS);b=min(total,float(seg['end'])+LID_PAD_SECONDS)
            path=folder/('language-redecode-%d.wav'%i)
            sf.write(path,recognition[round(a*16000):round(b*16000)],16000,subtype='PCM_16')
            recovered,_=self._speech(owner,path,found,vad=False)
            return shift_segments(recovered,a)
        return apply_language_corrections(segments,ids,redecode,language['language'])

    def _speech_like(self,owner,analysis_wav,gaps,origin):
        """F16: the untranscribed gaps the sound classifier hears as speech (asr_rescue.speech_like). Without a classifier
        (audio_event_model unset) no gap is read."""
        if not gaps:return []
        try:labels=self._language_client(owner).audio_events(analysis_wav,[[a-origin,b-origin] for a,b in gaps])
        except (MovieConfigurationError,MovieContentFallback):return []
        return speech_like(gaps,labels)

    def _second_readings(self,owner,recognition,segments,turns,origin,language,folder,whisper_rule):
        """(segments, records): weak segments inside the detector's speaking windows decoded once more without VAD, in the
        window's language, on the segment plus SECOND_READING_PAD each side. See weak_segments / apply_second_readings."""
        import soundfile as sf
        knobs=overlap_policy(self.config)
        picks=weak_segments(segments,turns,origin,minimum_probability=knobs['min_probability'],word_floor=knobs['word_floor'],
                            low_word_share=knobs['low_word_share'],whisper_no_speech=whisper_rule)
        if not picks:return segments,[]
        total=len(recognition)/16000.
        code=language['language'] if language['probability']>=.65 else None
        def redecode(index):
            segment=segments[index]
            a=max(0.,float(segment['start'])-SECOND_READING_PAD);b=min(total,float(segment['end'])+SECOND_READING_PAD)
            owner.check()
            path=folder/('second-reading-%d.wav'%index)
            sf.write(path,recognition[round(a*16000):round(b*16000)],16000,subtype='PCM_16')
            recovered,_=self._speech(owner,path,code,vad=False)
            # keep only what lies on the first reading's own span: the pad is context, not new speech
            return [item for item in shift_segments(recovered,a)
                    if min(float(item['end']),float(segment['end'])+.1)>max(float(item['start']),float(segment['start'])-.1)]
        return apply_second_readings(segments,picks,redecode)

    def _nonverbal_audio(self,owner,speech,rate,origin,cues,folder,*,background=None,original=None):
        """Marks cues whose ORIGINAL audio is not speech to dub: singing or chant, coughs, sneezes, sighs, screams without
        words, silence the recognizer invented text over, and audio that is English in a foreign film. Evidence: the
        language of the audio (cue['language']), pitch and level measured on the separated vocals, and AudioSet labels from
        the analysis child (when audio_event_model is set). See relay/nonverbal.py for the rules and thresholds."""
        import soundfile as sf
        pending=[cue for cue in cues if not cue.get('unclear')]
        if not pending:return {}
        mono=_evidence.to_mono_16k(speech,rate)
        wav=folder/'vocals-16k.wav'
        sf.write(wav,mono,16000,subtype='FLOAT')
        spans=[[max(0.,float(cue['start'])-origin),float(cue['end'])-origin] for cue in pending]
        try:events=self._language_client(owner).audio_events(wav,spans)
        except (MovieConfigurationError,MovieContentFallback):events=[None]*len(pending)
        decided={}
        for cue,span,labels in zip(pending,spans,events):
            a,b=int(span[0]*16000),int(span[1]*16000)
            features=nonverbal_evidence(mono[a:b],16000,labels) if b>a else {}
            reason=nonverbal_reason(cue.get('text'),features,labels,duration=float(cue['end'])-float(cue['start']),
                                    chant_evidence=overlap_policy(self.config)['chant_evidence'])
            record={'features':features,'events':labels,'language':cue.get('language')}
            if features.get('f0_median_hz'):cue['f0_median_hz']=features['f0_median_hz']       # lets a borrowing line pick a similar voice
            if reason:
                cue['unclear']=True;cue['nonverbal']=reason;record['reason']=reason
            decided[cue['id']]=record
        def phrase_events(intervals):
            try:
                return self._language_client(owner).audio_events(wav, intervals)
            except (MovieConfigurationError, MovieContentFallback):
                return []
        def mix_events(intervals):
            import tempfile
            try:
                with tempfile.TemporaryDirectory(dir=folder, prefix='melody-') as tmp:
                    path=Path(tmp)/'mix.wav'
                    mix=original.mean(axis=1) if original.ndim==2 else original
                    sf.write(path,_evidence.to_mono_16k(mix,rate),16000,subtype='FLOAT')
                    return self._language_client(owner).audio_events(path, intervals)
            except (MovieConfigurationError, MovieContentFallback, OSError) as exc:
                import logging
                logging.getLogger(__name__).warning('Song mix check unavailable: %s',type(exc).__name__)
                return []
        protect_song_phrases(cues, decided, rate=rate, origin=origin, background=background,
                             phrase_events=phrase_events, mix_events=mix_events if original is not None else None)
        return decided

    def _english(self,owner,text,language):
        """Translation through the current owner's client, called directly (cached in the GPU child)."""
        english,basis=self._language_client(owner).english(text,language)
        return english,basis

    def _embedding(self,owner,samples):
        """One speaker embedding (list of floats) or None when the backend reports insufficient voice evidence."""
        import math
        try:vector=list(map(float,self._speaker_client(owner).embed(samples)))
        except MovieContentFallback:return None
        if not vector or not all(math.isfinite(x) for x in vector):return None
        return vector

    def close(self):
        """The AnalysisService is shared and owned by the server; only this pipeline's actor renderer closes."""
        if self.renderer:self.renderer.close()

    def protection_ledger(self,store,job_id,revision,source_identity,layout):
        """Cross-window kept-original ledger, or None without a source identity."""
        if source_identity is None:return None
        scope=protection_scope(source_fingerprint=source_identity.get('source_fingerprint'),
            audio_index=source_identity.get('audio_index'),channel_layout=layout,
            engine_fingerprint=self.config.engine_fingerprint(),
            policy_version=ORIGINAL_POLICY_VERSION+'+'+NATURAL_POLICY_VERSION)
        return ProtectionLedger(store,job_id,revision,scope)

    def warm_inference(self,source_wav,origin,captions,folder,owner,*,source_channel_layout=None,source_identity=None):
        """Raw inference of one window AHEAD of its preparation (movie pipeline: the next window, while the current one
        renders). Runs the ASR pass and the speaker analysis of folder/'dialogue-16k.wav' with exactly the calls
        _process makes, so the later preparation finds the ASR result in the analysis worker's content-keyed cache and
        the live Diart stream already fed (its window answer then comes from the stream's stored turns, the embeddings
        from the cache). Reads no ledger, no speaker bank and no prepared plan and decides nothing; the only file
        written is dialogue-16k.wav, with the bytes _process writes again. First-pass lane with an injected
        AnalysisService only: anything else returns {'state':'skipped'}. Raises like _process (cancelled owner,
        resource hold)."""
        import soundfile as sf
        started=time.perf_counter()
        if self.analysis_service is None or not _fpf.enabled(self.config):
            return {'state':'skipped','reason':'needs the first-pass lane and the analysis service'}
        folder=Path(folder)
        original,rate=sf.read(source_wav,dtype='float32',always_2d=True)
        if rate!=48000 or original.shape[1] not in (1,2,6):
            return {'state':'skipped','reason':'unsupported audio geometry'}
        layout_evidence=resolve_channel_layout(original.shape[1],source=source_channel_layout,wav=wav_format(source_wav))
        lfe=3 if original.shape[1]==6 else None
        from . import first_pass_parent as _first_pass
        fp_scope=_subs.plan(self.config,original,rate,origin,captions,lfe,None)
        first_pass=_first_pass.run(self.config,owner,folder=folder,original_source_wav=source_wav,
            source_layout_evidence=layout_evidence,origin=origin,frames=len(original),scope=fp_scope)
        if first_pass is None:return {'state':'skipped','reason':'no first-pass bundle'}
        speech=_fpf.arrays(first_pass,len(original),rate)['raw_vocals']
        recognition,_=first_pass_recognition(speech,layout_evidence.get('layout'),
            (first_pass.get('processing') or {}).get('transform'),local_gain=asr_local_gain_enabled(self.config))
        analysis_wav=folder/'dialogue-16k.wav'
        sf.write(analysis_wav,recognition,16000,subtype='PCM_16')
        owner.check()
        film_state=_film.load(_film.path_for(folder.parent)) if _film.enabled(_beta.beta_settings(self.config)) else None
        film_lock=(_film.decide(film_state) or _film.declared_lock(film_state,source_channel_layout,bool(self.config['russian_asr_model']))
                   if film_state is not None else None)
        stamp=time.perf_counter()
        if film_lock:self._speech(owner,analysis_wav,film_lock['language'])
        else:self._speech(owner,analysis_wav)
        asr=time.perf_counter()-stamp
        owner.check()
        stamp=time.perf_counter()
        speaker=self._speaker_client(owner)
        getattr(speaker,'warm_analyze',speaker.analyze)(analysis_wav,origin,**_diart.analyze_options(self.config,source_identity))
        return {'state':'warmed','asr':asr,'speakers':time.perf_counter()-stamp,'elapsed_seconds':time.perf_counter()-started}

    def process(self,source_wav,origin,captions,folder,store,job_id,owner,*,render_start=None,render_end=None,revision=1,
                **options):
        """v4 (caption_targets): a window renders only under the coordinator's chunk claim when its job exists in the
        store (W2 P3-1: no silent fence skip), registers its intent before preparation (W2 P2-2) and releases its
        claims and intent on every exit. Without caption_targets this is the unchanged pipeline."""
        if not _ctf.enabled(self.config):
            return self._process(source_wav,origin,captions,folder,store,job_id,owner,render_start=render_start,
                                 render_end=render_end,revision=revision,**options)
        import sqlite3
        import soundfile as sf
        fence=chunk_fence(store,job_id,revision)
        if fence is None and store.job(job_id) is not None:
            raise ValueError('caption_targets: a window of a stored job renders only under its coordinator chunk claim '
                             '(pass the coordinator._ClaimedStore); refusing to skip the fence')
        info=sf.info(str(source_wav))
        end=origin+info.frames/info.samplerate
        rs=origin if render_start is None else render_start
        re_=end if render_end is None else render_end
        claimant=_lines.new_claimant(_lines.window_key(rs,re_))
        _lines.register_window(store,job_id=job_id,revision=revision,claimant=claimant,render_range=[rs,re_],
                               analysis_range=[origin,end],fence=fence)
        try:
            return self._process(source_wav,origin,captions,folder,FencedStore(store,fence) if fence else store,job_id,
                                 owner,render_start=render_start,render_end=render_end,revision=revision,
                                 claimant=claimant,fence=fence,**options)
        finally:
            try:_lines.release(store,job_id=job_id,revision=revision,claimant=claimant,reason='window_finished')
            except sqlite3.Error:pass        # unreleased rows expire with their fence, lease or dead holder

    def _process(self,source_wav,origin,captions,folder,store,job_id,owner,*,render_start=None,render_end=None,revision=1,
                 prepare_only=False,source_channel_layout=None,source_identity=None,subtitle_choice=None,claimant=None,
                 fence=None,final_window=False):
        """``source_channel_layout`` is the selected ffprobe stream (or its layout).

        ``final_window`` (keyword, default False): this is the movie's LAST chunk. Only then, when the decoded audio
        ends inside the render range (render_start < decoded end < render_end, e.g. the audio stream ends before the
        container duration), the render range ends at the exact decoded end (report['render_end']); nothing is padded,
        shifted or invented. Every other window whose decoded audio is short still fails.

        The decoded WAV's own channel mask is also checked. Six channels need
        explicit 5.1 or 5.1(side) evidence; unknown or contradictory evidence
        fails here, before separation, recognition or synthesis.

        ``source_identity`` ({'source_fingerprint', 'audio_index'}) enables the
        persisted kept-original ledger shared by every window and seek of this
        job revision. Without it protection stays window-local and the report
        says so (``cross_window_persistence: False``).
        """
        self._audio_stream=source_channel_layout if isinstance(source_channel_layout,dict) else None
        import numpy as np
        import soundfile as sf
        import torch
        from scipy.signal import resample_poly
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter()
        original,rate=sf.read(source_wav,dtype='float32',always_2d=True)
        self._admission_window=_beta.admission_window(self.config,job_id=job_id,revision=revision,origin=origin,
            rate=rate,source_identity=source_identity,folder=folder,source_wav=source_wav)
        if rate!=48000:raise ValueError('Actor pipeline needs the original 48 kHz channel layout')
        if original.shape[1] not in (1,2,6):raise ValueError('Resolve the channel layout before dubbing')
        layout_evidence=resolve_channel_layout(original.shape[1],source=source_channel_layout,wav=wav_format(source_wav))
        layout=layout_evidence['layout']
        lfe=3 if original.shape[1]==6 else None
        end=origin+len(original)/rate
        render_start=origin if render_start is None else render_start
        render_end=end if render_end is None else render_end
        if final_window is True and render_start<end<render_end:render_end=end   # exact decoded geometry, last chunk only
        if not origin<=render_start<render_end<=end:raise ValueError('Render range is outside the analyzed audio')
        first_pass=removal=None;fp_scope=fp_wall=None
        source51=original if original.shape[1]==6 else None   # the film's own 5.1 (the first pass replaces `original` by its stereo downmix)
        surround_source=None                                   # (5.1 original, its layout) for the surround mix; first-pass lane only
        line_voice_mode=_beta.beta_settings(self.config) is not None
        if _fpf.enabled(self.config):
            # C's validated one-pass Demucs bundle: processing STEREO is the working original, raw vocals feed
            # ASR/speakers/references/pan, removal stem feeds ONLY the mix; source lineage stays separate.
            from . import first_pass_parent as _first_pass
            fp_scope=_subs.plan(self.config,original,rate,origin,captions,lfe,None)
            fp_started=time.perf_counter()
            first_pass=_first_pass.run(self.config,owner,folder=folder,original_source_wav=source_wav,
                source_layout_evidence=layout_evidence,origin=origin,frames=len(original),scope=fp_scope)
            fp_wall=time.perf_counter()-fp_started
            if first_pass is None:raise ValueError('demucs_first_pass is enabled but no first-pass bundle was returned')
            fp_arrays=_fpf.arrays(first_pass,len(original),rate)
            source_layout_evidence=layout_evidence
            if source51 is not None:surround_source=(source51,source_layout_evidence['layout'])
            original,speech,removal=fp_arrays['processing'],fp_arrays['raw_vocals'],fp_arrays['removal_stem']
            layout_evidence=_fpf.layout_evidence(first_pass);layout='stereo';lfe=None
            if self._admission_window is not None:
                self._admission_window.update(
                    source_wav={'path':str(Path(first_pass['processing']['wav']).resolve()),'sha256':first_pass['processing']['sha256']},
                    speech_stem={'path':str(Path(first_pass['raw_vocals']['wav']).resolve()),'sha256':first_pass['raw_vocals']['sha256']},
                    original_source=first_pass['original_source'],first_pass_key=first_pass['key'])
        caption_inputs=_ctf.caption_inputs(line_voice_config(self.config),folder,captions,subtitle_choice,origin,end)
        # beta.5 fix switches: Whisper's two-part no-speech rule in the first-pass lane;
        # caption-edge pause split and start-owned caption issues with caption_targets.
        whisper_rule=first_pass is not None
        caption_rules=_ctf.enabled(self.config)
        edge_pause=CAPTION_EDGE_PAUSE_SECONDS if caption_rules else None
        # v2: channel-aware ASR input (first pass). v3: one cue-start ownership rule with boundary
        # original-audio fallback, placement floor and the atomic line ledger (caption_targets).
        if caption_rules:ownership_modules_verified()
        fix_record=({'version':BETA5_ASR_FIX_VERSION,'whisper_no_speech':whisper_rule,'caption_edge_pause':edge_pause,
                     'caption_issue_owner':'speech-start' if caption_rules else 'overlap',
                     'asr_input_policy':ASR_INPUT_POLICY if whisper_rule else None,
                     'dialogue_ownership':{'version':_own.VERSION,'line_ledger':_lines.VERSION,
                                           'modules':dict(OWNERSHIP_MODULE_SHA256)} if caption_rules else None}
                    if whisper_rule or caption_rules else None)
        if self._admission_window is not None and caption_inputs is not None:self._admission_window['caption_inputs']=caption_inputs
        ledger=DialogueLedger(store,job_id,revision)
        canonical=ledger.between(origin,end)
        protection=self.protection_ledger(store,job_id,revision,source_identity,layout)
        pcm_identity=hashlib.sha256(np.ascontiguousarray(original).tobytes()).hexdigest()
        plan_path=folder/'actor-prepared-plan.json'
        stem_path=folder/'speech-estimate.wav'
        key_parts=[pcm_identity,rate,list(original.shape),origin,render_start,
            render_end,revision,self.config.engine_fingerprint(),captions,layout,
            # The configured speaker policy (cheap, no model); the effective policy itself is in the report.
            {'speaker_clustering_policy':getattr(self.config,'data',self.config).get('speaker_clustering_policy','community1-stock'),
             'analysis_backend':'analysis-service' if self.analysis_service is not None else 'local-cpu'}]
        if protection:key_parts.append(protection.key)
        if first_pass is not None:key_parts.append(_fpf.record(first_pass))
        from . import russian_corrections
        if isinstance(source_channel_layout,dict) and source_channel_layout.get('kevflix_youtube_id'):
            key_parts.append({'youtube_dialogue':'live-audio-v1','spoken_clock':_clock.VERSION})
        if caption_inputs is not None:key_parts.append(_ctf.key_part(caption_inputs))
        if fix_record is not None:key_parts.append(fix_record)
        unit_policy=({'version':_units.POLICY_VERSION,'helper_sha256':file_hash(Path(_units.__file__)),
                      'voice_policy':VOICE_POLICY_VERSION} if line_voice_mode else None)
        if unit_policy is not None:key_parts.append(unit_policy)
        plan_key=hashlib.sha256(json.dumps(key_parts,sort_keys=True).encode()).hexdigest()
        prepared={}
        if plan_path.is_file():
            try:prepared=json.loads(plan_path.read_text(encoding='utf-8'))
            except (ValueError,OSError):prepared={}
        if prepared.get('key')==plan_key and (first_pass is not None or stem_path.is_file()):
            known=store.speakers(job_id)
            required_voice_ids={c['speaker'] for c in prepared.get('cues') or ()}
            unchanged=all((line_voice_mode and voice.get('line_reference',{}).get('version')==LINE_REFERENCE_VERSION
                           or movie_voices.stored_voice(known,ident)==voice) and
                (file_hash(voice['reference'])==voice['reference_sha256'] if voice.get('reference') else
                 ident not in required_voice_ids and not ident.startswith('line-'))
                for ident,voice in prepared['voices'].items())
            if unchanged and (_fpf.prepared_matches(prepared,first_pass) if first_pass is not None
                              else file_hash(stem_path)==prepared.get('speech_sha256')):
                if first_pass is None:speech,stem_rate=sf.read(stem_path,dtype='float32',always_2d=True)
                else:stem_rate=rate
                if speech.shape!=original.shape or stem_rate!=rate:raise ValueError('Prepared dialogue geometry changed')
                if prepared.get('channel_layout')!=layout:raise ValueError('Prepared channel layout changed')
                _validate_policy(prepared.get('original_audio_policy'),origin=origin,end=end,
                    beta_original_fallback=prepared['report'].get('beta_original_fallback'),beta_enabled=_beta.beta_settings(self.config) is not None,
                    synthesis_cues=prepared['cues']+ownership_accounted(prepared['report'],prepared.get('all_cues')),
                    channel_layout=layout,channels=original.shape[1],
                    all_cues=prepared.get('all_cues'),speech_regions=prepared['report'].get('raw_turns'),
                    render_start=render_start,render_end=render_end)
                report=prepared['report'];report['preparation_reused']=True;report['memory_stages']=[]
                if self._admission_window is not None:
                    # The effective backend policy recorded when this plan was analysed (receipts stay honest).
                    self._admission_window['speaker_policy']=report.get('speaker_policy')
                owner.check()
                if prepare_only:
                    report.update(state='prepared',elapsed_seconds=time.perf_counter()-started)
                    if fence is not None:_lines.check_fence(store,fence)
                    return report
                return self._render_prepared(original,speech,rate,origin,end,prepared['cues'],prepared['all_cues'],
                    prepared['voices'],folder,store,job_id,owner,revision,report,started,protection=protection,removal=removal,
                    claimant=claimant,fence=fence,surround_source=surround_source)
        owner.check()
        if self.require_prepared_plan:
            # The scheduler permitted this render alongside another window's preparation only because the actor
            # plan was committed. A stale plan must not silently enter binding/reference admission in parallel.
            raise PreparedPlanRequired('Prepared actor plan is no longer reusable; defer fresh reference work')
        if first_pass is None:
            if file_hash(self.config['cinematic_checkpoint'])!=CHECKPOINT_SHA256:
                raise ValueError('Cinematic checkpoint changed')
            separator_sources=Path(self.config['cinematic_code_root'])/'src'
            # WAV PEAK metadata can contain a write timestamp; unchanged decoded
            # samples still represent the same inference input.
            identity=[pcm_identity,rate,list(original.shape),CHECKPOINT_SHA256,file_hash(Path(__file__).with_name('cinematic.py')),
                [(str(p.relative_to(separator_sources)),file_hash(p)) for p in sorted(separator_sources.rglob('*.py'))],
                int(self.config['cpu_threads']),torch.__version__,5]
            scope=_subs.plan(self.config,original,rate,origin,captions,lfe,self.separator)
            if scope is not None:identity.append(scope['key'])
            separation_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            stem_path=folder/'speech-estimate.wav';stem_receipt=folder/'speech-estimate.json'
            cached=json.loads(stem_receipt.read_text()) if stem_receipt.is_file() else {}
            if cached.get('key')==separation_key and stem_path.is_file() and file_hash(stem_path)==cached.get('sha256'):
                speech,stem_rate=sf.read(stem_path,dtype='float32',always_2d=True)
                if speech.shape!=original.shape or stem_rate!=rate:raise ValueError('Cached dialogue geometry changed')
                separation={**cached['metrics'],'original_compute_seconds':cached['metrics']['seconds'],'seconds':0,'cache_reused':True}
            else:
                if self.separator is None:
                    self.separator=CinematicSeparator(self.config['cinematic_checkpoint'],self.config['cinematic_code_root'],
                        threads=min(8,int(self.config['cpu_threads'])),batch_channels=5)
                speech,separation=_subs.separate(self.separator,original,rate,origin,lfe,owner,scope)
                sf.write(stem_path,speech,rate,subtype='FLOAT')
                atomic_json(stem_receipt,{'key':separation_key,'sha256':file_hash(stem_path),'metrics':separation})
        else:
            separation=_fpf.separation(first_pass,fp_scope,fp_wall)
        channels=[i for i in range(original.shape[1]) if i!=lfe]
        asr_input=None
        if first_pass is None:
            # Use the strongest dialogue channel, avoiding phase cancellation in a
            # downmix. Independent off-axis/overlapping lines remain review cases.
            analysis=speech[:,max(channels,key=lambda c:float(np.mean(speech[:,c]**2))) ]
            recognition=resample_poly(analysis,1,3).astype('float32')
        else:
            # The processing downmix put centre dialogue at -10.7 dB (5.1 ITU);
            # restore it to unity for ASR and speaker analysis.
            recognition,asr_input=first_pass_recognition(speech,source_layout_evidence.get('layout'),
                (first_pass.get('processing') or {}).get('transform'),local_gain=asr_local_gain_enabled(self.config))
        analysis_wav=folder/'dialogue-16k.wav'
        sf.write(analysis_wav,recognition,16000,subtype='PCM_16')
        owner.check()
        # Raw inference below goes directly through the current owner's AnalysisService clients. The one
        # authoritative raw cache (ASR/MT, diarization, embeddings incl. those inside refine_utterances) is in the
        # GPU child; a rebinding therefore re-runs only the cheap decisions here.
        stamp=time.perf_counter();segments,language=self._window_speech(owner,analysis_wav,len(recognition)/16000.,job_id,render_start)
        language_spans,language_corrections=[],[]
        if overlap_policy(self.config)['language_correction'] and language.get('basis')!='declared':
            segments,language_corrections,language_spans=self._correct_languages(owner,analysis_wav,recognition,segments,language,folder)
        timing={'separation':separation['seconds'],'asr':time.perf_counter()-stamp}
        owner.check()
        speaker_policy=self._speaker_policy(owner)
        if self._admission_window is not None:self._admission_window['speaker_policy']=speaker_policy
        bank=SpeakerBank(store,job_id,self.config)
        known_speakers=bank.reference_vectors(lambda samples:self._speaker_client(owner).embed(samples))
        stamp=time.perf_counter();turns,aligned,vectors=self._speaker_client(owner).analyze(analysis_wav,origin,**_diart.analyze_options(self.config,source_identity))
        rescue_records=[];rescue_plan=[]
        if self.config['asr_caption_gap_rescue']:
            rescue_plan=[(a,b,'caption-gap') for a,b in rescue_windows(segments,turns,captions,origin,end,whisper_no_speech=whisper_rule)]
        if not rescue_plan and overlap_policy(self.config)['speech_gap_rescue']:
            # F16: no caption points at missed speech (no subtitles, or they are covered): look where the detector heard
            # someone speak and the recognizer wrote nothing, and read only what the sound classifier also calls speech.
            gaps=speech_gap_windows(segments,turns,origin,end,render_start=render_start,render_end=render_end,
                                    whisper_no_speech=whisper_rule)
            rescue_plan=[(a,b,'speech-gap') for a,b in self._speech_like(owner,analysis_wav,gaps,origin)]
        for index,(begin,stop,basis) in enumerate(rescue_plan):
            owner.check();rescue_started=time.perf_counter()
            path=folder/f'asr-rescue-{index}.wav'
            sf.write(path,recognition[round((begin-origin)*16000):round((stop-origin)*16000)],16000,subtype='PCM_16')
            recovered,_=self._speech(owner,path,language['language'] if language['probability']>=.65 else None,vad=False)
            segments,added=merge_rescue(segments,recovered,begin-origin,whisper_no_speech=whisper_rule,label=basis+'-no-vad')
            rescue_records.append({'start':begin,'end':stop,'added_segments':added,'seconds':time.perf_counter()-rescue_started,
                                   'transcript':recovered,'vad_filter':False,'basis':basis})
        # Include speech-gap recovery in the agreement check. A recovered
        # fragment can overlap a number in the primary reading.
        russian_checks=[]
        spare=review_budget(store,job_id,revision,render_start,render_end,
            bool((self._audio_stream or {}).get('kevflix_youtube_id') and language['language']=='ru'))
        if line_voice_mode and language['language']=='ru':
            def reread(start=None,stop=None,spoken_numbers=True):
                owner.check()
                if start is None:
                    return self._speech(owner,analysis_wav,'ru',vad=False)[0]
                path=folder/'spoken-numbers.wav'
                sf.write(path,recognition[round(start*16000):round(stop*16000)],16000,subtype='PCM_16')
                return self._language_client(owner).speech(path,'ru',vad=False,spoken_numbers=spoken_numbers)[0]
            review_start=time.perf_counter()
            segments,russian_checks=russian.review(segments,len(recognition)/16000.,reread)
            for edge in (render_start,render_end):
                pause = None
                if edge == render_start:
                    pause = min((t['end']-origin for t in turns
                                 if t['start'] <= edge+.45 and t['end'] > edge+3.1), default=None)
                segments,edge_checks=russian.edge_question(segments,edge-origin,len(recognition)/16000.,
                                                            reread,next_pause=pause)
                russian_checks.extend(edge_checks)
            basic_check=None      # what the first-word check may use of the basic check without spare lead
            if isinstance(source_channel_layout,dict) and source_channel_layout.get('kevflix_youtube_id'):
                from . import recognition_review, russian_speech
                try:
                    # The basic check needs the resident Russian recognizer. Without it, only spare lead pays for a review.
                    basic_start=time.perf_counter()
                    before=list(segments)
                    hold=gap_hold(store,job_id,revision,owner) if russian_speech.configured(self.config) else None
                    segments,extra=recognition_review.recover_unheard(segments,speech,original,rate,origin,
                        render_start,render_end,analysis_wav,reread,folder,self._language_client(owner),lambda:spare(.75,gap=True),
                        hold=hold,turns=turns)
                    russian_checks.extend(extra)
                    # One loud word can be all that was found of a softly spoken phrase.
                    segments,phrases=recognition_review.recover_phrases(segments,before,extra,speech,original,rate,origin,
                        render_start,render_end,analysis_wav,reread,folder,self._language_client(owner),lambda:spare(.75,gap=True),
                        hold=hold,turns=turns)
                    russian_checks.extend(phrases)
                    if hold is not None:
                        basic_check=dict(hold=hold,spent=time.perf_counter()-basic_start,checks=extra+phrases)
                except (MovieConfigurationError,MovieContentFallback) as exc:
                    russian_checks.append(dict(kind='acoustic_gap',result=type(exc).__name__))
                segments,gap_checks=russian.restore_gaps(segments,turns,origin,render_start,render_end,reread)
                russian_checks.extend(gap_checks)
                if spare():
                    from . import word_review
                    segments,interior=word_review.recover(segments,turns,origin,render_start,render_end,
                        len(recognition)/16000.,reread,lambda:spare(.35))
                    russian_checks.extend(interior)
                    segments,crosschecks=recognition_review.recover(segments,turns,origin,render_start,render_end,
                        len(recognition)/16000.,reread,original,rate,folder,self._language_client(owner),lambda:spare(.5))
                    russian_checks.extend(crosschecks)
            segments,turn_checks=russian.restore_turns(segments,turns,origin,render_start,render_end,reread)
            russian_checks.extend(turn_checks)
            if basic_check or spare():
                # Last, so that it never delays the retries above. Only a YouTube window has spare lead or a basic check.
                from . import recognition_review
                segments,first_words=recognition_review.recover_first_word(segments,turns,origin,render_start,render_end,
                    len(recognition)/16000.,reread,speech,original,rate,folder,self._language_client(owner),lambda:spare(.5),
                    **(basic_check or {}))
                russian_checks.extend(first_words)
            if spare():
                # A line that breaks off in "..." while its speaker goes on. Only spare lead pays for this one.
                from . import recognition_review
                segments,tails=recognition_review.recover_tail(segments,turns,origin,render_start,render_end,
                    len(recognition)/16000.,reread,speech,original,rate,folder,self._language_client(owner),lambda:spare(.75))
                russian_checks.extend(tails)
            elapsed=time.perf_counter()-review_start
            timing['asr']+=elapsed
            stamp+=elapsed
        second_readings=[]
        if overlap_policy(self.config)['second_reading']:
            segments,second_readings=self._second_readings(owner,recognition,segments,turns,origin,language,folder,whisper_rule)
        if (first_pass is not None and prepare_only and not origin and not render_start and not canonical
                and isinstance(source_channel_layout, dict) and source_channel_layout.get('kevflix_youtube_id')
                and source_identity):
            from . import opening
            def music_events(pcm, spans):
                import tempfile
                try:
                    with tempfile.TemporaryDirectory(dir=folder) as scratch:
                        mix = Path(scratch) / 'music.wav'
                        sf.write(mix, pcm, 16000, subtype='FLOAT')
                        return self._language_client(owner).audio_events(mix, spans)
                except (MovieConfigurationError, MovieContentFallback):
                    return []
            opening.check_music(owner, job_id, revision, source_identity, original, speech,
                                rate, segments, captions, music_events)
        if (line_voice_mode and isinstance(source_channel_layout,dict)
                and source_channel_layout.get('kevflix_youtube_id')
                and _units.non_english_source(language['language'])):
            segments=_units.separate_turns(segments,turns,origin)
        identity_units=speaker_units(segments,aligned,captions,origin,whisper_no_speech=whisper_rule)
        owner.check()
        refined,refined_vectors,speaker_evidence=self._speaker_client(owner).refine_utterances(recognition,16000,identity_units,vectors,origin,speech_regions=turns,known_speakers=known_speakers,
            **({'whisper_no_speech':True} if whisper_rule else {}))
        timing['asr_rescue']=sum(r['seconds'] for r in rescue_records)
        timing['speakers']=time.perf_counter()-stamp-timing['asr_rescue']
        selected=[c for c in captions if c['end']>origin and c['start']<end]
        policy_knobs=overlap_policy(self.config)
        cues,issues,discarded=plan_dialogue(segments,refined,selected,origin=origin,speech_regions=turns,
            whisper_no_speech=whisper_rule,caption_edge_pause=edge_pause,minimum_probability=policy_knobs['min_probability'],
            overlap_fraction=policy_knobs['word_fraction'],word_floor=policy_knobs['word_floor'],
            low_word_share=policy_knobs['low_word_share'],keep_untimed_text=policy_knobs['keep_untimed_words'],
            language=language['language'] if line_voice_mode else None)
        if line_voice_mode:cues,issues=_units.absorb_stubs(cues,issues)
        for cue in cues:
            # Owner rule (2026-10-19): laughter, sound tags, music marks and Whisper's invented credit lines are not speech.
            # They stay original audio: no translation, no voice, nothing removed (handled as an unclear line below).
            reason=nonverbal_reason(cue.get('text')) or sparse_speech_reason(float(cue['end'])-float(cue['start']),len(cue.get('words') or []))
            if reason:cue['unclear']=True;cue['nonverbal']=reason
        window_language=language['language']
        youtube = isinstance(source_channel_layout,dict) and source_channel_layout.get('kevflix_youtube_id')
        nonverbal_record={}
        for cue in cues:
            cue['language'],cue['language_from_audio']=cue_language(cue,language_spans,origin,window_language)
            if cue['language_from_audio'] and cue['language']=='en' and window_language!='en' and not cue.get('unclear'):
                cue['unclear']=True;cue['nonverbal']='english_audio'      # English spoken in a foreign film: it stays as it is
        if policy_knobs['nonverbal_audio']:
            nonverbal_record=self._nonverbal_audio(owner,speech,rate,origin,cues,folder,
                original=original if youtube else None,
                background=fp_arrays['background'] if first_pass is not None else None)
        raw_source_cues=None
        if line_voice_mode:
            cues,overlap_issues=_units.annotate_overlaps(cues,turns,span_seconds=policy_knobs['span_seconds'],span_fraction=policy_knobs['span_fraction'])
            issues.extend(i for i in overlap_issues if i not in issues)
        # Audit the original local labels before any grouping or ownership decision.
        audits={}
        segment_vectors={}
        for segment in segments:
            if segment['end']-segment['start']<.5 or is_no_speech(segment,whisper_rule):continue
            absolute={**segment,'start':segment['start']+origin,'end':segment['end']+origin}
            candidates=sorted(((overlap(absolute,t),t['speaker']) for t in refined),reverse=True)
            if not candidates or candidates[0][0]<=0:continue
            a,b=round(segment['start']*16000),round(segment['end']*16000)
            vector=self._embedding(owner,recognition[a:b])
            if vector is not None:
                audits.setdefault(candidates[0][1],[]).append(vector)
                segment_vectors[(a,b)]=vector
        for label,values in audits.items():
            if label not in {c['speaker'] for c in cues}:continue
            if len(values)>=3:
                scores=[cosine(a,b) for i,a in enumerate(values) for b in values[i+1:]]
                if sum(s<.3 for s in scores)>len(scores)*.4:
                    issues.append({'kind':'possible_merged_speakers','speaker':label,
                                   'minimum_similarity':min(scores),'utterances':len(values)})
        if line_voice_mode:
            raw_source_cues=copy.deepcopy(cues)
            if youtube and policy_knobs['fragment_seconds']:
                def segment_probe(c):
                    return segment_vectors.get((round((c['start']-origin)*16000),round((c['end']-origin)*16000)))
                def can_clone(c):
                    try:
                        plan=line_reference_plan(c,turns,origin=origin,end=end,rate=rate,
                            limit=self.config['actor_reference_seconds'],neighbor_cues=cues)
                    except ValueError:
                        return False
                    a,b=plan['source_interval']
                    # A quiet lead-in can help a short reply reach the minimum
                    # reference length. Never cross another utterance or trim words.
                    eps=1/rate
                    return (c['start']-.30 <= a <= c['start']+eps and c['end']-eps <= b <= c['end']+.15
                            and not any(t['id']!=c['id'] and t['start']<b-eps and t['end']>a+eps for t in cues))
                movie_voices.mark_replies(cues,nonverbal_record,segment_probe,can_clone)
            cues,issues=_units.group_spoken_dialogue(cues,selected,turns,origin=origin,end=end,
                evidence=nonverbal_record if youtube else None,segments=segments,
                render_start=render_start,render_end=render_end,
                issues=issues,merged_labels={i['speaker'] for i in issues if i.get('kind')=='possible_merged_speakers'},
                caption_edge_pause=CAPTION_EDGE_PAUSE_SECONDS,fragment_seconds=policy_knobs['fragment_seconds'])
            if youtube and (caption_rules or canonical):
                cuts = (russian_corrections.previous_cuts(folder,protection.scope,revision,render_start)
                        if youtube and caption_rules and protection and
                        any(c['start'] < render_start < c['end'] for c in cues) else ())
                def compare_turns(a,b,c,d):
                    def voice(x,y):
                        return self._embedding(owner,recognition[round((x-origin)*16000):round((y-origin)*16000)])
                    left,right=voice(a,b),voice(c,d)
                    if left and right and any(left) and any(right):return cosine(left,right)
                def turn_pitch(a,b):
                    return _periodic_pitch(recognition[round((a-origin)*16000):round((b-origin)*16000)],16000)
                cues=russian_corrections.split_exchanges(cues,issues,canonical,render_start,
                    window=(origin,render_end,end) if youtube and caption_rules else None,
                    prepared=cuts,revision=revision,compare=compare_turns,turns=turns,pitch=turn_pitch)
            if youtube:
                from .speech_activity import sharp_onset,span_activity_intervals
                def active_onset(a,b):
                    return span_activity_intervals(speech,rate,a,b,origin,pad_before=0.,pad_after=0.,lfe_index=lfe)
                def syllable_onset(t):
                    return sharp_onset(speech,rate,t,origin,lfe_index=lfe)
                from .call_span import recover_call_spans
                recover_call_spans(cues,turns,segments,nonverbal_record,speech,rate,origin=origin,
                    start=render_start,end=render_end,claimed=canonical,lfe_index=lfe)
                _units.recover_early_onsets(cues,turns,render_start,render_end,active_onset,syllable_onset,claimed=canonical)
        # A performed foreign phrase can span several Russian ASR fragments.
        # Preserve the actor's delivery instead of synthesizing guessed words.
        for cue in cues:
            if (not cue.get('unclear') and cue.get('language') in ('ru','rus')
                    and russian.performed_french(cue.get('text',''))):
                cue.update(unclear=True,nonverbal='performed_foreign_phrase')
        all_cues=cues
        ownership=None
        if caption_rules:
            # v3 single ownership by speech start: only the window holding a cue's start
            # selects it (B's caption gate rule). Every other window overlapping that cue
            # or a caption it does not own accounts for the span as a boundary item.
            # F-A (2026-10-20): a cue starting up to 4 s before this window that the previous window never dubbed
            # (ASR start jitter / an owner that could not form its unit) is adopted here, so the original language does
            # not play. Only when that window has committed (else nothing changes), only real speech (the tests an owned
            # cue meets), and a double dub is still refused by canonical_conflicts, claim_lines and the commit races.
            def committed_windows():
                try:return _lines.windows(store,job_id,revision,origin-1.,end+1.)
                except _lines.Superseded:raise
                except Exception:return None         # fail safe: no adoption without the owner's committed record
            def not_speech(cue):
                if cue.get('unclear'):return str(cue.get('nonverbal') or 'unclear')   # nonverbal text/audio, sparse speech, English audio
                if cue.get('singing'):return 'singing'
                if cue.get('overlapped') or cue.get('turn_overlap'):return 'overlapping_dialogue'
                return nonverbal_reason(cue.get('text')) or sparse_speech_reason(float(cue['end'])-float(cue['start']),len(cue.get('words') or []))
            ownership=_own.plan(all_cues,selected,turns,render_start=render_start,render_end=render_end,
                                source_identity=source_identity,caption_text=caption_text,
                                orphans={'windows':committed_windows,'canonical':canonical,'not_speech':not_speech})
            owned_ids=set(ownership['owned_cue_ids'])
            cues=[c for c in all_cues if c['id'] in owned_ids]
        else:
            cues=[c for c in all_cues if c['end']>render_start and c['start']<render_end]
        selected_ids={c['id'] for c in cues}
        issues=[i for i in issues if i.get('cue') in selected_ids or
            (i.get('kind')=='possible_merged_speakers' and i.get('speaker') in {c.get('speaker') for c in cues}) or
            (i.get('caption') and keep_caption_issue(i['caption'],render_start,render_end,speech_regions=turns,
                                                     by_speech_start=caption_rules))]
        issues.extend({'kind':'singing_requires_pitch_tempo_path','cue':c['id']} for c in cues if c.get('singing'))
        vectors=refined_vectors
        for cue in cues:
            # A refined utterance does not erase evidence of simultaneous voices.
            overlap_spans=[]
            for index,left in enumerate(turns):
                for right in turns[index+1:]:
                    if left.get('speaker')==right.get('speaker'):continue
                    shared={'start':max(left['start'],right['start']),'end':min(left['end'],right['end'])}
                    if overlap(shared,cue)>0:
                        overlap_spans.append((max(shared['start'],cue['start']),min(shared['end'],cue['end'])))
                    if overlap(shared,cue)>max(policy_knobs['span_seconds'],policy_knobs['span_fraction']*(float(cue['end'])-float(cue['start']))):
                        cue['overlapped']=True
                        issues.append({'kind':'overlapping_dialogue','cue':cue['id'],
                                       'start':max(shared['start'],cue['start']),'end':min(shared['end'],cue['end'])})
            cue['overlap_intervals']=[list(span) for span in merge_spans(overlap_spans)]
            cue['overlap_seconds']=sum(b-a for a,b in cue['overlap_intervals'])
            cue['cue_seconds']=float(cue['end'])-float(cue['start'])
        if policy_knobs['solo_relax']:
            relax_solo_overlap(cues,issues,all_cues)      # each relaxed cue records 'overlap_relaxed' on itself
        # Kept-original spans persisted by any window or earlier pass of this
        # revision bind this window: a selected cue touching one (other than
        # the identical kept cue) is a non-waivable cue-scoped blocker, and
        # scope/revision/layout mismatches are unscoped blockers.
        persisted=protection.between(origin,end,window=(origin,end),original=original,rate=rate) if protection else None
        if persisted:
            issues.extend(persisted['issues'])
            issues.extend(persisted_protection_issues(persisted['active'],cues))
        report={'origin':origin,'end':end,'language':language,'cues':cues,'issues':issues,
                'discarded':discarded,'separation':separation,'timing':timing,'actor_cloning':True,
                'human_listening_acceptance':False,'speaker_evidence':speaker_evidence,
                'raw_turns':turns,'refined_turns':refined,'transcript':segments,'asr_rescue':rescue_records,
                'speaker_analysis_units':[{'start':u['start']+origin,'end':u['end']+origin,'source_segments':u['source_segments']} for u in identity_units],
                'render_start':render_start,'render_end':render_end,
                'channel_layout':layout,'channel_layout_evidence':layout_evidence,
                # Effective backend policy (SpeakerAnalyzer.policy_metadata()) and device report; no assumed clusterer.
                'speaker_policy':speaker_policy,'analysis_devices':self._device_report(owner),
                'persisted_original_protection':None if persisted is None else {
                    'version':persisted['version'],'active':persisted['active'],
                    'stale_revision_rows':len(persisted['stale_revision']),'pcm_evidence':persisted['pcm_evidence']}}
        def save(state):
            report.update(state=state,elapsed_seconds=time.perf_counter()-started)
            from .resource_budget import ResourceBudget
            report.setdefault('memory_stages',[]).append({'stage':state,'ram_free_mib':ResourceBudget.ram_free()})
            fenced_json(store,fence,folder/'actor-receipt.json',report)
            return report
        if first_pass is not None:
            report.update(source_channel_layout=source_layout_evidence.get('layout'),
                          source_channel_layout_evidence=source_layout_evidence,first_pass=_fpf.record(first_pass))
        if fix_record is not None:report['beta5_asr_fix']={**fix_record,'asr_input':asr_input}
        if language_corrections:report['language_corrections']=language_corrections
        if second_readings:report['asr_second_readings']=second_readings
        if russian_checks:report['russian_checks']=russian_checks
        if nonverbal_record:report['nonverbal_evidence']=nonverbal_record
        if unit_policy is not None:
            report['dialogue_unit_policy']=dict(unit_policy)
            report['dialogue_raw_cues']=raw_source_cues
        if ownership is not None:
            decisions,_=_own.decide(ownership['items'],canonical,render_start=render_start,render_end=render_end,
                canonical_intervals=_ctf.canonical_intervals,take_span=take_span,evaluated_at='prepare')
            report['beta_dialogue_ownership']={**ownership,'decisions':decisions,'source_identity':source_identity}
        if not cues and not turns and not segments and not canonical:
            # v3: a no-dialogue window still records that it rendered (original audio, nothing carried), so an
            # owner's take never overruns into it unheard; if a take arrived meanwhile it renders to carry it.
            if ownership is None or record_no_dialogue_window(store,job_id,revision,report,origin,end,claimant,fence):
                report.update(audio=str(source_wav),sha256=file_hash(source_wav),mode='no-dialogue')
                return save('ready')
            canonical=ledger.between(origin,end)
        if self.config['overlap_checkpoint'] and any(i['kind']=='overlapping_dialogue' for i in issues):
            report['overlap_diagnostics']=self.inspect_overlaps(recognition,origin,issues,language,vectors,folder,owner)
        # Every gate classifies natural short exceptions over all window cues,
        # complete raw speech regions and the cumulative issue list. Only
        # approved short-original and beta fallback cues leave synthesis;
        # remaining global, singing, clipping and unmapped issues still block.
        # report['cues'] stays the complete selected list.
        active=list(cues);kept_ids=set()
        # Keep the detector's local-label namespace across every policy recompute after actor binding.
        cue_local_speakers={c['id']:c.get('speaker') for c in cues}
        line_voices={}
        def blocked():
            nonlocal active,kept_ids
            policy_issues,fallback=_beta.split_cue_fallbacks(self.config,issues,cue_speakers=cue_local_speakers)
            policy=classify_original_audio(all_cues,turns,policy_issues,origin=origin,end=end,
                render_start=render_start,render_end=render_end,canonical=canonical)
            kept_ids=set(policy['preserved_cue_ids'])|set(fallback)
            if _beta.beta_settings(self.config):
                report['beta_original_fallback']=fallback
                # Retain the detector's full reasons/scores as well as the per-cue classification.
                report['beta_cue_fallback_issues']=[dict(i) for i in issues if i not in policy_issues]
                report['beta_fallback_local_speakers']=dict(cue_local_speakers)
            active=[c for c in cues if c['id'] not in kept_ids]
            # A separate list: later readback/timing issues must not alter the policy receipt.
            report.update(original_audio_policy=policy,issues=list(policy['remaining_issues']),
                          synthesis_cue_ids=[c['id'] for c in active],kept_original_cue_ids=policy['preserved_cue_ids'])
            return bool(policy['remaining_issues'])
        if line_voice_mode:
            report['line_voice_policy']={'version':LINE_REFERENCE_VERSION,
                'voice_policy':VOICE_POLICY_VERSION,'bank_reference_min_seconds':BANK_REFERENCE_MIN_SECONDS,
                'prefer_own_reference_seconds':prefer_own_seconds(self.config),
                'identity_gate':False,'identity_verified':False,
                'overlap_policy':'whole-cue-original-splitting-deferred',
                'caption_target_switch':'actor_beta.caption_targets',
                'caption_targets_for_synthesis':False,'ownership_uses_configured_switch':caption_rules,
                'english_policy':'aligned-per-cue-English-caption-else-clear-source-translation',
                'reference_min_seconds':1.0,'source':'raw_vocals' if first_pass is not None else 'speech-estimate'}
            # Local clustering and bank matching remain evidence, never a substitute
            # for the line's own source sample or a requirement to use that sample.
            identity=[];remaining=[];merged_labels=set()
            for issue in issues:
                mapped_merge=(issue.get('kind')=='possible_merged_speakers' and issue.get('speaker') is not None
                              and issue['speaker'] in set(cue_local_speakers.values()))
                if mapped_merge:merged_labels.add(issue['speaker'])
                if (issue.get('kind')=='speaker_unresolved' and issue.get('cue') in selected_ids) or mapped_merge:
                    identity.append(dict(issue))
                else:remaining.append(issue)
            issues[:]=remaining
            report['line_identity_diagnostics']=identity
            merged_cue_ids={cid for cid,label in cue_local_speakers.items() if label in merged_labels}
            # F22: 'blocked' lists a line only when its extension really is refused (reference_extend_merged_labels off); the
            # lines on a possibly merged label are always listed under their own name.
            report['line_reference_merged_label_cues']=sorted(merged_cue_ids)
            report['line_reference_extension_blocked']={cid:'possible_merged_speakers' for cid in sorted(merged_cue_ids)
                                                        if not overlap_policy(self.config)['extend_merged']}
            for cue in all_cues:
                cue['local_speaker']=cue.get('speaker')
            for cue in cues:
                if cue.get('caption'):cue['caption_not_used']='subtitles-are-viewing-only'
                if cue.get('overlapped') or cue.get('turn_overlap') is True:
                    if not any(i.get('kind')=='overlapping_dialogue' and i.get('cue')==cue['id'] for i in issues):
                        issues.append({'kind':'overlapping_dialogue','cue':cue['id']})
                    continue
                if cue.get('singing'):continue
                if cue.get('unclear') and cue.get('translation')!='aligned-English-caption':
                    issues.append({'kind':'uncertain_transcript','cue':cue['id']});continue
        if blocked():return save('needs_review')
        # A word-uncertain cue must reach the caption planner with a chance to bind its local speaker.
        # Only this one fallback is provisional; short-policy and all other fallback reasons stay excluded.
        short_preserved=set(report['original_audio_policy']['preserved_cue_ids'])
        before_caption_fallback=report.get('beta_original_fallback') or {}
        caption_binding_ids={c['id'] for c in cues if caption_inputs is not None and c['id'] not in short_preserved
            and set(before_caption_fallback.get(c['id']) or ())=={'unclear_dialogue_without_aligned_caption'}}
        binding_cues=[c for c in cues if c['id'] not in kept_ids or c['id'] in caption_binding_ids]
        binding_ids={c['id'] for c in binding_cues}
        needed={cue_local_speakers[c['id']] for c in binding_cues if cue_local_speakers.get(c['id']) is not None}
        if line_voice_mode:needed-=merged_labels
        binding_vectors={k:v for k,v in vectors.items() if k in needed}
        mapping,problems=bank.bind(binding_vectors)
        bind_decisions={label:{**value,'candidates':list(value.get('candidates') or ())}
                        for label,value in (getattr(bank,'last_bind_evidence',{}) or {}).items()}
        report['speaker_binding_evidence']={'stage':'prepare','caption_assist_cue_ids':sorted(caption_binding_ids),
                                            'local_decisions':bind_decisions,'cues':{},'identity_gate':not line_voice_mode}
        report['speaker_bind_problems']=problems
        scoped=scope_bind_problems(problems,binding_cues) if not line_voice_mode else []
        issues.extend(scoped)
        unresolved={i['cue'] for i in scoped if i.get('kind')=='speaker_unresolved'}
        for cue in all_cues:
            local=cue.get('local_speaker') if line_voice_mode else cue.get('speaker')
            if cue['id'] in selected_ids:
                decision=bind_decisions.get(local)
                attempted=cue['id'] in binding_ids and local in binding_vectors
                reason=('preserved_short_policy' if cue['id'] in short_preserved else
                        'other_original_fallback' if cue['id'] not in binding_ids else
                        'no_local_speaker' if local is None else
                        'embedding_missing' if local not in binding_vectors else
                        decision.get('reason','decision_not_recorded') if decision else 'decision_not_recorded')
                report['speaker_binding_evidence']['cues'][cue['id']]={
                    'local_speaker':local,'binding_eligible':cue['id'] in binding_ids,'attempted':attempted,
                    'caption_assist':cue['id'] in caption_binding_ids,'reason':reason,
                    'decision':None if decision is None else dict(decision),'mapped_actor':mapping.get(local)}
            if line_voice_mode:
                own_floor=prefer_own_seconds(self.config)
                mode=_units.voice_mode(local,bind_decisions,merged_labels,cue_seconds=float(cue['end'])-float(cue['start']),
                    prefer_own_seconds=own_floor)
                ident=mapping.get(local)
                if mode=='bank' and ident is None:raise ValueError('Bank voice mode has no captured mapping')
                cue['speaker']=ident if mode=='bank' else 'line-'+cue['id']
                cue['voice_source']={'version':'voice-source-v1','mode':mode,'local_speaker':local,
                    'bank_ident':ident,'bind_reason':(bind_decisions.get(local) or {}).get('reason'),
                    'line_reason':None if mode=='bank' else 'merged_label' if local in merged_labels else
                                  ('every_line_own' if own_floor<=0 else 'prefer_own_long_line')
                                  if float(cue['end'])-float(cue['start'])>=own_floor else
                                  (bind_decisions.get(local) or {}).get('reason','unresolved_local_speaker')}
                continue
            cue['local_speaker']=cue['speaker'];cue['speaker']=mapping.get(cue['speaker'])
            if cue['id'] in binding_ids and not cue['speaker'] and cue['id'] not in unresolved:
                issues.append({'kind':'speaker_unresolved','cue':cue['id']})
        caption_plan=None
        if caption_inputs is not None:
            # Source->target policy layer: raw cues stay untouched; only source-WORD uncertainty of usable targets is
            # released, and a target whose source is still kept original is refused with its issues restored.
            caption_plan=_ctf.plan_window(caption_inputs,job_id=job_id,revision=revision,source_identity=source_identity,
                all_cues=all_cues,speaker_evidence=speaker_evidence,issues=issues,origin=origin,end=end,
                render_start=render_start,render_end=render_end,caption_text=caption_text)
            _ctf.release_word_uncertainty(issues,caption_plan)
            report['caption_target_plan']=caption_plan
        if blocked():return save('needs_review')
        if caption_plan and _ctf.settle(caption_plan,kept_ids,issues) and blocked():return save('needs_review')
        # A clean solo source excerpt of this anonymous speaker is the reference. Its source transcript is OPTIONAL:
        # all-clear phrases supply it (reference+transcript cloning); otherwise it is '' (reference-only cloning).
        # The reference is attached to the bank only AFTER admission (program-cut source excerpt, B receipt,
        # provenance, no Sem root); a refused cut is removed and its cues keep original audio.
        def bank_reference_failed(ident,reason):
            if not line_voice_mode:
                issues.extend(reference_unavailable_issues(ident,active,reason));return
            report.setdefault('bank_reference_fallbacks',{})[ident]=reason
            for cue in all_cues:
                if cue.get('speaker')!=ident:continue
                cue['speaker']='line-'+cue['id']
                cue['voice_source'].update(mode='line-own',line_reason=reason)
                for key in ('delivery', 'reference_pitch'):
                    cue['voice_source'].pop(key,None)
                report.get('movie_voices',{}).pop(cue['id'],None)
        def admit_bank(identifiers, delivery_cuts):
            for ident in sorted(identifiers):
                if bank.voice(ident).get('reference'):
                    report.setdefault('bank_reference_reuse',{})[ident]={
                        'reference_sha256':bank.voice(ident).get('reference_sha256'),
                        'reference':bank.voice(ident)['reference'],'basis':'existing-frozen-bank-reference'}
                    continue
                reference=folder/(ident+'-reference.wav')
                try:
                    eligible=delivery_cuts.get(ident) or [c for c in all_cues if c['speaker']==ident and c['id'] not in kept_ids]
                    choice=make_pure_reference(speech,_ctf.reference_cues(caption_plan,eligible),
                                          origin,rate,reference,limit=self.config['actor_reference_seconds'],speech_regions=turns,
                                          embed=lambda samples:self._embedding(owner,samples),purity_scope='reference')
                    if choice.get('purity'):report.setdefault('bank_reference_purity',{})[ident]=choice['purity']
                    # Freeze only source audio that the Vox renderer can actually use. A short/quiet/invalid candidate
                    # stays unattached; future windows may try again. Existing accepted bank references are untouched.
                    validate_reference_file(reference,limit=self.config['actor_reference_seconds'])
                    if (len(delivery_cuts.get(ident) or ()) > 1 and
                            (len(choice['intervals']) != len(delivery_cuts[ident])
                             or choice['voiced_seconds'] < overlap_policy(self.config)['bank_min'])):
                        raise ValueError('incomplete_movie_voice_pair')
                    if line_voice_mode and choice['seconds']<overlap_policy(self.config)['bank_min']:
                        raise ValueError('bank_reference_below_3_seconds')
                except ValueError as error:
                    bank_reference_failed(ident,str(error));continue
                refused=_beta.admit_reference(self.config,self._admission_window,original,speech,active,all_cues,
                    ident,bank.voice(ident),reference,choice,self.config.cache,report)
                if refused:
                    bank_reference_failed(ident,refused);continue
                bank.attach_reference(ident,reference,choice['text'],source_intervals=choice['intervals'])
        admit_bank({c['speaker'] for c in active
                    if not line_voice_mode or not c['speaker'].startswith('line-')}, {})
        if line_voice_mode:
            youtube_scene=isinstance(source_channel_layout,dict) and source_channel_layout.get('kevflix_youtube_id')
            def verify_edges(core,padded):
                owner.check()
                x=self._embedding(owner,_evidence.to_mono_16k(core,rate))
                y=self._embedding(owner,_evidence.to_mono_16k(padded,rate))
                return cosine(x,y) if x is not None and y is not None else None
            for cue in active:
                ident=cue['speaker']
                if not ident.startswith('line-'):continue
                reference=folder/(ident+'-reference.wav')
                if overlap_policy(self.config)['clip_speech_span']:
                    clip_speech_span_to_turn(cue,turns,vocal_stem=speech,origin=origin,rate=rate,
                        neighbor_cues=all_cues if youtube_scene and cue['id'] not in merged_cue_ids else ())
                try:
                    choice=make_line_reference(speech,cue,turns,origin,rate,reference,
                        limit=self.config['actor_reference_seconds'],
                        neighbor_cues=all_cues if youtube_scene else (),
                        verify_edges=verify_edges if youtube_scene and cue['id'] not in merged_cue_ids else None,
                        allow_extension=overlap_policy(self.config)['extend_merged'] or cue['id'] not in merged_cue_ids)
                    voice={'engine':'actor','actor_id':ident,'reference':str(reference.resolve()),
                           'reference_sha256':file_hash(reference),'reference_text':choice['text'],
                           'source_intervals':choice['intervals'],'line_reference':choice['line_reference']}
                    cue['line_reference']=dict(choice['line_reference'])
                    refused=_beta.admit_reference(self.config,self._admission_window,original,speech,active,all_cues,
                        ident,voice,reference,choice,self.config.cache,report)
                    if refused:raise ValueError(refused)
                    line_voices[ident]=voice
                except ValueError as error:
                    issues.append({'kind':'actor_reference_unavailable','speaker':ident,'cue':cue['id'],
                                   'reason':str(error),'provenance':LINE_REFERENCE_VERSION})
                    report.setdefault('line_reference_refusals',{})[cue['id']]=str(error)
            # F15: the film speaker of every line, when the scout has already analysed this stretch of the film. The id is a
            # record, and it may only refuse a borrowed reference (same_speaker); it never permits one.
            if _film_speakers.enabled(_beta.beta_settings(self.config)):
                film_artifact=_film_speakers.load(_film_speakers.path_for(Path(self.config.cache)/str(job_id)))
                film_state=_film_speakers.state(film_artifact,end)
                film_map=_film_speakers.map_window(turns,film_artifact,origin,end) if film_state=='ready' else {}
                report['film_speakers']={'state':film_state,'map':film_map,'lines':_film_speakers.annotate(cues,film_map),
                                         'covered_until':(film_artifact or {}).get('covered_until')}
            refused=report.get('line_reference_refusals') or {}
            def borrow(picks):
                borrowed={}
                for cue in active:
                    pick=picks.get(cue['id'])
                    if pick is None:continue
                    donor=pick['donor']
                    cue['voice_source'].update(mode='borrowed-reference',donor_cue_id=donor['id'],donor_speaker=donor['speaker'],
                        same_raw_label=pick['same_raw_label'],gap_seconds=pick['gap_seconds'],pitch_mismatch=pick['pitch_mismatch'],
                        refused_reason=refused.get(cue['id'],'scene-continuity' if pick['label_relation'] in ('scene','local-consensus') else 'reviewed-mixed-voice'),
                        label_relation=pick['label_relation'],adjacent=pick['adjacent'])
                    if 'pitch_delta' in pick:
                        cue['voice_source']['pitch_delta']=pick['pitch_delta']
                    cue['speaker']=donor['speaker']
                    borrowed[cue['id']]={'donor_cue_id':donor['id'],'donor_speaker':donor['speaker'],
                        'same_raw_label':pick['same_raw_label'],'gap_seconds':pick['gap_seconds'],'pitch_mismatch':pick['pitch_mismatch'],
                        'refused_reason':cue['voice_source']['refused_reason'],'label_relation':pick['label_relation'],'adjacent':pick['adjacent'],
                        'borrower_local_speaker':pick['borrower_local_speaker'],'donor_local_speaker':pick['donor_local_speaker']}
                if borrowed:
                    issues[:]=[i for i in issues if not (i.get('kind')=='actor_reference_unavailable' and i.get('cue') in borrowed)]
                    report.setdefault('line_reference_borrowed',{}).update(borrowed)
            if (refused or youtube_scene) and overlap_policy(self.config)['borrow_reference']:
                def has_voice(other):
                    ident=other.get('speaker')
                    return isinstance(ident,str) and (ident in line_voices or
                        (not ident.startswith('line-') and bool(bank.voice(ident).get('reference'))))
                picks=choose_pure_reference_donors(active,set(refused),has_voice,turns,strict=True,
                    neighbor_cues=all_cues if youtube_scene else (),
                    unknown_pitch_needs_same_label=overlap_policy(self.config)['donor_pitch_rule'])   # last resort: a PURE donor (same raw label, no contradicting refined label, no far pitch) or the line keeps its original audio
                periodic=retry_pitch_donors(active,refused,picks,has_voice,turns,speech,origin,rate)
                evidence=recover_short_references(active,refused,picks,turns,line_voices,speech,origin,rate,
                    lambda samples:self._embedding(owner,samples))
                if periodic:report['second_pitch_matches']=periodic
                if evidence:report['short_reference_matches']=evidence
                if youtube_scene:
                    pitch_cache={}
                    def scene_pitch(c):
                        if c['id'] in pitch_cache:return pitch_cache[c['id']]
                        a,b=(c.get('line_reference') or {}).get('source_interval') or (c['start'],c['end'])
                        lo=max(0,round((a-origin)*rate))
                        pitch_cache[c['id']]=_periodic_pitch(speech[lo:min(lo+6*rate,round((b-origin)*rate))],rate)
                        return pitch_cache[c['id']]
                    def scene_similarity(c,donor):
                        def features(row):
                            a,b=(row.get('line_reference') or {}).get('source_interval') or (row['start'],row['end'])
                            key=(round((a-origin)*16000),round((b-origin)*16000))
                            if key not in segment_vectors:
                                segment_vectors[key]=self._embedding(owner,recognition[max(0,key[0]):key[1]])
                            return segment_vectors[key]
                        left,right=features(c),features(donor)
                        return cosine(left,right) if left is not None and right is not None else None
                    # A short answer may share an unreliable raw label with the
                    # preceding speaker. Require actual acoustic corroboration.
                    decisions=check_reply_donors(active,picks,turns,refused,set(),evidence,scene_similarity,has_voice,
                                                 neighbors=all_cues)
                    if decisions:
                        report['reply_voice_checks']=decisions
                        for cid,decision in decisions.items():
                            if periodic.get(cid,{}).get('donor')!=decision.get('donor'):
                                periodic.pop(cid,None)
                    stable=stabilize_scene(active,line_voices,picks,turns,set(),scene_pitch,scene_similarity,refused,
                                           report.setdefault('scene_voice_checks',{}))
                    if stable:
                        report['scene_voice_matches']=stable
                        for cid in decisions.keys() & stable.keys():
                            decisions[cid].update(result='scene',donor=stable[cid]['donor'])
                    from .scene_consensus import extend_scene_voice, local_continuity
                    matched=local_continuity(active,all_cues,turns,line_voices,picks,
                        nonverbal_record,scene_pitch,scene_similarity)
                    if matched:
                        report['local_voice_matches']=matched
                        for cid in decisions.keys() & matched.keys():
                            decisions[cid].update(result='local-consensus',donor=matched[cid]['donor'])
                    # Settle the rest of a monologue before the movie bank
                    # chooses a different sample for each remaining line.
                    extended=extend_scene_voice(active,all_cues,turns,line_voices,picks,bind_decisions,
                        nonverbal_record,scene_pitch,scene_similarity,lambda:spare(.1))
                    if extended:
                        report['scene_run_matches']=extended
                        for cid in decisions.keys() & extended.keys():
                            decisions[cid].update(result='scene',donor=extended[cid]['donor'])
                    # Pitch, embedding and scene retries must pass the same sample check.
                    for cid, pick in list(picks.items()):
                        if not contaminated_reference(pick['donor'], all_cues, turns):
                            continue
                        picks.pop(cid)
                        for key in ('second_pitch_matches', 'short_reference_matches',
                                    'scene_voice_matches','local_voice_matches','scene_run_matches'):
                            report.get(key, {}).pop(cid, None)
                        if cid in decisions:
                            decisions[cid].update(result='rejected', reason='neighboring_speech')
                        report.setdefault('contaminated_donors', {})[cid] = pick['donor']['id']
                borrow(picks)
            report['line_reference_outcomes']=line_reference_outcomes(active,report.get('line_reference_refusals') or {},
                                                                      report.get('line_reference_borrowed') or {})
        if line_voice_mode and youtube and not caption_plan and _beta.actor_engine(self.config)=='vox':
            new_probes = set()
            def probe(c):
                a=max(0,round((c['start']-origin)*16000))
                b=min(len(recognition),a+96000,round((c['end']-origin)*16000))
                if (a,b) not in segment_vectors:
                    if len(new_probes)>=10:
                        return None
                    owner.check()
                    new_probes.add((a,b))
                    segment_vectors[a,b]=self._embedding(owner,recognition[a:b])
                return segment_vectors[a,b]
            # Keep every successful current-scene loan intact, including its
            # original speaker/receipt. Only replace independent samples.
            loans = report.get('line_reference_borrowed') or {}
            reserved = set(loans) | {v['donor_cue_id'] for v in loans.values()}
            candidates = [c for c in active if c['id'] not in reserved]
            delivery_cuts = movie_voices.assign(candidates, bank, nonverbal_record, turns, speech, rate, origin,
                _periodic_pitch, probe, report, overlap_policy(self.config)['bank_min'],
                self.config['actor_reference_seconds'], all_cues=all_cues, review=spare(.25),
                consensus=bool(youtube and language['language']=='ru'))
            report['line_voice_policy'].update(voice_policy='movie-delivery-v2',extra_voice_probes=len(new_probes))
            selected = {c['speaker'] for c in candidates if (c.get('voice_source') or {}).get('delivery')}
            admit_bank(selected, delivery_cuts)
            restored = {c['id'] for c in candidates if (c.get('voice_source') or {}).get('delivery')}
            if restored:
                report['movie_voice_recoveries'] = sorted(restored & set(report.get('line_reference_refusals', {})))
                issues[:] = [i for i in issues if not (i.get('kind')=='actor_reference_unavailable'
                                                       and i.get('cue') in restored)]
        if line_voice_mode and youtube_scene and overlap_policy(self.config)['borrow_reference']:
            # Last, so that a new actor's best lines can still found a movie
            # voice. Only lines left on separate samples are compared here.
            from .scene_consensus import continue_new_voice
            def scene_measure(c):
                a,b=c['line_reference']['source_interval']
                return movie_voices.measure(speech[round((a-origin)*rate):round((b-origin)*rate)],rate,
                                            lambda *_:scene_pitch(c))
            lending={row['donor_cue_id'] for row in (report.get('line_reference_borrowed') or {}).values()}
            picks,continued=continue_new_voice(active,all_cues,turns,line_voices,lending,nonverbal_record,report,
                                               scene_measure,scene_similarity)
            if continued:
                report['new_voice_matches']=continued
                borrow(picks)
                report['line_reference_outcomes']=line_reference_outcomes(active,report.get('line_reference_refusals') or {},
                                                                          report['line_reference_borrowed'])
        if blocked():return save('needs_review')
        stamp=time.perf_counter()
        translation_rows=[]
        for cue in active:
            owner.check()
            if _ctf.skip_source_path(caption_plan,cue):continue   # verified caption target supplies the English
            # Owner rule (2026-10-19): subtitles are for viewing only. They never supply or restyle the translation.
            if cue.get('unclear'):
                issues.append({'kind':'uncertain_transcript','cue':cue['id'],**({'reason':cue['nonverbal']} if cue.get('nonverbal') else {})})
            else:
                translation_rows.append({'id':cue['id'],'text':cue['text'],'language':cue.get('language') or language['language']})
        extra=[]
        if isinstance(source_channel_layout,dict) and source_channel_layout.get('kevflix_youtube_id'):
            extra=original_dialogue_rows(cues,report.get('beta_original_fallback') or {})
        if translation_rows or extra:
            request=folder/'translation-input.json';response=folder/'translation-output.json'
            save('translating')
            owner.check()
            answers=live_dialogue_batch(translation_rows,extra,cues,self._language_client(owner).english_batch,report)
            # Timing retries during render must see the same boundaries and
            # topic as preparation, even after a prepared-plan reload.
            hints={r['id']:russian.request(r) for r in translation_rows if r['language'] in ('ru','rus')}
            if hints:report['russian_translation_inputs']=hints
            nearby={r['id']:russian.request(r) for r in translation_rows if r['id'] not in hints
                    and (r.get('before') or r.get('after'))}
            if nearby:report['dialogue_inputs']=nearby
            atomic_json(request,translation_rows)
            # One batched call through the current owner's language client (AnalysisService GPU child, cached there).
            # A cue the translator cannot translate keeps its original audio (cue-scoped issue); the rest of the window
            # is still dubbed. Whole-call problems (model cannot load, lease ended, cancel) still raise as before.
            owner.check()
            line_seconds={c['id']:float(c['end'])-float(c['start']) for c in active}
            # A model that rambles past its token budget or answers nothing for an ordinary short line is asked again with a
            # word budget that fits the line's own length (Owner 2026-10-19: every spoken line is dubbed).
            answers=list(answers)
            def added(i):
                row=translation_rows[i]
                return row.get('language') in ('ru','rus') and isinstance(answers[i],tuple) and russian.says_more(row['text'],answers[i][0])
            more=[i for i in range(len(answers)) if added(i)]
            if more:
                second=self._language_client(owner).english_batch([russian.alone(translation_rows[i]) for i in more])
                if len(second)!=len(more):
                    raise MovieConfigurationError('translation_batch_mismatch',
                        'Translator answered %d single rows for %d'%(len(second),len(more)))
                for i,answer in zip(more,second):answers[i]=answer
            retry=[i for i,answer in enumerate(answers)
                   if (isinstance(answer,MovieContentFallback) and getattr(answer,'fault_code',None) in TRANSLATION_RETRY_CODES)
                   or (isinstance(answer,tuple) and (translation_artifact_reason(answer[0],translation_rows[i]['text'])
                       or russian.stray_mark(translation_rows[i]['text'],answer[0],translation_rows[i].get('language'))))]
            if retry:
                seconds={c['id']:float(c['end'])-float(c['start']) for c in active}
                second=self._language_client(owner).english_batch(
                    [translation_retry_row(translation_rows[i],answers[i],seconds[translation_rows[i]['id']]) for i in retry])
                if len(second)!=len(retry):
                    raise MovieConfigurationError('translation_batch_mismatch',
                        'Translator answered %d retry rows for %d'%(len(second),len(retry)))
                for i,answer in zip(retry,second):answers[i]=answer
            translated_rows=[]
            for row,answer in zip(translation_rows,answers):
                if isinstance(answer,MovieContentFallback):
                    issues.append({'kind':'uncertain_transcript','cue':row['id'],'reason':answer.fault_code})
                    continue
                if isinstance(answer,Exception):raise answer
                english,basis=answer
                english=russian.spoken_marks(row['text'],english,row.get('language'))
                artifact=translation_artifact_reason(english,row['text']) or russian.stray_mark(row['text'],english,row.get('language')) or (
                    'translation_adds_lines' if row.get('language') in ('ru','rus') and russian.says_more(row['text'],english) else None)
                if artifact:
                    # The model answered with commentary, Cyrillic or the source spelled in Latin letters: not a translation.
                    issues.append({'kind':'uncertain_transcript','cue':row['id'],'reason':artifact})
                    continue
                if already_english(row['text'],english):
                    # The line is already in English (an English scene in a foreign film): it keeps its original audio.
                    issues.append({'kind':'uncertain_transcript','cue':row['id'],'reason':'already_english'})
                    continue
                translated_rows.append({'id':row['id'],'english':english,'translation':basis})
            sources={row['id']:row for row in translation_rows}
            from . import dialogue_review
            if translated_rows and spare(2.):
                owner.check()
                optional=getattr(self._language_client(owner),'review_english',None)
                if optional:
                    reviewed=[dict(row) for row in translated_rows]
                    try:
                        review=dialogue_review.review(sources,reviewed,optional)
                    except (MovieContentFallback,MovieConfigurationError,OSError) as error:
                        if getattr(error,'fault_code',None)!='review_deadline':
                            _check_caption_failure(error)
                        owner.check()
                        report['translation_review_error']=getattr(error,'fault_code',type(error).__name__)
                    else:
                        owner.check()
                        translated_rows=reviewed
                        for row in translated_rows:
                            row['english']=russian.spoken_marks(sources[row['id']]['text'],row['english'],sources[row['id']].get('language'))
                        report['translation_review']={'checked':len(translated_rows),'retries':review}
            # Correct the full wording first: every shorter one is compared with it.
            date_repairs=dialogue_review.repair_dates(sources,translated_rows)
            need_repairs=dialogue_review.repair_needs(sources,translated_rows)
            overlong=[(row,words) for row in translated_rows if sources[row['id']].get('language') in ('ru','rus')
                      for words in [overlong_translation(row['english'],line_seconds[row['id']])] if words]
            if overlong:
                owner.check()
                second=self._language_client(owner).english_batch(
                    [russian.request(sources[row['id']],min_words=low,max_words=high) for row,(low,high) in overlong])
                if len(second)!=len(overlong):
                    raise MovieConfigurationError('translation_batch_mismatch',
                        'Translator answered %d overlong rows for %d'%(len(second),len(overlong)))
                report['translation_budgets']={row['id']:high for row,(low,high) in overlong}
                for (row,_),answer in zip(overlong,second):
                    if isinstance(answer,MovieContentFallback):continue
                    if isinstance(answer,Exception):raise answer
                    shorter=shorter_russian(sources[row['id']]['text'],row['english'],str(answer[0]).strip())
                    if shorter:
                        row.update(english=shorter,translation=answer[1],english_plain=row['english'])
            if policy_knobs['timed_translation']:
                # F13 step A: a plain translation that is clearly too short for its line is asked for once more, with a word range
                timed=self._timed_translations(owner,{row['id']:row for row in translation_rows},translated_rows,
                                               {c['id']:float(c['end'])-float(c['start']) for c in active})
                if timed:report['timed_translation']=timed
            date_repairs.update(dialogue_review.repair_dates(sources,translated_rows))
            if date_repairs:report['date_repairs']=date_repairs
            need_repairs.update(dialogue_review.repair_needs(sources,translated_rows))
            if need_repairs:report['need_repairs']=need_repairs
            if youtube:
                # Last, on wording that passed every check above: those compare the digits of the source.
                clocks=_clock.speak(sources,translated_rows)
                if clocks:report['spoken_clock']=clocks
            atomic_json(response,translated_rows)
            translated={r['id']:r for r in json.loads(response.read_text(encoding='utf-8'))}
            for cue in active:
                if cue['id'] in translated:cue.update(translated[cue['id']])
        timing['translation']=time.perf_counter()-stamp
        # Translation is the last cue mutation, so this final policy is the one
        # persisted and later recomputed from the plan's own evidence.
        if blocked():return save('needs_review')
        policy=report['original_audio_policy']
        if persisted:
            # Final policy: a persisted keep of a selected cue must be reproduced exactly.
            late=[i for i in persisted_protection_issues(persisted['active'],cues,policy) if i not in issues]
            if late:
                issues.extend(late)
                if blocked():return save('needs_review')
                policy=report['original_audio_policy']
        _validate_policy(policy,origin=origin,end=end,synthesis_cues=active+ownership_accounted(report,all_cues),channel_layout=layout,
            beta_original_fallback=report.get('beta_original_fallback'),beta_enabled=_beta.beta_settings(self.config) is not None,
            channels=original.shape[1],all_cues=all_cues,speech_regions=turns,
            render_start=render_start,render_end=render_end)
        voices={ident:(line_voices[ident] if line_voice_mode and ident.startswith('line-') else bank.voice(ident))
                for ident in {c['speaker'] for c in active}}
        if line_voice_mode:
            # The captured bind's commit view covers every mapping, even if its
            # last cue later keeps original. Preserve exact bank dicts here;
            # render uses only the subset actually requested by synthesis cues.
            voices.update({ident:bank.voice(ident) for ident in mapping.values() if ident is not None})
        # This stricter plan is for the staged progressive renderer. Existing
        # canonical takes keep their original offline placement until re-review.
        timing_regions=[{'start':t['start'],'end':t['end']} for t in turns]
        timing_regions.extend({'start':c['start'],'end':c['end']} for c in all_cues if c['id'] not in selected_ids)
        # Kept original speech is reserved source audio, not free time.
        timing_regions.extend({'start':a,'end':b} for a,b in protected_spans(policy))
        timing_regions.extend({'start':a,'end':b} for a,b in _beta.fallback_spans(report.get('beta_original_fallback') or {},all_cues))
        timing_regions.extend({'start':a,'end':b} for a,b in _subs.timing_blocked(report))
        if persisted:timing_regions.extend({'start':r['start'],'end':r['end']} for r in persisted['active'])
        if ownership is not None:
            # Non-owned speech is never free time for this window's takes.
            timing_regions.extend({'start':a,'end':b} for item in ownership['items'] for a,b in item['speech_pieces'])
        report['progressive_timing']=plan_dubbing_timing(_ctf.render_view(caption_plan,active,all_cues)[0],origin=origin,end=end,speech_regions=timing_regions)
        report['preparation_seconds']=time.perf_counter()-started
        report['preparation_reused']=False
        fenced_json(store,fence,plan_path,{'key':plan_key,'engine_fingerprint':self.config.engine_fingerprint(),
                              'voices':voices,'cues':active,'all_cues':all_cues,
                              'original_audio_policy':policy,'channel_layout':layout,
                              'channel_layout_evidence':layout_evidence,
                              'protection_scope':protection.scope if protection else None,
                              'persisted_original_protection':persisted['active'] if persisted else [],
                              **({'first_pass':_fpf.record(first_pass)} if first_pass is not None else {'speech_sha256':file_hash(stem_path)}),
                              'pcm_sha256':pcm_identity,'report':report})
        if prepare_only:return save('prepared')
        return self._render_prepared(original,speech,rate,origin,end,active,all_cues,voices,
                                     folder,store,job_id,owner,revision,report,started,protection=protection,removal=removal,
                                     claimant=claimant,fence=fence,surround_source=surround_source)

    def _render_prepared(self,original,speech,rate,origin,end,cues,all_cues,voices,
                         folder,store,job_id,owner,revision,report,started,protection=None,removal=None,
                         claimant=None,fence=None,surround_source=None):
        if report.get('beta_dialogue_ownership') is None:
            return self._render_attempt(original,speech,rate,origin,end,cues,all_cues,voices,
                                        folder,store,job_id,owner,revision,report,started,protection=protection,removal=removal,
                                        surround_source=surround_source)
        # v3 (caption_targets): one claimant (run id) holds this window's line claims across all its attempts.
        # A window whose atomic line-ledger commit lost a race to another window re-renders from a fresh snapshot
        # (the winner's commit is final; this run's claims and synthesized artifacts are kept and reused), and
        # fails closed after the limit. A take that is not audible in the rendered mix is kept original and the
        # window re-renders without it. Every unpublished claim is released on any exit.
        import copy
        import sqlite3
        pristine=copy.deepcopy((cues,all_cues,report));lost=[];inaudible=[];forced={};boosts={};ducks={}
        base_lift=DUB_DIALOGUE_LIFT_DB if _beta.beta_settings(self.config) else 0.
        if claimant is None:claimant=_lines.new_claimant(_lines.window_key(report['render_start'],report['render_end']))
        attempt=0;outcome=None
        earlier=[]        # F22: wall seconds of every attempt that had to be repeated (report['timing'] only shows the last one)
        try:
            while True:
                attempt+=1;attempt_started=time.perf_counter()
                if attempt>1:cues,all_cues,report=copy.deepcopy(pristine)
                report['beta_line_ledger']={'attempt':attempt,'lost_races':copy.deepcopy(lost),'run_id':claimant['run_id'],
                                            'chunk_fence':fence,'not_audible_retries':copy.deepcopy(inaudible),
                                            'earlier_attempt_seconds':list(earlier)}
                try:
                    return self._render_attempt(original,speech,rate,origin,end,cues,all_cues,voices,
                                                folder,store,job_id,owner,revision,report,started,protection=protection,
                                                removal=removal,claimant=claimant,fence=fence,forced=dict(forced),boosts=dict(boosts),
                                                ducks=dict(ducks),surround_source=surround_source)
                except LineCommitRace as race:
                    earlier.append(round(time.perf_counter()-attempt_started,3))
                    lost.append({'attempt':attempt,'races':race.races})
                    if len(lost)>=LINE_COMMIT_ATTEMPTS:
                        outcome={'kind':'line_ledger_commit_race','attempts':len(lost)};break
                except InaudibleTakes as error:
                    earlier.append(round(time.perf_counter()-attempt_started,3))
                    inaudible.append({'attempt':attempt,'cues':error.cue_ids,'rows':error.rows})
                    rows={row.get('take_id'):row for row in error.rows if isinstance(row,dict)}
                    fresh={};lifted=False
                    for ident in error.cue_ids:
                        if ident in forced:continue
                        step=audible_lift_step(rows.get(ident),boosts.get(ident,base_lift),
                                               one_pass=(_beta.beta_settings(self.config) or {}).get('audible_one_pass') is not False)
                        if step:
                            boosts[ident]=boosts.get(ident,base_lift)+step;lifted=True
                            continue
                        # F26: the permitted lift is not enough. Once per take, lower the bed under it (never the voice above
                        # the cap); the re-measurement decides, and a take that is still masked keeps the original.
                        depth=bed_duck_db(self.config)
                        extra=None if ident in ducks else audible_duck_step(rows.get(ident),boosts.get(ident,base_lift),depth)
                        if extra is not None:
                            ducks[ident]=depth;boosts[ident]=boosts.get(ident,base_lift)+extra;lifted=True
                        else:fresh[ident]='take_not_audible_in_render'
                    if not fresh and not lifted:
                        outcome={'kind':'take_not_audible_in_render','cues':error.cue_ids};break
                    forced.update(fresh)
        finally:
            try:_lines.release(store,job_id=job_id,revision=revision,claimant=claimant,line_ids=None,
                               reason='window_render_finished')
            except sqlite3.Error:pass        # unreleased claims expire with their fence, lease or dead holder
        cues,all_cues,report=copy.deepcopy(pristine)
        report['beta_line_ledger']={'attempt':attempt,'lost_races':lost,'not_audible_retries':inaudible,
                                    'run_id':claimant['run_id'],'status':'retries_exhausted','earlier_attempt_seconds':earlier}
        report['issues'].append(outcome)
        report.update(state='needs_review',elapsed_seconds=time.perf_counter()-started)
        fenced_json(store,fence,folder/'actor-receipt.json',report)
        return report

    def _render_attempt(self,original,speech,rate,origin,end,cues,all_cues,voices,
                        folder,store,job_id,owner,revision,report,started,protection=None,removal=None,
                        claimant=None,fence=None,forced=None,boosts=None,ducks=None,surround_source=None):
        import numpy as np
        import soundfile as sf
        issues=report['issues']
        voices={ident:voices[ident] for ident in {c['speaker'] for c in cues}}
        render_start,render_end=report['render_start'],report['render_end']
        lfe=3 if original.shape[1]==6 else None
        ledger=DialogueLedger(store,job_id,revision)
        canonical=ledger.between(origin,end)
        ownership=report.get('beta_dialogue_ownership');line_records={};line_state=None;claimed={}
        if ownership is not None:
            if fence is not None:_lines.check_fence(store,fence)       # a superseded worker stops before any work
            # Snapshot of what other windows committed: canonical takes (above) and window records.
            line_state=line_ledger_state(store,job_id,revision,report,origin,end,canonical)
            line_state['rendered']={}
        def save(state):
            report.update(state=state,elapsed_seconds=time.perf_counter()-started)
            from .resource_budget import ResourceBudget
            report.setdefault('memory_stages',[]).append({'stage':state,'ram_free_mib':ResourceBudget.ram_free()})
            fenced_json(store,fence,folder/'actor-receipt.json',report)
            return report
        layout=report.get('channel_layout')
        policy=report.get('original_audio_policy')
        if layout is None or policy is None:
            raise ValueError('Prepared actor report lacks its channel layout or original-audio policy')
        own=protected_spans(policy)
        # Persisted keeps are re-read now: a reused plan may predate another
        # window's decision. They join this window's walls and mix masks.
        persisted=protection.between(origin,end,window=(origin,end),original=original,rate=rate) if protection else None
        if persisted:
            kept=set(policy['preserved_cue_ids']);synthesis={c['id'] for c in cues}
            selected=[c for c in all_cues if c['id'] in kept or c['id'] in synthesis]
            for issue in persisted['issues']+persisted_protection_issues(persisted['active'],selected,policy):
                if issue not in issues:issues.append(issue)
            report['persisted_original_protection']={'version':persisted['version'],'active':persisted['active'],
                'stale_revision_rows':len(persisted['stale_revision']),'pcm_evidence':persisted['pcm_evidence']}
        protected=merge_spans(own,[(r['start'],r['end']) for r in persisted['active']] if persisted else [])
        # Recheck against the ledger as it is now; a reused plan may predate a
        # neighbouring window's committed take.
        for begin,stop in protected:
            for item in canonical:
                left=min(item['start'],item['replacement_start'],item['source_start'])
                right=max(item['end'],item['replacement_end'],item['source_end'])
                if min(stop+PROTECTION_TRANSITION_SECONDS,right)>max(begin-PROTECTION_TRANSITION_SECONDS,left):
                    issues.append({'kind':'kept_original_conflicts_with_canonical_take','canonical_id':item['id'],
                                   'start':begin,'end':stop})
        if issues:return save('needs_review')
        policy_protected=list(protected)      # F01: owner-policy and persisted keeps; never cut by clear_committed_takes
        source_cues,source_all_cues=cues,all_cues
        cues,all_cues=_ctf.render_view(report.get('caption_target_plan'),cues,all_cues)   # target units; raw lists untouched
        cues,beta_spans=_beta.window_fallback(self.config,report,cues,all_cues)
        if beta_spans:protected=merge_spans(protected,beta_spans)
        cues,subs_walls=_subs.fallback_unprocessed(report,cues)
        if subs_walls:protected=merge_spans(protected,subs_walls)
        if ownership is not None:
            if forced:
                # v3: takes measured inaudible in an earlier attempt's rendered mix keep original this time.
                runtime=report.setdefault('beta_runtime_fallback',{})
                for ident,reason in sorted(forced.items()):runtime.setdefault(ident,[]).append(reason)
                cues,_,_,forced_spans=_beta._cascade(report,cues,list(cues),None,all_cues)
                if forced_spans:protected=merge_spans(protected,forced_spans)
            line_state['owned_unit_spans']=[[float(c['start']),float(c['end'])] for c in report['cues']]   # every owned cue
            def claim(lines):
                return _lines.claim_lines(store,job_id=job_id,revision=revision,claimant=claimant,lines=lines,
                                          same_line=_own.significant_overlap,fence=fence)
            cues,boundary_spans,line_records,claimed=boundary_render_plan(report,ownership,cues,all_cues,canonical,ledger,
                                                                          ownership.get('source_identity'),claim=claim)
            if boundary_spans:protected=merge_spans(protected,boundary_spans)
            # Claims of units that the boundary cascade moved to original are released at once (a same-line
            # claimant elsewhere may then synthesize the line).
            kept={c['id'] for c in cues}
            idle=[r['line_id'] for ident,r in claimed.items() if ident not in kept and r['status'] in SYNTHESIS_GRANTS]
            if idle:_lines.release(store,job_id=job_id,revision=revision,claimant=claimant,line_ids=idle,
                                   reason='unit_kept_original_at_render')
        save('cloning')
        # The actor runtime is acquired only for a cue that needs a new take;
        # all-kept, no-speech and fully canonical windows never load it.
        acquired=None
        def actor():
            nonlocal acquired
            if acquired is None:
                if _beta.beta_settings(self.config):
                    if self.renderer is not None:self.renderer.close()
                    self.renderer=_beta.make_actor_renderer(line_voice_config(self.config),owner,pipeline_context=_beta.admission_context(
                        self.config,self._admission_window,original,speech,source_cues,source_all_cues,voices,self.config.cache,report=report))
                elif self.renderer is None:self.renderer=ActorRenderer(self.config,owner)
                self.renderer.owner=owner
                self.renderer.prepare_references(voices.values())
                acquired=self.renderer
            return acquired
        def take_for(cue,seed,render,keep_on_lost=False):
            """v3: a claimed line is synthesized at most once per seed: a take recorded in its claim (earlier attempt,
            crashed or released run of this window) is reused when its file still has the recorded sha256. v4: the
            take is published from a private per-claim copy (beta_line_ledger.artifact_name), never from the
            renderer's shared file. If the
            claim was lost meanwhile the take is not recorded; keep_on_lost (verification retry) returns it anyway and
            the commit refuses it (claim_not_held), otherwise LineClaimLost keeps the cue original."""
            grant=claimed.get(cue['id'])
            if grant is None:return render()
            reused=take_reused(cue,seed)
            if reused is not None:return reused
            _lines.renew(store,job_id=job_id,revision=revision,claimant=claimant,fence=fence)
            path,receipt=render()
            return take_publish(cue,seed,path,receipt,keep_on_lost)
        def take_reused(cue,seed):
            """The claim's recorded take for this seed when its file still has the recorded sha256, else None."""
            grant=claimed.get(cue['id'])
            if grant is None:return None
            key='seed-%d'%seed
            artifact=(grant.get('artifacts') or {}).get(key)
            if artifact:
                path=Path(artifact['audio'])
                if path.is_file() and file_hash(path)==artifact['receipt'].get('sha256'):
                    grant.setdefault('reused_artifacts',[]).append(key)
                    published_copy[str(path)]=path
                    return path,dict(artifact['receipt'])
            return None
        def take_publish(cue,seed,path,receipt,keep_on_lost=False):
            """Publish a fresh take of a claimed line (private per-claim copy + record_artifact). Run ONLY by the window's
            coordinator thread, in canonical cue order (FIX 6: renders may run concurrently, commits never do)."""
            grant=claimed.get(cue['id'])
            if grant is None:return path,receipt
            key='seed-%d'%seed
            # v4 (W2 P2-3): the renderer's file name is shared by every holder of this line; publish only a private
            # copy under the per-claim name, written atomically and checked against the take's own sha256.
            claims_dir=Path(self.config.cache)/job_id/'actor-utterances'/'claims'
            claims_dir.mkdir(parents=True,exist_ok=True)
            private=claims_dir/_lines.artifact_name(grant['line_id'],grant['token'],claimant['run_id'],key,
                                                    Path(str(path)).suffix or '.wav')
            temp=private.with_name(private.name+'.%d.tmp'%os.getpid())
            temp.write_bytes(Path(path).read_bytes())
            if file_hash(temp)!=receipt.get('sha256'):
                temp.unlink()                                   # the shared file changed under us: never publish it
                if keep_on_lost:return path,receipt             # (verification retry: the commit refuses it)
                raise LineClaimLost(cue['id'])
            os.replace(temp,private)
            # Readback still reads the rendered file; the line switches to this private copy before the mix
            # (publish_private_copies), after re-checking that the rendered file was not changed meanwhile.
            published_copy[str(path)]=private
            artifact={'audio':str(private),'receipt':dict(receipt,**({'audio':str(private)} if 'audio' in receipt else {}))}
            if not _lines.record_artifact(store,job_id=job_id,revision=revision,claimant=claimant,line_id=grant['line_id'],
                                          token=grant['token'],key=key,artifact=artifact,fence=fence):
                if keep_on_lost:return path,receipt
                raise LineClaimLost(cue['id'])
            grant.setdefault('artifacts',{})[key]=artifact
            return path,receipt
        published_copy={}
        verified={}
        def readback_of(english,audio,seconds,clock=None):
            """What an English take sounds like to the recognizer (no VAD trimming of short clips) and whether it changed a
            number, a negation or a respelled time (`clock`, the cue's 'spoken_clock'). Shared by the seed search and the
            final verification, so both read the same result."""
            heard,info=self._speech(owner,str(audio),'en',vad=seconds>=2,beam_size=1,finished_line=True,intended=english)
            text=' '.join(x['text'] for x in heard)
            said=_clock.as_spoken(text,clock)      # only for the comparison: 'readback' stays what was heard
            fast_error=word_error(english,said)
            # An empty or repetitive fast pass already ran the full check
            # inside the CPU listener. Do not submit that identical job again.
            beam=5 if isinstance(info,dict) and info.get('readback_beam_size')==5 else 1
            if beam==1 and (fast_error>.25 or critical_readback_changes(english,said) or _clock.changes(english,said,clock)):
                heard,_=self._speech(owner,str(audio),'en',vad=seconds>=2,beam_size=5,finished_line=True)
                text=' '.join(x['text'] for x in heard);beam=5
                said=_clock.as_spoken(text,clock)
            return {'readback':text,'readback_word_error':word_error(english,said),
                    'readback_fast_error':fast_error,'readback_beam_size':beam,
                    'critical_readback_issues':critical_readback_changes(english,said)+_clock.changes(english,said,clock)}
        def concise_english(cue,window,budget=None):
            """The same line, translated again within a word budget that fits `window`, or within the given `budget` (F13: the
            shorter wording for a take that ends late). None: no budget applies, or the translator could not."""
            if budget is None:budget=concise_budget(cue['english'],window)
            code=cue.get('language') or (report.get('language') or {}).get('language')      # the line's own language first
            if budget is None or not code or not cue.get('text'):return None
            letters=sum(1 for ch in str(cue['text']) if ch.isalpha())
            if letters<=3 or (len(str(cue['text']).split())<=1 and float(cue.get('probability') or 0.)<.9):
                return None       # a sliver or a doubtful single word: shortening what may be a misheard fragment invents speech
            source=(report.get('russian_translation_inputs',{}).get(cue['id']) or
                    report.get('dialogue_inputs',{}).get(cue['id']) or {'text':cue['text'],'language':code})
            low={'min_words':max(2,round(budget*.8))} if code in ('ru','rus') else {}
            answer=self._language_client(owner).english_batch([russian.request(source,max_words=budget,**low)])[0]
            if isinstance(answer,Exception):
                if _beta.is_cue_unavailable(self.config,answer) or isinstance(answer,MovieContentFallback):return None
                raise answer
            english=russian.spoken_marks(source['text'],str(answer[0]).strip(),code)
            if translation_artifact_reason(english,source['text']) or russian.stray_mark(source['text'],english,code):return None
            if _units.non_english_source(code):
                if code in ('ru','rus'):
                    english=_clock.shorter(cue,shorter_russian(source['text'],_clock.translated(cue),english))
                elif not keeps_the_line(source['text'],cue['english'],english,code):return None
            return english if english and english!=cue['english'] else None
        def fuller_english(cue,minimum):
            """The same line, translated again with a MINIMUM word budget (fuller natural phrasing, same meaning, no new
            information); actor_beta.fuller_retranslation only. None: nothing to ask, or the translator could not."""
            code=cue.get('language') or (report.get('language') or {}).get('language')      # the line's own language first
            if not code or not cue.get('text'):return None
            letters=sum(1 for ch in str(cue['text']) if ch.isalpha())
            if letters<=3 or (len(str(cue['text']).split())<=1 and float(cue.get('probability') or 0.)<.9):return None
            source=report.get('russian_translation_inputs',{}).get(cue['id'],{'text':cue['text'],'language':code})
            answer=self._language_client(owner).english_batch([russian.request(source,min_words=minimum)])[0]
            if isinstance(answer,Exception):
                if _beta.is_cue_unavailable(self.config,answer) or isinstance(answer,MovieContentFallback):return None
                raise answer
            english=russian.spoken_marks(source['text'],str(answer[0]).strip(),code)
            if russian.stray_mark(source['text'],english,code):return None
            return english if english and english!=cue['english'] else None
        voice_check=None
        if (self._audio_stream or {}).get('kevflix_youtube_id') and _beta.beta_settings(self.config):
            from .voice_integrity import VoiceCheck
            voice_check=VoiceCheck((report.get('language') or {}).get('language'))
        def take_check(cue,path,receipt,voice_first=False):
            def read():
                if receipt['sha256'] not in verified:
                    verified[receipt['sha256']]=readback_of(receipt.get('requested_text') or cue['english'],path,receipt['seconds'],
                                                                   cue.get('spoken_clock'))
                return verified[receipt['sha256']]
            return take_verdict(cue,path,receipt,read=read,voice_check=voice_check,
                                voice_first=voice_first and receipt['sha256'] not in verified)
        pitch_spare=review_budget(store,job_id,revision,render_start,render_end,
            bool((self._audio_stream or {}).get('kevflix_youtube_id')))
        def fit_take(cue,path,receipt,window,again=None):
            """Fit the take into its slot; when it still overruns or does not read back clean and `again(seed)` can render
            the same words on another seed, search the retry seeds (choose_take). The result is published under the cue's
            seed-42 claim key."""
            policy=overlap_policy(self.config)
            line_span=float(cue['end'])-float(cue['start'])
            def fit(p,r):
                # F03: end on the line when a tempo of line_fit_max_speed (or less) gets there; the window stays the hard limit.
                target=line_fit_target(float(r.get('seconds') or 0),line_span,window,max_speed=policy['line_fit_max_speed'],
                                       tolerance=policy['line_fit_tolerance'])
                fitted=fit_rendered_take(p,r,target,ffmpeg=self.config['ffmpeg'],runner=owner.run,max_speed=policy['fit_max_speed'])
                if target<window:
                    # the receipt's window is the real one: a take fitted to the line never counts as overrunning it
                    fitted=(fitted[0],dict(fitted[1],timing_overrun=float(fitted[1].get('seconds') or 0)>window,
                                           line_fit={'target_seconds':round(target,4),'window_seconds':round(window,4),
                                                     'line_seconds':round(line_span,4)}))
                timed=fitted
                if policy['deess_takes']:
                    fitted=deess_rendered_take(*fitted)
                if natural_voice:
                    from .voice_balance import balance
                    fitted=balance(*fitted)
                if tone_target:
                    from .tone_fit import stabilize
                    fitted=stabilize(*fitted,target=tone_target,pitch=_periodic_pitch,
                                     ffmpeg=self.config['ffmpeg'],runner=owner.run)
                if voice_check:
                    fitted=voice_check.preserve(cue,timed,fitted)
                return fitted
            source_language=cue.get('language') or (report.get('language') or {}).get('language')
            ru=source_language in ('ru','rus')
            cfg=dict(policy['slot_fill'],dubbed=_units.non_english_source(source_language))
            natural_voice=bool(ru and (self._audio_stream or {}).get('kevflix_youtube_id'))
            if natural_voice:
                cfg.update(natural_voice=True,adaptive_dub=False)
            # Correct the private speech before the existing readback, never the
            # final mix. Retry seeds get the same target and their own checks.
            tone_target=None
            source_pitch=[]
            voice_info=cue.get('voice_source') or {}
            if (speech is not None and (self._audio_stream or {}).get('kevflix_youtube_id')
                    and _units.non_english_source(source_language) and line_span>=.8
                    and receipt.get('engine')=='VoxCPM2/audio.cpp'
                    and voice_info.get('delivery','base')=='base'
                    and not any(cue.get(k) for k in ('overlapped','overlap_intervals','turn_overlap',
                                  'overlap_relaxed','singing','nonverbal','unclear'))):
                a=max(0,round((cue['start']-origin)*rate))
                b=min(a+6*rate,round((cue['end']-origin)*rate))
                measured=_periodic_pitch(speech[a:b],rate)
                anchor=voice_info.get('reference_pitch')
                if measured:
                    tone_target=movie_voices.pitch_target(measured,anchor) if anchor else measured
                    source_pitch.append(tone_target)
            first=fit(path,receipt)
            # Cadence admits only the primary take and retry 7.
            vox = _beta.actor_engine(self.config)=='vox'
            asked_shorter=False
            def shorten():
                nonlocal asked_shorter
                if not policy['concise_retranslation']:return None
                if not ru:return concise_english(cue,window)
                budget=shorter_spoken_budget(cue['english'],_slot.unfitted_seconds(first[1]),window)
                if budget is None:return None
                # Keep the measured budget unless it would repeat the exact
                # translation request made in preparation.
                prior=report.get('translation_budgets',{}).get(cue['id'])
                if prior==budget:
                    if budget<=2:return None
                    budget-=1
                asked_shorter=True
                return concise_english(cue,window,budget)
            def pitch_distance(audio):
                if not source_pitch:
                    a=max(0,round((cue['start']-origin)*rate))
                    b=min(a+6*rate,round((cue['end']-origin)*rate))
                    measured=_periodic_pitch(speech[a:b],rate)
                    anchor=(cue.get('voice_source') or {}).get('reference_pitch')
                    source_pitch.append(movie_voices.pitch_target(measured,anchor) if anchor else measured)
                if not source_pitch[0]:return None
                try:
                    voice,sr=sf.read(audio,dtype='float32')
                except (OSError,RuntimeError):return None
                hz=_periodic_pitch(voice[:6*sr],sr)
                return round(abs(12*math.log2(hz/source_pitch[0])),2) if hz else None
            compare_pitch=(speech is not None and _units.non_english_source(source_language) and line_span>=.8
                           and not any(cue.get(k) for k in ('overlapped','turn_overlap','overlap_relaxed','singing')))
            if (again is not None and ru and compare_pitch and policy['concise_retranslation']
                    and (self._audio_stream or {}).get('kevflix_youtube_id')):
                slack=report.get('render_silence_slack',{}).get(cue['id'],{})
                paced=fit_clear_fast_speech(*first,text=first[1].get('requested_text') or cue['english'],
                    span=line_span,window=window,lead=slack.get('available_lead_seconds',0.),
                    cfg=cfg,check=lambda p,r:take_check(cue,p,r),pitch_distance=pitch_distance,
                    ffmpeg=self.config['ffmpeg'],runner=owner.run)
                if paced is not None and not (voice_check and voice_check.review(cue,*paced)):return paced
            chosen=first if again is None else choose_take(*first,window,render=again,fit=fit,check=lambda p,r:take_check(cue,p,r,voice_first=True),
                               pitch_distance=pitch_distance if compare_pitch else None,
                               rescue_budget=pitch_spare if vox and ru and voice_check else None,
                               repair_failed_voice=bool(ru and (self._audio_stream or {}).get('kevflix_youtube_id')),
                               review_pitch=pitch_spare if vox and ru and tone_target else None,
                               seeds=(7,) if vox else TAKE_RETRY_SEEDS,
                               concise_seeds=(42,7) if vox else CONCISE_SEEDS,
                               line_span=line_span,
                               recoverable=lambda error:_beta.is_cue_unavailable(self.config,error),
                               concise=shorten,shorten_first=ru and policy['concise_retranslation'])
            if chosen[1].get('voice_retry_unsafe'):
                return chosen
            # Owner decision 2026-10-20 (relay/slot_fill.py): a take that ends well before the original speaker stopped is slowed
            # to fill the slot (one atempo < 1, same readback gate). F13: before that, a take that the tempo steps cannot bring
            # onto the line is translated again from its MEASURED length: fuller when it ends early (take under 85 % of the
            # line), shorter when it ends more than 0.5 s late. One of the two at most, each line once, and all of a window's
            # measured re-translations together within retranslation_budget_seconds. Either way the published take is this result.
            span=float(cue['end'])-float(cue['start'])
            if ru:
                cfg.update(fuller=False,shorter=cfg['shorter'] and not asked_shorter)
            if again is not None and (cfg['fuller'] or cfg['shorter']):
                used=report.setdefault('measured_retranslation',{'budget_seconds':cfg['retranslation_budget'],'seconds':0.,'lines':0,'skipped':0})
                seconds=float(chosen[1].get('seconds') or 0)
                target=('fuller' if _slot.fuller_min_words(cue['english'],seconds,span,window,cfg) is not None else
                        'shorter' if _slot.shorter_max_words(cue['english'],_slot.unfitted_seconds(chosen[1]),seconds,span,window,cfg,
                                                             PREFERRED_FIT_FACTOR) is not None else None)
                if target and cue.get('english_basis')=='timed-translation' and target=='fuller':target=None   # lengthened once already
                if target and used['seconds']>=cfg['retranslation_budget']:
                    used['skipped']+=1;target=None
                if target:
                    started=time.perf_counter()
                    retry=_slot.fuller_retry if target=='fuller' else _slot.shorter_retry
                    try:
                        chosen=retry(chosen,english=cue['english'],span_seconds=span,window=window,cfg=cfg,
                            ask=(lambda minimum:fuller_english(cue,minimum)) if target=='fuller' else (lambda maximum:concise_english(cue,window,maximum)),
                            render=again,fit=fit,preferred_factor=PREFERRED_FIT_FACTOR,factor_of=lambda r:window_fit_factor(r,window),
                            accept=lambda p,r:_slot.readback_accepted(_slot.summarize(take_check(cue,p,r),r,missing_tail_words),READBACK_ORDINARY_ERROR),
                            recoverable=lambda error:_beta.is_cue_unavailable(self.config,error))
                    finally:
                        used['seconds']=round(used['seconds']+time.perf_counter()-started,3);used['lines']+=1
            return _slot.slot_fill_rendered_take(*chosen,span_seconds=span,window=window,cfg=cfg,ffmpeg=self.config['ffmpeg'],
                runner=owner.run,words=_slot.count_words(chosen[1].get('requested_text') or cue['english']),
                check=lambda p,r:take_check(cue,p,r),ordinary_error=READBACK_ORDINARY_ERROR,tail_missing=missing_tail_words)
        def vox_concurrency_configured():
            """FIX 6: the upper bound of lines in flight. actor_beta.vox.max_instances: "auto" (default) -> the cap
            max_instances_cap (default 2; the window then runs 1 until the measured admission allows more); an explicit
            integer overrides (1 = the sequential loop below, unchanged). Not on the actor_beta path: 1."""
            beta=_beta.beta_settings(self.config)
            if not beta:return 1
            vox=beta.get('vox') or {}
            value=vox.get('max_instances',vox.get('instances','auto'))
            try:
                if str(value).strip().lower()=='auto':return max(1,int(vox.get('max_instances_cap') or 2))
                return max(1,int(value))
            except (TypeError,ValueError):return 1
        def render_window_seconds(cue):
            next_start=min([c['start'] for c in all_cues if c['start']>cue['start']]+
                [a-PROTECTION_TRANSITION_SECONDS for a,_ in protected if a>cue['start']],default=end)
            # F01: the slot starts where the scheduler will really place the take (after a committed take still playing).
            start=carried_floor(cue,canonical) if carried_take_fix(self.config) else cue['start']
            budget=max(0.,next_start-start-.04)
            if _beta.beta_settings(self.config):
                meta=_units.silence_slack(cue,raw_turns=report.get('raw_turns') or (),
                    transcript=report.get('transcript') or (),all_cues=all_cues,protected=protected,
                    placements=[dict(item,cue_id=item.get('cue',item.get('id'))) for item in canonical],
                    origin=origin,analysis_end=end,window_limit=line_state['new_take_end_limit'] if line_state else end,
                    edge_blind=slack_edge_blind(self.config))
                # Fit with a small part of the preceding gap when needed.
                # The final scheduler still enforces the actual preceding take.
                deadline=min(next_start-.04,meta['allowed_end'])
                floor=max([render_start, start-.24]+
                    [float(c['end'])+.05 for c in all_cues if c['start']<cue['start']]+
                    [b+.05 for a,b in protected if a<cue['start']]+
                    [float(c['end'])+.04 for c in canonical if c['start']<cue['start']])
                lead=max(0.,start-floor) if start==cue['start'] and deadline>start else 0.
                meta['available_lead_seconds']=lead
                report.setdefault('render_silence_slack',{})[cue['id']]=meta
                budget=max(0.,deadline-start+lead)
            return budget

        def initial_take(cue, window, start, voice=None):
            try:
                return start()
            except Exception as error:
                # Silence is not a pronunciation error and cannot reach the
                # normal readback retry. Use Cadence's approved second seed.
                if (_beta.actor_engine(self.config)!='vox' or not _beta.is_cue_unavailable(self.config,error)
                        or 'silent take' not in str(error).lower()):
                    raise
                owner.check()
                return (voice or actor().render)(cue['english'], voices[cue['speaker']], self.config.cache/job_id/'actor-utterances',
                                      window,seed=7,context_key={'cue_id':cue['id']},**vox_options(self.config))

        def render_concurrently():
            """FIX 6 (bounded Vox concurrency). Three steps, one coordinator:
            1. plan, in canonical cue order, exactly as the sequential loop: window, carried/own prior take;
            2. render: up to `bound` takes in flight through the window renderer's submit() (the engine host orders them
               earliest-deadline-first, then by priority = canonical order; one RenderJob per line and seed, so no line
               is synthesized twice; a claim's recorded take is reused without rendering);
               bound = min(actor_beta.vox.max_instances, the measured admission: the GPU lease's granted budget over
               the measured per-instance peak; 1 until measured) via renderer.admitted_concurrency();
            3. commit: THIS thread consumes results in canonical order and alone publishes the private per-claim copies
               (take_publish -> record_artifact) and appends the lines, so identity, timing and publication order are
               those of the sequential loop. Takes are immutable per claim (content-addressed renderer file + private
               per-claim copy). Any abort (Sem preemption -> ResourceYield/InterruptedError, a window error) cancels
               every outstanding job (bounded: the child stops within its hard-cancel window) before it propagates.
            One renderer, one guard and one GPU lease (the job keeper) serve every line: no nested lease."""
            directory=self.config.cache/job_id/'actor-utterances'
            plan=[]
            for index,cue in enumerate(cues):
                owner.check()
                window=render_window_seconds(cue)
                if ownership is None:prior=ledger.match(cue,canonical)
                else:
                    prior=_own.own_prior(cue,canonical,window=[render_start,render_end],match=ledger.match,
                                         line_ids={k:v['line_id'] for k,v in line_records.items()})
                    if prior is not None:cue['english']=prior['text']
                if prior:
                    plan.append(('prior',cue,{**prior,'cue':cue['id'],'canonical_id':prior['id']}))
                    continue
                plan.append(('take',cue,window))
            takes=[i for i,entry in enumerate(plan) if entry[0]=='take']
            renderer=actor() if takes else None
            admitted=getattr(renderer,'admitted_concurrency',None)
            bound=1
            if takes and callable(admitted) and callable(getattr(renderer,'submit',None)):
                bound=max(1,min(vox_concurrency_configured(),int(admitted() or 1)))
            report['vox_concurrency']={'configured':vox_concurrency_configured(),'bound':bound,'takes':len(takes)}
            started={}                                          # plan index -> ('done', take) | ('job', RenderJob)
            waiting=list(takes)
            def submit_next():
                while waiting and sum(1 for kind,_ in started.values() if kind=='job')<bound:
                    i=waiting.pop(0)
                    _,cue,window=plan[i]
                    reused=take_reused(cue,42)
                    if reused is not None:
                        started[i]=('done',reused)
                        continue
                    if claimed.get(cue['id']) is not None:
                        _lines.renew(store,job_id=job_id,revision=revision,claimant=claimant,fence=fence)
                    started[i]=('job',renderer.submit(cue['english'],voices[cue['speaker']],directory,window,
                                                      context_key={'cue_id':cue['id']},job_id='cue-%s-s42'%cue['id'],
                                                      priority=-i,**vox_options(self.config)))
            def one_line(cue,window):
                again=lambda seed,text=None:voice(text or cue['english'],voices[cue['speaker']],directory,window,
                    seed=seed,context_key={'cue_id':cue['id']},**vox_options(self.config))
                return fit_take(cue,*initial_take(cue,window,lambda:voice(cue['english'],voices[cue['speaker']],
                    directory,window,context_key={'cue_id':cue['id']},**vox_options(self.config)),voice),window,again=again)
            one_voice,given_up=threading.Lock(),threading.Event()
            def voice(*args,**options):
                # The shared voice engine still gets one take at a time.
                with one_voice:
                    if given_up.is_set():raise InterruptedError('Window rendering ended')
                    return renderer.render(*args,**options)
            pool,ahead=None,{}
            if bound<=1 and len(takes)>1 and self._checks_beside():
                # Most of a line's time is waiting for its reading back and rewording. LINES_BESIDE lines wait
                # side by side; this thread still publishes them one by one in their order, so nothing else changes.
                from concurrent.futures import ThreadPoolExecutor
                pool=ThreadPoolExecutor(LINES_BESIDE,'movie-line')
                for i in takes:
                    _,cue,window=plan[i]
                    if 'seed-42' not in ((claimed.get(cue['id']) or {}).get('artifacts') or {}):
                        ahead[i]=pool.submit(one_line,cue,window)
                report['vox_concurrency']['lines_beside']=LINES_BESIDE
            try:
                if bound>1:
                    submit_next()
                for i,entry in enumerate(plan):
                    owner.check()
                    if entry[0]=='prior':
                        lines.append(entry[2])
                        continue
                    _,cue,window=entry
                    try:
                        if i in ahead:
                            path,receipt=take_for(cue,42,ahead[i].result)
                        elif bound<=1:                          # admission allows one: the sequential take, unchanged
                            path,receipt=take_for(cue,42,lambda:fit_take(cue,*initial_take(cue,window,lambda:renderer.render(cue['english'],voices[cue['speaker']],
                                directory,window,context_key={'cue_id':cue['id']},**vox_options(self.config))),window,
                                again=lambda seed,text=None:renderer.render(text or cue['english'],voices[cue['speaker']],directory,window,
                                    seed=seed,context_key={'cue_id':cue['id']},**vox_options(self.config))))
                        else:
                            kind,value=started.pop(i)
                            if kind=='done':
                                path,receipt=value
                            else:
                                path,receipt=take_publish(cue,42,*fit_take(cue,*initial_take(cue,window,value.result),window,
                                    again=lambda seed,text=None:renderer.render(text or cue['english'],voices[cue['speaker']],directory,window,
                                        seed=seed,context_key={'cue_id':cue['id']},**vox_options(self.config))))
                    except LineClaimLost:
                        report['beta_runtime_fallback'].setdefault(cue['id'],[]).append('line_claim_lost')
                        continue
                    except Exception as error:
                        if not _beta.is_cue_unavailable(self.config,error):raise
                        report['beta_runtime_fallback'].setdefault(cue['id'],[]).append('actor_unavailable:'+str(error))
                        continue
                    finally:
                        if bound>1:submit_next()
                    adopt_spoken_text(cue,receipt)
                    lines.append({'cue':cue['id'],'audio':str(path),**receipt,**dialogue_line_fields(cue),
                                  **(line_records.get(cue['id']) or {})})
            except BaseException as error:
                waiting.clear();given_up.set()
                if isinstance(error,(ResourceYield,InterruptedError)) and hasattr(renderer,'note_refusal'):
                    renderer.note_refusal('window_resource_wait:%s'%error)   # next windows fall back to 1
                for kind,value in list(started.values()):
                    if kind=='job':value.cancel('window_aborted')
                for kind,value in list(started.values()):
                    if kind=='job':value.wait(2.0)              # no take is written after the window gave up
                raise
            finally:
                if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        concurrent=vox_concurrency_configured()>1
        generated=np.zeros_like(original);intervals=[];removed=[];lines=[]
        render_started=time.perf_counter()
        try:
            if concurrent:render_concurrently()
            for index,cue in enumerate(() if concurrent else cues):
                owner.check()
                # The take budget also stops before kept original speech.
                window=render_window_seconds(cue)
                if ownership is None:prior=ledger.match(cue,canonical)
                else:
                    # v3: only this window's own take of the line is reused; another window's take is carried.
                    prior=_own.own_prior(cue,canonical,window=[render_start,render_end],match=ledger.match,
                                         line_ids={k:v['line_id'] for k,v in line_records.items()})
                    if prior is not None:cue['english']=prior['text']
                if prior:
                    lines.append({**prior,'cue':cue['id'],'canonical_id':prior['id']})
                    continue
                try:
                    path,receipt=take_for(cue,42,lambda:fit_take(cue,*initial_take(cue,window,lambda:actor().render(cue['english'],voices[cue['speaker']],
                        self.config.cache/job_id/'actor-utterances',window,**({'context_key':{'cue_id':cue['id']}} if _beta.beta_settings(self.config) else {}),**vox_options(self.config))),window,
                        again=lambda seed,text=None:actor().render(text or cue['english'],voices[cue['speaker']],
                            self.config.cache/job_id/'actor-utterances',window,seed=seed,**({'context_key':{'cue_id':cue['id']}} if _beta.beta_settings(self.config) else {}),**vox_options(self.config))))
                except LineClaimLost:
                    report['beta_runtime_fallback'].setdefault(cue['id'],[]).append('line_claim_lost')
                    continue
                except Exception as error:
                    if not _beta.is_cue_unavailable(self.config,error):raise
                    report['beta_runtime_fallback'].setdefault(cue['id'],[]).append('actor_unavailable:'+str(error))
                    continue
                adopt_spoken_text(cue,receipt)
                lines.append({'cue':cue['id'],'audio':str(path),**receipt,**dialogue_line_fields(cue),
                              **(line_records.get(cue['id']) or {})})
        except (ResourceYield,InterruptedError) as error:
            if not _beta.is_resource_wait(error):raise        # explicit fatal/cancelled fault metadata wins
            report['resource_wait']=str(error)
            report['resource_fault']=_beta.fault_of(error)
            report['utterances']=lines
            return save('waiting_resources')
        finally:
            # Retain CPU models, release only our actor GPU session between
            # windows so a newly active Sem call can claim memory immediately.
            if acquired is not None:acquired.close()
        report['utterances']=lines
        if voice_check:
            voice_check.protect(cues,lines,report['beta_runtime_fallback'])
            report['voice_check_unmeasured']=sorted(voice_check.unmeasured)
        cues,lines,beta_spans=_beta.after_takes(self.config,report,cues,lines,all_cues)
        if beta_spans:protected=merge_spans(protected,beta_spans)
        report['timing']['cloning']=time.perf_counter()-render_started
        # Read back complete short clips without VAD trimming away their first
        # syllable. Ordinary word error is diagnostic; critical meaning changes
        # still keep the cue original. Do not regenerate speech from ASR disagreement.
        verification_started=time.perf_counter()
        for cue,line in zip(cues,lines):
            owner.check()
            line['readback_policy']='ordinary-wer-diagnostic-critical-meaning-veto'
            if line.get('canonical_id') and line.get('readback') and line.get('readback_word_error',1)<=.25 and not critical_readback_changes(cue['english'],line['readback']):
                line['readback_ordinary_mismatch']=False
                continue
            if line['sha256'] not in verified:
                verified[line['sha256']]=readback_of(cue['english'],line['audio'],line['seconds'],cue.get('spoken_clock'))
            line.update(verified[line['sha256']])
            line['readback_ordinary_mismatch']=line['readback_word_error']>.25
            if line.get('critical_readback_issues'):
                issues.append({'kind':'critical_readback_mismatch','cue':cue['id'],'changes':line['critical_readback_issues']})
            elif (overlap_policy(self.config)['reject_unintelligible'] and not line.get('canonical_id')
                  and line['readback_word_error']>=UNINTELLIGIBLE_ERROR
                  and text_similarity(cue['english'],line.get('readback') or '')<UNINTELLIGIBLE_SIMILARITY):
                # After every seed the take still says other words altogether: the original line plays instead of nonsense.
                issues.append({'kind':'critical_readback_mismatch','cue':cue['id'],'changes':['unintelligible']})
        report['timing']['verification']=time.perf_counter()-verification_started
        if claimed:
            # v4 (W2 P2-3): every new take is mixed and published from its private per-claim copy. A rendered file
            # whose bytes changed after the copy (a late write by another holder) invalidates its readback: the cue
            # keeps original audio.
            changed=[]
            for cue,line in zip(cues,lines):
                if line.get('canonical_id'):continue
                private=published_copy.get(str(line['audio']))
                if private is None:changed.append((cue['id'],'take_not_claimed'));continue
                if file_hash(Path(line['audio']))!=line.get('sha256'):changed.append((cue['id'],'take_file_changed'));continue
                line['audio']=str(private)
            if changed:
                for ident,reason in changed:report['beta_runtime_fallback'].setdefault(ident,[]).append(reason)
                cues,lines,_,beta_spans=_beta._cascade(report,cues,lines,None,all_cues)
                if beta_spans:protected=merge_spans(protected,beta_spans)
        mixing_started=time.perf_counter()
        reused={line['canonical_id'] for line in lines if line.get('canonical_id')}
        carry=[item for item in canonical if item['id'] not in reused and
               max(item['end'],item['replacement_end'])>render_start and
               min(item['start'],item['replacement_start'])<render_end]
        # v3 placement floor: an owner never places a take before its own render start, and a new take never ends
        # inside a committed window that rendered without it (line_state). Without ownership: origin and end.
        low,schedule=(origin,schedule_around_protection) if line_state is None else (
            render_start,schedule_within_limit(line_state['new_take_end_limit']))
        floor=max([low]+[item['end']+.04 for item in carry if cues and item['source_start']<cues[0]['start']])
        if _beta.beta_settings(self.config):
            from . import actor_beta_timing as _beta_timing
            schedule=schedule_with_silence_slack(schedule,report=report,all_cues=all_cues,analysis_origin=origin,
                analysis_end=end,window_limit=line_state['new_take_end_limit'] if line_state else end,canonical=canonical,
                edge_blind=slack_edge_blind(self.config),vocal_stem=speech,rate=rate)
            cues,lines,placements,timing_issues,protected=_beta_timing.schedule_with_reschedule(
                issues,report,cues,lines,protected,end=end,schedule=schedule,merge=merge_spans,
                floor_for=lambda cs:max([low]+[item['end']+.04 for item in carry if cs and item['source_start']<cs[0]['start']]))
        else:
            placements,timing_issues=schedule(cues,[line['seconds'] for line in lines],
                                              origin=floor,end=end,protected=protected)
        for index,line in enumerate(lines):
            if line.get('canonical_id'):
                placements[index]={k:line[k] for k in ('start','end','source_start','source_end','early_seconds','speed','timing_overrun')}
                if line.get('timing_slack') is not None:placements[index]['timing_slack']=line['timing_slack']
                timing_issues=[i for i in timing_issues if i['cue']!=cues[index]['id']]
        occupied=sorted([dict(p,id=c['id']) for c,p in zip(cues,placements)]+carry,key=lambda x:x['start'])
        for left,right in zip(occupied,occupied[1:]):
            if left['end']>right['start']+.0001:
                timing_issues.append({'kind':'canonical_speech_collision','cues':[left['id'],right['id']]})
        issues.extend(timing_issues)
        report['placements']=placements
        cues,lines,placements,beta_spans=_beta.after_schedule(self.config,issues,report,cues,lines,placements,all_cues)
        if beta_spans:protected=merge_spans(protected,beta_spans)
        if line_state is not None:
            cues,lines,placements,beta_spans=line_audibility_gate(report,cues,lines,placements,all_cues,line_state)
            if beta_spans:protected=merge_spans(protected,beta_spans)
        if issues:return save('needs_review')
        # A first-pass removal stem includes separation residuals. Time the edit
        # from vocals, but still subtract the full removal stem in the mix below.
        from .cinematic import dialogue_activity_stem
        activity=dialogue_activity_stem(speech,removal,self._audio_stream)
        report['removal_activity']='raw_vocals' if activity is speech and removal is not None else 'removal'
        pending=[]
        for cue,line,placement in zip(cues,lines,placements):
                if line.get('canonical_id'):
                    add_utterance(generated,line,origin,rate)
                    intervals.extend(take_removal_intervals(activity,line,origin,rate,lfe,fallback=removal));removed.append(line)
                    continue
                path=line['audio']
                voice,voice_rate=sf.read(path,dtype='float32')
                if voice_rate!=rate:raise ValueError('Actor output rate changed')
                left=round((placement['start']-origin)*rate)
                try:
                    pan,gain,levels=_ctf.mix_levels(actor_mix_levels,speech,voice,cue,origin,rate,lfe)
                except ValueError as error:
                    issues.append({'kind':'actor_gain_unresolved','cue':cue['id'],'reason':str(error)});continue
                base_lift=DUB_DIALOGUE_LIFT_DB if _beta.beta_settings(self.config) else 0.
                lift=min(AUDIBLE_BOOST_MAX_DB,float((boosts or {}).get(cue['id'],base_lift)))
                if lift:
                    gain*=10**(lift/20)
                    levels=dict(levels,audibility_boost_db=lift,dialogue_lift_db=base_lift)
                if (ducks or {}).get(cue['id']):levels=dict(levels,bed_duck_db=float(ducks[cue['id']]))      # F26: the bed, not the voice
                if 'source_db' in levels:
                    # Record the final difference from the source, including the dialogue lift.
                    levels=dict(levels,level_deviation_db=round(20*math.log10(gain)+levels['generated_db']-levels['source_db'],3))
                line['mix_levels']=levels
                if left<0 or left+len(voice)>len(generated):
                    issues.append({'kind':'speech_crosses_window','cue':cue['id']});continue
                if protected:
                    _,allowed=original_protection_masks(len(voice),rate,(round(origin*rate)+left)/rate,protected,
                        transition_seconds=PROTECTION_TRANSITION_SECONDS)
                    if (allowed<1).any():
                        # Never truncate a take into kept original speech.
                        issues.append({'kind':'generated_speech_touches_protected_original','cue':cue['id'],
                                       'requires_rescheduling':True});continue
                generated[left:left+len(voice)]+=voice[:,None]*pan[None,:]*gain
                intervals.extend(take_removal_intervals(activity,cue,origin,rate,lfe,fallback=removal));removed.append(cue)
                pending.append((cue,line,placement,pan,gain))
        for item in carry:
            add_utterance(generated,item,origin,rate)
            intervals.extend(take_removal_intervals(activity,item,origin,rate,lfe,fallback=removal));removed.append(item)
        report['carried_utterances']=[item['id'] for item in carry]
        pending,beta_spans=_beta.after_mix_takes(self.config,issues,report,pending,all_cues)
        if beta_spans:protected=merge_spans(protected,beta_spans)
        if issues:return save('needs_review')
        # Activity intervals are already tight (10 ms hysteresis edges); fade them over 10 ms, not the 40 ms of padded spans.
        # Speech that no take replaces (a word the recognizer never transcribed beside a dubbed line) stays the film's own sound: the
        # pad of a dubbed line's removal stops short of it (relay/kept_speech.py). Every dubbed span is removed exactly as before.
        intervals,kept_zones,kept_seconds=_kept.carve(intervals,[span for record in removed for span in _kept.record_spans(record)],
            report.get('raw_turns'),stem=activity,rate=rate,origin=origin,lfe_index=lfe)
        report['kept_speech']={'version':_kept.VERSION,'zones':[list(zone) for zone in kept_zones],'removal_returned_seconds':kept_seconds}
        if (self._audio_stream or {}).get('kevflix_youtube_id'):
            placed=[(c,p) for c,_,p,_,_ in pending]
            committed=list(carry)+[x for x in lines if x.get('canonical_id')]
            onsets=_kept.reply_onsets(beta_spans or (),placed,[(x['start'],x['end']) for x in committed],origin)
            if onsets:
                intervals=_kept.subtract(intervals,onsets)
                report['kept_speech']['reply_onsets']=onsets
            replies=_kept.uncovered_replies(placed,committed,report.get('raw_turns'),render_start,render_end)
            # Check the actual sum too: an English tail can outlast its recorded placement.
            replies=[(a,b) for a,b in replies
                     if not np.any(generated[max(0,round((a-origin-.01)*rate)):round((b-origin+.01)*rate)])]
            if replies:
                intervals=_kept.subtract(intervals,replies)
                report['kept_speech']['uncovered_replies']=replies
            isolated=_kept.isolated_turns(intervals,placed,committed,report.get('raw_turns'),render_start,render_end,
                stem=activity,generated=generated,rate=rate,origin=origin,lfe_index=lfe)
            if isolated:
                intervals=_kept.subtract(intervals,isolated)
                report['kept_speech']['isolated_turns']=isolated
        envelope=replacement_envelope(len(original),rate,origin,merge_intervals(intervals),fade_seconds=.01)
        if carried_take_fix(self.config):
            # F01: a wall this render raised (a cue kept original) never covers a take that is already committed: the take
            # of another window carried into this one, or this window's own reused take.
            committed=[(item['start'],item['end']) for item in carry]
            committed+=[(line['start'],line['end']) for line in lines if line.get('canonical_id')]
            protected,cuts=clear_committed_takes(protected,committed,keep=policy_protected)
            if cuts:report['committed_take_over_kept_original']=cuts
        # With no protected span this equals replace_dialogue byte for byte.
        beds=[]       # F08: the bed of this very mix, for the audibility check (no second mix)
        # F26: under the takes the retry loop marked (still masked after the permitted lift) the bed is lowered, with fades.
        ducked=[(cue['id'],placement['start'],placement['end'],float(ducks[cue['id']]))
                for cue,line,placement,pan,gain in pending if (ducks or {}).get(cue['id'])]
        bed_gain=None
        if ducked:
            from .cinematic import duck_envelope,BED_DUCK_VERSION,BED_DUCK_FADE_SECONDS
            bed_gain=duck_envelope(len(original),rate,origin,[(a,b) for _,a,b,_ in ducked],max(d for *_,d in ducked))
            report['bed_duck']={'version':BED_DUCK_VERSION,'fade_seconds':BED_DUCK_FADE_SECONDS,
                                'takes':[{'cue':ident,'start':a,'end':b,'depth_db':d} for ident,a,b,d in ducked]}
        mixer = protect_dialogue_mix
        if removal is not None and (self._audio_stream or {}).get('kevflix_youtube_id'):
            from functools import partial
            from .peak_recovery import remix_if_needed
            mixer = partial(remix_if_needed, protect_dialogue_mix)
        mixed,mix=mixer(original,speech if removal is None else removal,generated,envelope,origin=origin,rate=rate,
            channel_layout=layout,protected_intervals=protected,transition_seconds=PROTECTION_TRANSITION_SECONDS,bed_out=beds,
            bed_gain=bed_gain,room_vocals=activity if activity is not removal and removal is not None else None)
        report['mix']=mix
        report['removal_policy']=('youtube-vocal-activity-v2' if report['removal_activity']=='raw_vocals'
                                  else SPEECH_ONLY_REMOVAL_VERSION)
        if mix['requires_rescheduling']:
            # Carried or reused canonical takes are checked here too.
            issues.append({'kind':'generated_speech_touches_protected_original',
                           'generated_suppressed_core_frames':mix['generated_suppressed_core_frames'],
                           'generated_modified_transition_frames':mix['generated_modified_transition_frames'],
                           'requires_rescheduling':True})
        if mix['overrange_samples']:
            issues.append({'kind':'soundtrack_peak_overrange','samples':mix['overrange_samples']})
        if issues:return save('needs_review')
        if line_state is not None:
            # v3 published == heard: measure every new, reused and carried take in the rendered mix (mixed minus the
            # same mix without generated speech). A new or reused take that is not audible is never committed.
            bed=beds[0]
            takes=[]
            for cue,line,placement,pan,gain in pending:
                voice,_=sf.read(line['audio'],dtype='float32')
                takes.append({'take_id':cue['id'],'kind':'generated','start':placement['start'],'end':placement['end'],
                              'samples':voice,'left':round((placement['start']-origin)*rate),'pan':pan,'gain':gain,'gating':True})
            def canonical_take(item,kind,ident,gating):
                voice,_=sf.read(item['audio'],dtype='float32')
                return {'take_id':ident,'kind':kind,'start':item['start'],'end':item['end'],'samples':voice,
                        'left':round(item['start']*rate)-round(origin*rate),'pan':item['channel_weights'],
                        'gain':item['voice_gain'],'gating':gating}
            for cue,line in zip(cues,lines):
                if line.get('canonical_id'):takes.append(canonical_take(line,'canonical_reused',cue['id'],True))
            for item in carry:takes.append(canonical_take(item,'carried',item['id'],False))
            line_state['rendered']=rendered_audibility(mixed,bed,origin,rate,render_start,render_end,takes,
                                                       duck_db=bed_duck_db(self.config),
                speech_review=bool((self._audio_stream or {}).get('kevflix_youtube_id')
                    and (report.get('language') or {}).get('language') in ('ru','rus')))
            del bed,beds
            silent=[t['take_id'] for t in takes if t['gating'] and not line_state['rendered'][t['take_id']]['audible']]
            if silent:raise InaudibleTakes(silent,[line_state['rendered'][i] for i in silent])
        owner.check()
        output=folder/'actor-English.wav'
        if line_state is not None:
            # v3: protection rows, new takes, line claims and this window's record commit in ONE IMMEDIATE
            # transaction, after the race checks against other windows' commits (beta_line_ledger).
            problems,races=_lines.commit(store,job_id=job_id,revision=revision,
                window=line_window_record(report,line_state,origin,end,lines,carry,pending),
                snapshot_ids=line_state['snapshot_canonical_ids'],utterances=[ledger.entry(*item) for item in pending],
                line_claims=line_claims(pending,line_state,claimed),protected=boundary_claims(ownership),
                same_line=_own.significant_overlap,protection=protection,claimant=claimant,fence=fence,
                protection_rows=protection_rows(policy,original,origin,rate,window_end=end,render_start=render_start,
                                                render_end=render_end,layout=layout) if protection else ())
            if races:raise LineCommitRace(races)
            if problems:
                issues.extend(problems)
                return save('needs_review')
            owner.check()
            _lines.fenced_write(store,fence,lambda:write_layout_wav(output,mixed,rate,layout))
        elif protection:
            # Kept decisions and new takes commit atomically before any output
            # exists; a conflicting decision committed meanwhile blocks here.
            problems=protection.commit(protection_rows(policy,original,origin,rate,window_end=end,
                render_start=render_start,render_end=render_end,layout=layout),
                [ledger.entry(*item) for item in pending])
            if problems:
                issues.extend(problems)
                return save('needs_review')
            owner.check()
            write_layout_wav(output,mixed,rate,layout)
        else:
            write_layout_wav(output,mixed,rate,layout)
            for cue,line,placement,pan,gain in pending:ledger.put(cue,line,placement,pan,gain)
        (folder/_surround.SIDECAR).unlink(missing_ok=True)      # never leave the surround mix of an earlier render beside this mix
        if surround_source is not None and removal is not None and _surround.enabled(self.config):
            # 5.1 output: the film's own 5.1 with the original speech removed from every channel it is in and the English voice put
            # back where it was (relay/actor_surround.py). The stereo mix above is complete and valid on its own, so a failure here
            # only means that this chunk has no surround mix.
            surround_path=folder/_surround.SIDECAR
            try:
                source51,source_layout=surround_source
                surround,surround_receipt=_surround.compose_surround(source51,removal,generated,envelope,origin=origin,rate=rate,
                    protected_intervals=protected,layout=source_layout,bed_gain=bed_gain)
                _surround.write_sidecar(surround_path,surround,rate)
                report['surround_mix']={**surround_receipt,'file':_surround.SIDECAR,'sha256':file_hash(surround_path)}
            except Exception as error:                 # an optional artifact (even a MemoryError) never fails a finished stereo chunk
                surround_path.unlink(missing_ok=True)
                report['surround_mix']={'version':_surround.VERSION,'error':'%s: %s'%(type(error).__name__,str(error)[:180])}
        report.update(audio=str(output),sha256=file_hash(output),mix=mix,
                      state='candidate',quality_scope='Machine construction only; residual dialogue and soundtrack listening pending',
                      original_audio_protection={'version':policy['version'],'channel_layout':layout,
                          'preserved_cue_ids':policy['preserved_cue_ids'],
                          'protected_intervals':[list(i) for i in own],
                          'applied_protected_intervals':[list(i) for i in protected],
                          'covered_issues':policy['covered_issues'],
                          'cross_window_persistence':bool(protection),
                          'protection_scope':protection.scope if protection else None,
                          'human_listening_acceptance':False})
        report['timing']['scheduling_and_mix']=time.perf_counter()-mixing_started
        if _beta.beta_settings(self.config):
            from . import actor_beta_timing as _beta_timing
            _beta_timing.stamp_published(report,pending,cues,lines,placements,carry=carry,window_frames=len(original))
            _ctf.annotate_publication(report,source_all_cues)
            if line_state is not None:annotate_line_audibility(report,line_state)
        return save('candidate')

    def inspect_overlaps(self,recognition,origin,issues,language,vectors,folder,owner):
        """Inspect overlapping vocal candidates without silently replacing them."""
        import numpy as np
        import soundfile as sf
        from .overlap import OverlapSeparator
        from .resource_budget import ResourceBudget
        if ResourceBudget.ram_free() is not None and ResourceBudget.ram_free()<16384:
            return [{'state':'deferred_resources','reason':'Preserving CPU analysis memory reserve'}]
        ranges=[]
        for issue in issues:
            if issue['kind']!='overlapping_dialogue' or 'start' not in issue:continue
            begin=max(origin,issue['start']-.35);end=min(origin+len(recognition)/16000,issue['end']+.35)
            if end-begin<.5:continue
            if any(min(end,b)-max(begin,a)>0 for a,b in ranges):continue
            ranges.append((begin,min(end,begin+6)))
        if not ranges:return []
        if self.overlap_separator is None:
            self.overlap_separator=OverlapSeparator(self.config['overlap_checkpoint'],self.config['overlap_code_root'],
                dependency_root=self.config['overlap_dependency_root'] or None,threads=min(4,int(self.config['cpu_threads'])))
        records=[]
        for index,(begin,end) in enumerate(ranges[:3]):
            owner.check()
            samples=recognition[round((begin-origin)*16000):round((end-origin)*16000)]
            stems,metrics=self.overlap_separator.separate(samples,cancelled=owner.cancelled.is_set)
            record={'start':begin,'end':end,'metrics':metrics,'stems':[],
                    'state':'unverified_vocal_candidates','original_soundtrack_changed':False}
            for number,stem in enumerate(stems):
                owner.check();path=folder/f'overlap-{index}-{number}.wav'
                sf.write(path,stem,16000,subtype='FLOAT')
                transcript,_=self._speech(owner,path,language['language'] if language['probability']>=.65 else None)
                scores=[]
                if np.max(np.abs(stem))>1e-5:
                    embedding=self._embedding(owner,np.asarray(stem,dtype=np.float32))
                    if embedding is not None:
                        scores=sorted(((cosine(embedding,v),k) for k,v in vectors.items()),reverse=True)[:3]
                record['stems'].append({'audio':str(path),'transcript':transcript,'speaker_candidates':scores})
            records.append(record)
        return records
