"""Native audio, spectrograms and unfilled expert forms for collection audits."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import shutil
import tempfile

import numpy as np
from scipy.signal import stft

from .utils import atomic_json, digest, raw_path, read_json, read_rows, sha256, write_csv


def descriptors(x, rate):
    """Compute digital levels relative to full scale."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite mono audio')
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    size = max(1, round(rate * 0.02))
    usable = x[: len(x) // size * size]
    frames=np.mean(usable.reshape(-1,size)**2,axis=1) if len(usable) else np.array([rms*rms])
    floor=float(10*np.log10(max(float(np.quantile(frames,.1)),1e-12)))
    high=float(10*np.log10(max(float(np.quantile(frames,.9)),1e-12)))
    result=dict(rms_dbfs=20*np.log10(max(rms,1e-12)),peak_dbfs=20*np.log10(max(peak,1e-12)),
        frame_energy_q10_dbfs=floor,frame_energy_spread_db=high-floor,
        near_full_scale_fraction=float(np.mean(np.abs(x)>=.999)))
    spectrum=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2
    frequencies = np.fft.rfftfreq(len(x), 1 / rate)
    total = float(spectrum.sum())
    for lo,hi in [(0,200),(200,1000),(1000,4000),(4000,7500)]:
        result[f'power_fraction_{lo}_{hi}_hz']=float(spectrum[(frequencies>=lo)&(frequencies<hi)].sum()/total) if total else 0.0
    return result


def native_clip(root,row,record,seconds):
    import soundfile as sf

    path = raw_path(root, row['audio'])
    stat = path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(record['size'],record['mtime_ns']):
        raise ValueError('Raw recording changed')
    with sf.SoundFile(path) as f:
        if f.channels!=1 or f.samplerate!=record['rate'] or len(f)!=record['frames']:
            raise ValueError('Native audio header changed')
        f.seek(row['start_frame'])
        x = f.read(round(seconds * f.samplerate), dtype='float32')
        if len(x)!=round(seconds*f.samplerate) or not np.isfinite(x).all():
            raise ValueError('Invalid native audio window')
    return x,record['rate']


def _spectrogram(ax,x,rate,title):
    freq,t,z=stft(x,fs=rate,nperseg=min(1024,len(x)),noverlap=min(768,len(x)//2),boundary=None)
    keep=freq<=min(10000,rate/2)
    db=20*np.log10(np.maximum(np.abs(z[keep]),1e-8))
    ax.pcolormesh(t,freq[keep]/1000,db,cmap='magma',vmin=-100,vmax=-20,shading='auto',rasterized=True)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (kHz)')


def export_cases(root,name,output=None):
    """Export SIO non-target windows and fixed controls with their original labels."""
    from .results import check_suite
    from .references import protocol_directory
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import soundfile as sf

    root = Path(root).resolve()
    suite, cfg = check_suite(root, name)
    directory = protocol_directory(root, cfg)
    protocol = read_json(directory / 'complete.json')
    evidence=suite/'evidence'
    receipt=read_json(evidence/'completion.json')
    if receipt.get('status')!='verified' or receipt['config_sha256']!=sha256(suite/'config.yaml'):
        raise ValueError('Verified evidence must precede acoustic export')
    chosen = []
    controls = []
    manifest_hashes = {}
    for f in range(cfg['experiment']['folds']):
        fold=protocol['folds'][f]
        rows = read_rows(directory / fold['manifest'])
        manifest_hashes[fold['manifest']] = sha256(directory / fold['manifest'])
        target=[r for r in rows if r['split']=='holdout' and r.get('provider')=='SIO']
        if not target:
            continue
        chosen.extend(dict(r,audit_role='all_SIO_annotated_negative') for r in target if not r['label'])
        positives=defaultdict(list)
        for r in target:
            if r['label']:
                positives[r.get('ecotype') or 'Unspecified'].append(r)
        for eco,rs in sorted(positives.items()):
            chosen.extend(dict(r,audit_role='target_ecotype_example') for r in sorted(rs,key=lambda r:digest(['acoustic-positive',r['id']]))[:4])
        for label in ('AB','HW','KW'):
            pool=[r for r in rows if r['split']=='calibrate' and r['raw_class']==label]
            unique={}
            for r in sorted(pool,key=lambda r:digest(['acoustic-source',r['id']])):
                unique.setdefault(r['recording'],r)
            controls.extend(dict(r,audit_role='same_label_source_control') for r in list(unique.values())[:12])
    target=Path(output).resolve() if output else suite/'acoustics'
    if target.exists():
        raise FileExistsError('Use a new acoustic output directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.acoustics-',dir=target.parent))
    records = read_json(directory / 'recordings.json')
    features = []
    forms = []
    clips = {}
    mapping = []
    try:
        (temp / 'clips').mkdir()
        (temp / 'spectrograms').mkdir()
        (temp / 'private').mkdir()
        (temp / 'paired').mkdir()
        unique={r['id']:r for r in chosen+controls}
        flags=defaultdict(list)
        with (evidence/'case_index.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['id'] in unique:
                    flags[r['id']].append(r)
        for key,r in sorted(unique.items()):
            qid='A'+digest([protocol['identity'],key])[:16]
            x,rate=native_clip(root,r,records[r['audio']],cfg['data']['seconds'])
            d = descriptors(x, rate)
            clips[key] = (x, rate, qid)
            sf.write(temp/'clips'/f'{qid}.wav',x,rate,subtype='FLOAT')
            fig,ax=plt.subplots(figsize=(6,2.4),constrained_layout=True)
            _spectrogram(ax,x,rate,qid)
            fig.savefig(temp / 'spectrograms' / f'{qid}.png', dpi=150)
            plt.close(fig)
            rows = flags.get(key, [])
            any_flag = any(v['flagged'].lower() == 'true' for v in rows)
            metadata=dict(audit_id=qid,sample_id=key,role=r['audit_role'],raw_class=r['raw_class'],provider=r['provider'],
                recording=r['recording'],audio=r['audio'],start_frame=r['start_frame'],native_sample_rate=rate,
                ecotype=r.get('ecotype',''),call_type=r.get('call_type',''),flagged_by_any_fit=any_flag,
                recorder_type='not_in_aggregate_annotation',**d)
            features.append(metadata)
            mapping.append(dict(audit_id=qid, **r))
            forms.append(dict(audit_id=qid,clip=f'clips/{qid}.wav',spectrogram=f'spectrograms/{qid}.png',reviewer='',
                kw_present='',hw_present='',other_biological='',recorder_noise='',vessel_noise='',cooccurrence='',
                confidence='',more_context_needed='',notes=''))
        by_label=defaultdict(list)
        for r in controls:
            by_label[r['raw_class']].append(r)
        for r in chosen:
            if not any(v['flagged'].lower() == 'true' for v in flags.get(r['id'], [])):
                continue
            candidates=by_label[r['raw_class']]
            if not candidates:
                continue
            source=min(candidates,key=lambda q:digest([r['id'],q['id']]))
            x, rate, qid = clips[r['id']]
            sx, srate, sid = clips[source['id']]
            fig,axes=plt.subplots(1,2,figsize=(9,2.8),constrained_layout=True)
            _spectrogram(axes[0],x,rate,f'Flagged target {qid}: annotation {r["raw_class"]}')
            _spectrogram(axes[1],sx,srate,f'Source control {sid}: same annotation')
            for ext in ('pdf', 'png'):
                fig.savefig(temp / 'paired' / f'{qid}.{ext}', dpi=180)
            plt.close(fig)
        write_csv(temp/'digital_acoustic_features.csv',features)
        write_csv(temp/'expert_form.csv',sorted(forms,key=lambda r:digest(['blind-order',r['audit_id']])))
        write_csv(temp/'private'/'annotation_key.csv',mapping)
        shutil.copy2(evidence/'case_index.csv',temp/'private'/'decisions.csv')
        atomic_json(temp/'manifest.json',dict(status='exported_for_independent_review',windows=len(unique),
            target_negative_windows=sum(r['audit_role']=='all_SIO_annotated_negative' for r in unique.values()),
            source_controls=len(controls),protocol_identity=protocol['identity'],manifest_sha256=manifest_hashes,
            native_audio=True,expert_labels_supplied=False,
            scope='Digital level and spectral proxies; not physical SPL, identified sound sources, or true SNR',
            blind_review='Give only clips/, spectrograms/, expert_form.csv to listeners; private/ and paired/ reveal labels or decisions.',
            selection='All SIO annotated negatives; 4 positives/ecotype and up to12 source recordings/label by frozen hash order',
            licensing='Derived clips retain the raw corpus license; retain attribution when sharing.'))
        temp.rename(target)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return target
