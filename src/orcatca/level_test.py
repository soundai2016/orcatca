"""Fixed-threshold digital-gain sensitivity without target-driven retuning."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import numpy as np
import torch

from .audio import load_wave, feature
from .dataset import AudioDataset
from .objective import SUBTYPE
from .utils import atomic_json, read_json, sha256, write_csv


def decision_mismatches(scores, reference, labels, threshold):
    # A float32 cast can round the nextafter cutoff back onto a tied score.
    p = np.asarray(scores, dtype=np.float64)
    q = np.asarray(reference, dtype=np.float64)
    y=np.asarray(labels)
    changed=(p>=threshold)!=(q>=threshold)
    return dict(all_windows=int(changed.sum()),negative_windows=int((changed&(y==0)).sum()),
                positive_windows=int((changed&(y==1)).sum()))


class GainDataset(AudioDataset):
    def __init__(self, root, rows, records, cfg, gain_db, cache_path=None):
        super().__init__(root, rows, records, cfg, cache_path=cache_path)
        self.gain_db=float(gain_db)

    def __getitem__(self,index):
        row=self.rows[index]
        x=load_wave(self.root,row,self.records[row['audio']],self.cfg['data'])
        x=feature(x*np.float32(10**(self.gain_db/20)),self.cfg['data'])
        if self.cache is not None and row['id'] in self.cache.index:
            x=x.astype(self.cfg['cache']['dtype']).astype(np.float32)
        x=np.ascontiguousarray((x+60)/40,dtype=np.float32)
        return (torch.from_numpy(x),row['label'],SUBTYPE[row['raw_class']],self.weights[index],
                self.sites[row['site']],self.recording_ids[row['recording']],index)


def run(root,name,output=None,gains=(-12,-6,0,6,12),method='natural_mixstyle'):
    from .results import check_suite
    from .runtime import Runtime
    from .train import protocol_inputs,predict,training_identity
    from .model import AcousticNet
    from .config import METHODS
    from .evidence import counts,align_predictions
    from .objective import output_contract

    root = Path(root).resolve()
    suite, cfg = check_suite(root, name)
    if method not in cfg['experiment']['methods'] or not gains or 0 not in gains or not np.isfinite(gains).all():
        raise ValueError('Use a declared method and finite gain grid including zero')
    if any(abs(g) > 24 for g in gains):
        raise ValueError('Gain sweep must stay within +/-24 dB')
    output=Path(output).resolve() if output else suite/'level_sensitivity'
    if output.exists():
        raise FileExistsError('Use a new sensitivity output directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.levels-',dir=output.parent))
    rt = Runtime(dict(cfg['runtime'], nproc=1))
    rows_out = []
    zero_checks = []
    try:
        for fold in range(cfg['experiment']['folds']):
            proto,manifest,rows,records,cache_path,cache_hash=protocol_inputs(root,cfg,fold)
            for seed in cfg['experiment']['seeds']:
                fit=suite/f'fold{fold:02d}'/f'{method}_s{seed}'
                cal = read_json(fit / 'calibration.json')
                best = fit / 'best.pt'
                metadata = rt.metadata()
                metadata['world'] = cfg['runtime']['nproc']
                identity=training_identity(root,cfg,fold,method,seed,proto,manifest,cache_hash,metadata)
                if identity!=cal['identity']:
                    raise ValueError('Sensitivity environment or frozen fit identity changed')
                if read_json(fit/'status.json')['status']!='completed' or sha256(best)!=cal['best_sha256']:
                    raise ValueError('Incomplete or altered model')
                saved=torch.load(best,map_location='cpu',weights_only=True)
                if saved['identity']!=cal['identity'] or saved.get('output_contract')!=output_contract(METHODS[method]):
                    raise ValueError('Foreign model')
                model = rt.prepare_model(AcousticNet(saved['width'], saved['dropout']))
                model.load_state_dict(saved['model'])
                for role,filename in [('calibrate','calibration.jsonl.gz'),('holdout','holdout.jsonl.gz')]:
                    receipt=cal['calibration_predictions_sha256'] if role=='calibrate' else read_json(fit/'holdout.json')['predictions_sha256']
                    if sha256(fit / filename) != receipt:
                        raise ValueError('Frozen prediction receipt changed')
                    selected,reference=align_predictions(fit/filename,rows,role)
                    for gain in gains:
                        data=GainDataset(root,selected,records,cfg,gain,cache_path)
                        p=predict(model,data,cfg,rt,temp,f'g{gain}_{fold}_{seed}_{role}',method=METHODS[method])
                        if gain==0:
                            maximum=float(np.max(np.abs(p-reference)))
                            mismatch=[]
                            for alpha in cfg['evaluation']['fpr_targets']:
                                tau=cal['operating_thresholds'].get(f'fpr_{alpha:g}')
                                if tau is not None:
                                    labels=np.asarray([r['label'] for r in selected])
                                    mismatch.append(dict(alpha=alpha,threshold=tau,
                                        **decision_mismatches(p,reference,labels,tau)))
                            zero_checks.append(dict(fold=fold,seed=seed,role=role,max_absolute_score_difference=maximum,
                                decision_mismatch_counts=mismatch,windows=len(selected)))
                            if maximum > 2e-3:
                                raise ValueError('Zero-gain scores differ from frozen predictions')
                        for alpha in cfg['evaluation']['fpr_targets']:
                            tau=cal['operating_thresholds'].get(f'fpr_{alpha:g}')
                            if tau is None:
                                continue
                            rows_out.append(dict(fold=f'fold{fold:02d}',method=method,seed=seed,role=role,
                                digital_gain_db=gain,alpha=alpha,threshold=tau,threshold_refitted=False,
                                **counts(selected,p,tau)))
                del model
        write_csv(temp/'rates.csv',rows_out)
        atomic_json(temp/'design.json',dict(status='computed',method=method,gains_db=list(gains),
            config_sha256=sha256(suite/'config.yaml'),zero_gain_checks=zero_checks,
            scope='Digital waveform gain after fixed resampling and before the log-power frontend; fixed original thresholds',
            reference='Interpret gain contrasts against the recomputed 0 dB row. Zero-gain decision differences from frozen predictions are reported explicitly.',
            conclusions='Sensitivity does not identify actual recorder calibration differences or explain their causal contribution.',
            target_tuning=False,physical_spl_available=False))
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    finally:
        rt.close()
    return output
