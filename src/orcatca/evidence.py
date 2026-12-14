"""Export annotated-window counts and transfer rates from saved predictions."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .calibration import negative_support, weighted_fpr_threshold
from .metrics import arrays, evaluate, fpr_threshold
from .splitting import validate_splits
from .transfer import linked_units
from .utils import atomic_json, digest, read_json, read_rows, sha256, write_csv

METRIC_SCOPE = "Fraction of annotated non-target windows flagged; not continuous-audio false alarms"
ROLES = {"select": "select_best.jsonl.gz", "calibrate": "calibration.jsonl.gz", "holdout": "holdout.jsonl.gz"}
PROVENANCE_KEYS = ("label", "raw_class", "recording", "site", "block", "audio", "start_frame", "annotation_line", "provider", "ecotype", "call_type")


def empirical_curves(labels, scores):
    """Exact inclusive-threshold ROC/PR counts, retaining complete score ties."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    if y.shape != p.shape or not np.isfinite(p).all() or set(y) != {0, 1} or np.any((p < 0) | (p > 1)):
        raise ValueError("Both labels and finite scores in [0,1] are required")
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    ends = np.r_[np.flatnonzero(p[1:] != p[:-1]), len(p)-1]
    tp = np.r_[0, np.cumsum(y)[ends]]
    fp = np.r_[0, np.cumsum(1-y)[ends]]
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(p[0], np.inf), p[ends]],
        tp=tp, fp=fp, tn=int((1-y).sum())-fp, fn=int(y.sum())-tp,
        fpr=fp/(1-y).sum(), tpr=tp/y.sum(), recall=tp/y.sum(),
        precision=np.divide(tp, tp+fp, out=np.ones(len(tp), float), where=(tp+fp)>0)))


def counts(rows, scores, threshold):
    y, p = arrays(rows, scores)
    flagged = p >= threshold
    negatives, positives = y == 0, y == 1
    nn, np_ = int(negatives.sum()), int(positives.sum())
    fn, dp = int((flagged & negatives).sum()), int((flagged & positives).sum())
    answer = dict(negative_windows=nn, flagged_negative_windows=fn,
        target_windows=np_, detected_target_windows=dp,
        annotated_negative_flag_rate=fn/nn if nn else None,
        target_recall=dp/np_ if np_ else None,
        negative_recordings=len({r["recording"] for r in rows if r["label"] == 0}),
        target_recordings=len({r["recording"] for r in rows if r["label"] == 1}),
        negative_blocks=len({r.get("block", r["recording"]) for r in rows if r["label"] == 0}),
        target_blocks=len({r.get("block", r["recording"]) for r in rows if r["label"] == 1}))
    for label in ("AB", "HW"):
        mask = np.array([r["raw_class"] == label for r in rows])
        n = int(mask.sum())
        hit = int((mask & flagged).sum())
        answer.update({label+"_windows": n, label+"_flagged": hit,
                       label+"_flag_rate": hit/n if n else None,
                       label+"_recordings": len({r["recording"] for r in rows if r["raw_class"] == label})})
    return answer


def align_predictions(path, manifest, role):
    scores = read_rows(path)
    wanted = {r["id"]: r for r in manifest if r["split"] == role}
    supplied = {r["id"]: r for r in scores}
    if len(supplied) != len(scores) or set(wanted) != set(supplied):
        raise ValueError(f"Prediction identities differ from manifest: {path}")
    rows = []
    for key in sorted(wanted):
        for field in PROVENANCE_KEYS:
            if field not in supplied[key] or supplied[key][field] != wanted[key].get(field):
                raise ValueError(f"Prediction provenance mismatch: {field} in {path}")
        rows.append(wanted[key])
    p = np.asarray([supplied[r["id"]]["p"] for r in rows], float)
    arrays(rows, p)
    return rows, p


def delete_unit_counts(total, removed):
    """Linked units partition recordings and blocks, so counts subtract exactly."""
    result = {k:total[k]-removed[k] for k in total if "rate" not in k and k != "target_recall"}
    for numerator, denominator, rate in [
        ("flagged_negative_windows", "negative_windows", "annotated_negative_flag_rate"),
        ("detected_target_windows", "target_windows", "target_recall"),
        ("AB_flagged", "AB_windows", "AB_flag_rate"),
        ("HW_flagged", "HW_windows", "HW_flag_rate")]:
        result[rate] = result[numerator]/result[denominator] if result[denominator] else None
    return result


def calibration_rule(rows, p, alpha, settings, mode="natural"):
    keep = np.array([True if mode in {"natural", "equal_collection"} else
        (r.get("group") == "DFO" if mode == "DFO_only" else r.get("group") != "DFO") for r in rows])
    subset = [r for r, k in zip(rows, keep) if k]
    scores = np.asarray(p)[keep]
    support = negative_support(subset, settings)
    if support["status"] != "supported_empirically":
        return None, subset, support
    if mode != "equal_collection":
        return fpr_threshold(subset, scores, alpha, True), subset, support
    cutoffs = []
    for label in ("AB", "HW"):
        ids = [i for i, r in enumerate(subset) if r["raw_class"] == label]
        sizes = Counter(subset[i].get("group", subset[i]["site"]) for i in ids)
        weights = np.array([1.0/sizes[subset[i].get("group", subset[i]["site"])] for i in ids])
        cutoffs.append(weighted_fpr_threshold(scores[ids], weights, alpha))
    return max(cutoffs), subset, support


def split_projection(rows, scores, target, target_scores, alpha, settings, fold, repeats=10):
    """Disjoint calibration/check linked units; no target-dependent split search."""
    units = linked_units(rows)
    strata = defaultdict(list)
    for key, indices in units:
        strata[tuple(sorted({rows[i]["site"] for i in indices}))].append((key, indices))
    output = []
    for repeat in range(repeats):
        sides = [[], []]
        for site, group in sorted(strata.items()):
            order = sorted(group, key=lambda item: digest([7301, fold, repeat, site, item[0]]))
            for j, (_, ids) in enumerate(order):
                sides[j % 2].extend(ids.tolist())
        for side in range(2):
            fi, ci = sorted(sides[side]), sorted(sides[1-side])
            base = dict(repeat=repeat, side=side, alpha=alpha,
                uncertainty="descriptive_shared_recordings", independent_replicates=False)
            fit = [rows[i] for i in fi]
            check = [rows[i] for i in ci]
            if not fit or not check:
                output.append(dict(base, status="withheld_empty_partition"))
                continue
            tau, _, support = calibration_rule(fit, np.asarray(scores)[fi], alpha, settings)
            if tau is None or any(not any(r["raw_class"] == c for r in check) for c in ("AB", "HW")):
                output.append(dict(base, status="withheld_source_support"))
                continue
            a = counts(check, np.asarray(scores)[ci], tau)
            b = counts(target, target_scores, tau)
            if not b["negative_windows"]:
                output.append(dict(base, status="withheld_target_negatives"))
                continue
            projected = sum(b[c+"_windows"]*a[c+"_flag_rate"] for c in ("AB", "HW"))/b["negative_windows"]
            output.append(dict(base, status="computed", threshold=tau,
                projected_negative_flag_rate=projected,
                difference_percentage_points=100*(b["annotated_negative_flag_rate"]-projected),
                **{"source_check_"+k:v for k,v in a.items()}, **{"target_"+k:v for k,v in b.items()}))
    return output


def _recall_groups(base, rows, scores, threshold, key):
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        if row["label"] == 1:
            grouped[row.get(key) or "Unspecified"].append(i)
    return [dict(base, **{key:value}, target_windows=len(ids),
        detected_target_windows=int((scores[ids] >= threshold).sum()),
        target_recall=float((scores[ids] >= threshold).mean()),
        recordings=len({rows[i]["recording"] for i in ids}),
        blocks=len({rows[i].get("block", rows[i]["recording"]) for i in ids}))
        for value, ids in sorted(grouped.items())]


def _exclusions(root):
    out = []
    path = root / "state/protocol/annotation_exclusions.csv"
    annotation_file = root / "dclde_2027_killer_whales/Annotations.csv"
    if not path.exists() or not annotation_file.exists():
        return out
    with annotation_file.open(encoding="utf-8-sig", newline="") as f:
        metadata = {line:{k.strip().lower():v for k,v in r.items() if k is not None}
                    for line,r in enumerate(csv.DictReader(f), 2)}
    with path.open(newline="") as f:
        counter = Counter()
        for r in csv.DictReader(f):
            ann = metadata.get(int(r["line"]), {})
            counter[(ann.get("provider", "Unresolved"), ann.get("classspecies", "Unknown"), r["reason"])] += 1
    return [dict(provider=p, original_label=l, reason=r, annotation_rows=n) for (p,l,r),n in sorted(counter.items())]


def _figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = pd.read_csv(out / "rates.csv")
    primary = rates[(rates.role == "holdout") & (rates.alpha == .01)] if len(rates) else rates
    if primary.empty:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    colors = ["#1764ab", "#53a0cf", "#576579", "#79b8ad"]
    groups = list(primary.groupby(["held_collection", "method"], sort=False))
    labels = []
    for i, ((collection, method), group) in enumerate(groups):
        labels.append(collection+"\n"+method.replace("natural_", "").replace("_mixstyle", ""))
        for ax, metric in zip(axes, ["annotated_negative_flag_rate", "target_recall"]):
            values = group[metric].to_numpy()*100
            ax.scatter(np.arange(len(values))*.09+i-.09, values, color=colors[i % 4], s=25)
            ax.plot([i-.18,i+.18], [np.nanmean(values)]*2, color=colors[i % 4], lw=2)
    for ax, label in zip(axes, ["Annotated non-target windows flagged (%)", "Killer whale recall (%)"]):
        ax.set_ylabel(label)
        ax.set_xticks(range(len(groups)), labels, rotation=65, ha="right", fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Full source-calibration thresholds; dots are seeds sharing recordings", fontsize=10)
    path = out / "figures"
    path.mkdir()
    for suffix in ("pdf", "png"):
        fig.savefig(path / ("operating_points."+suffix), dpi=200)
    plt.close(fig)
    return ["figures/operating_points.pdf", "figures/operating_points.png"]


def export_run(root, name, output=None):
    """Verify every expected fit and export a new atomic, traceable evidence set."""
    from .results import check_suite
    from .references import protocol_directory

    root = Path(root).resolve()
    suite, cfg = check_suite(root, name)
    protocol_dir = protocol_directory(root,cfg)
    protocol = read_json(protocol_dir / "complete.json")
    expected = cfg["experiment"]["folds"]*len(cfg["experiment"]["methods"])*len(cfg["experiment"]["seeds"])
    target = Path(output).resolve() if output else suite / "evidence"
    if target.exists():
        raise FileExistsError("Use a new evidence output directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".evidence-", dir=target.parent))
    tables = {key:[] for key in ["rates", "recall_by_ecotype", "recall_by_call_type", "calibration_sensitivity",
        "data_flow", "site_metrics", "case_index", "projection", "recording_sensitivity", "fit_index"]}
    hashes = {}
    fit_count = 0
    try:
        for filename, expected_hash in protocol["files"].items():
            if sha256(protocol_dir / filename) != expected_hash:
                raise ValueError("Protocol checksum mismatch: "+filename)
        for f in range(cfg["experiment"]["folds"]):
            fold = protocol["folds"][f]
            fname = f"fold{f:02d}"
            manifest = read_rows(protocol_dir / fold["manifest"])
            validate_splits(manifest)
            if any(r.get("provider") == "SIO" and not r.get("time_metadata_available") for r in manifest):
                raise ValueError("SIO recording-date metadata missing")
            cells = defaultdict(list)
            for row in manifest:
                cells[row["provider"],row["site"],row["split"],row["raw_class"]].append(row)
            for (provider,site,role,label),rs in sorted(cells.items()):
                tables["data_flow"].append(dict(fold=fname,held_collection=fold["holdout_source"],provider=provider,
                    site=site,role=role,label=label,windows=len(rs),recordings=len({r["recording"] for r in rs}),
                    blocks=len({r["block"] for r in rs})))
            for method in cfg["experiment"]["methods"]:
                for seed in cfg["experiment"]["seeds"]:
                    fit = suite / fname / f"{method}_s{seed}"
                    base = dict(fold=fname, held_collection=fold["holdout_source"], method=method, seed=seed)
                    status = read_json(fit / "status.json")
                    cal = read_json(fit / "calibration.json")
                    held = read_json(fit / "holdout.json")
                    if status.get("status") != "completed" or status.get("identity") != cal["identity"]:
                        raise ValueError("Incomplete or foreign fit: "+str(fit))
                    best_hash = sha256(fit / "best.pt")
                    if best_hash != cal["best_sha256"] or best_hash != held["best_sha256"] or held["manifest_sha256"] != sha256(protocol_dir / fold["manifest"]):
                        raise ValueError("Checkpoint/manifest identity mismatch: "+str(fit))
                    receipts = {"calibration.jsonl.gz": cal.get("calibration_predictions_sha256"),
                                "select_best.jsonl.gz": cal.get("select_best_predictions_sha256"),
                                "holdout.jsonl.gz": held.get("predictions_sha256")}
                    if held.get("identity") != cal["identity"] or any(sha256(fit/file) != expected_hash for file,expected_hash in receipts.items()):
                        raise ValueError("Frozen prediction receipt mismatch: "+str(fit))
                    roles={role:align_predictions(fit/file,manifest,role) for role,file in ROLES.items()}
                    for file in [*ROLES.values(), "calibration.json", "holdout.json", "best.pt", "status.json", "initialization.json"]:
                        hashes[str((fit/file).relative_to(suite))]=sha256(fit/file)
                    cr, cp = roles["calibrate"]
                    tr, tp = roles["holdout"]
                    for alpha in cfg["evaluation"]["fpr_targets"]:
                        tau,_,support=calibration_rule(cr,cp,alpha,cfg["evaluation"])
                        saved=cal["operating_thresholds"].get(f"fpr_{alpha:g}")
                        if (tau is None) != (saved is None) or (tau is not None and abs(tau-saved)>1e-10):
                            raise ValueError("Recomputed threshold differs from frozen rule")
                        if tau is not None:
                            for role,(rr,pp) in roles.items():
                                b=dict(base,alpha=alpha,threshold=tau,role=role,
                                    role_scope="source_threshold_fit" if role=="calibrate" else "source_model_selection" if role=="select" else "held_collection")
                                tables["rates"].append(dict(b,**counts(rr,pp,tau),metric_scope=METRIC_SCOPE))
                                tables["recall_by_ecotype"].extend(_recall_groups(b,rr,pp,tau,"ecotype"))
                                tables["recall_by_call_type"].extend(_recall_groups(b,rr,pp,tau,"call_type"))
                            for r,p in zip(tr,tp):
                                if r["label"]==0:
                                    tables["case_index"].append(dict(base,alpha=alpha,threshold=tau,score=float(p),flagged=bool(p>=tau),**{k:r.get(k) for k in ["id",*PROVENANCE_KEYS]}))
                            full_counts=counts(tr,tp,tau)
                            for key,ids in linked_units(tr):
                                if len(ids)<len(tr):
                                    removed=counts([tr[i] for i in ids],tp[ids],tau)
                                    tables["recording_sensitivity"].append(dict(base,alpha=alpha,threshold=tau,
                                        removed_linked_unit=key,scope="deletion_sensitivity_not_confidence_interval",**delete_unit_counts(full_counts,removed)))
                        for mode in ("natural","equal_collection","DFO_only","without_DFO"):
                            t,rr,sp=calibration_rule(cr,cp,alpha,cfg["evaluation"],mode)
                            nn=[r for r in rr if not r["label"]]
                            b=dict(base,alpha=alpha,mode=mode,threshold=t,
                                status="computed" if t is not None else "withheld_source_support",
                                calibration_negatives=len(nn),dfo_negative_share=sum(r.get("group")=="DFO" for r in nn)/len(nn) if nn else None,
                                AB_windows=sp["by_subtype"]["AB"]["windows"],HW_windows=sp["by_subtype"]["HW"]["windows"])
                            tables["calibration_sensitivity"].append(dict(b,**({"target_"+k:v for k,v in counts(tr,tp,t).items()} if t is not None else {})))
                        tables["projection"].extend(dict(base,**row) for row in split_projection(cr,cp,tr,tp,alpha,cfg["evaluation"],f))
                    for role,(rr,pp) in roles.items():
                        curve_dir = temp / "curves" / fname / f"{method}_s{seed}"
                        curve_dir.mkdir(parents=True, exist_ok=True)
                        if {r["label"] for r in rr} == {0,1}:
                            empirical_curves([r["label"] for r in rr],pp).to_csv(curve_dir/(role+".csv.gz"),index=False,compression="gzip")
                        for site in sorted({r["site"] for r in rr}):
                            ids=[i for i,r in enumerate(rr) if r["site"]==site]
                            m=evaluate([rr[i] for i in ids],pp[ids],.5,cfg["experiment"]["selection_max_fpr"])
                            tables["site_metrics"].append(dict(base,role=role,site=site,n=m["n"],negative_windows=m["fp"]+m["tn"],
                                auc=m["auc"],pauc=m["pauc"],pauc_status=m["pauc_status"],pauc_max_fpr=m["pauc_max_fpr"],recordings=m["independent_recordings"]))
                    epochs=[read_json(p) for p in sorted(fit.glob("epoch_*.json"))]
                    tables["fit_index"].append(dict(base,epochs=len(epochs),best_sha256=best_hash,
                        checkpoint_epoch=cal["checkpoint_epoch"],identity=cal["identity"]))
                    fit_count+=1
        if fit_count != expected:
            raise ValueError("Expected fitted-model count differs")
        for key,rows in tables.items():
            write_csv(temp/(key+".csv"), rows)
        write_csv(temp/"exclusions.csv",_exclusions(root))
        rates=pd.DataFrame(tables["rates"])
        if len(rates):
            summary=rates.groupby(["fold","held_collection","method","alpha","role"],dropna=False).agg(
                seeds=("seed","nunique"),threshold_mean=("threshold","mean"),threshold_min=("threshold","min"),threshold_max=("threshold","max"),
                negative_flag_rate_mean=("annotated_negative_flag_rate","mean"),target_recall_mean=("target_recall","mean")).reset_index()
            summary["scope"]="Optimization seeds share recordings; no independent-deployment interval"
            summary.to_csv(temp/"seed_summary.csv",index=False)
        projection=pd.DataFrame(tables["projection"])
        ok=projection[projection.status=="computed"] if len(projection) else projection
        if len(ok):
            columns=["projected_negative_flag_rate","difference_percentage_points","source_check_target_recall","target_target_recall"]
            ok.groupby(["fold","held_collection","method","seed","alpha"])[columns].mean().reset_index().to_csv(temp/"projection_seed_means.csv",index=False)
        figures=_figures(temp) if len(rates) else []
        atomic_json(temp/"completion.json",dict(status="verified",expected_fits=expected,verified_fits=fit_count,
            protocol_identity=protocol["identity"],config_sha256=sha256(suite/"config.yaml"),input_sha256=hashes,
            metric_scope=METRIC_SCOPE,uncertainty="Per-seed values and linked-recording deletion sensitivity; repeated partitions are non-independent",
            acoustic_judgments="not_supplied",continuous_audio_evaluation="not_supplied",figures=figures,
            limitations=["Calibration-set recall is fitted-source performance; projection.csv also reports disjoint source checks.",
                "Collection categories are annotation strata, not acoustically homogeneous sound classes.",
                "A corrected retrospective split does not create a new external test collection."]))
        temp.rename(target)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    return target
