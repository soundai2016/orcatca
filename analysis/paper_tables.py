"""Export the manuscript tables and compare their displayed cells with the PDFs.

Reference cells below were transcribed from main(2).pdf (Tables 1--3) and
supplement(7).pdf (Tables S2--S11), not generated from the repository's CSVs.
Rows retain unrounded values; display_rows use the precision printed in the
manuscript. Percentages and percentage-point differences are explicitly named.
Table S1 is descriptive and preserves the manuscript wording while disclosing
two implementation details rather than silently rewriting the paper.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import BASE, BINARY, SEEDS, binary_rows, read
from report import (
    COLLECTIONS, METHODS, level_groups, population_rates, site_rates, split_rates,
    thresholds,
)

FOLD_ORDER = ("fold00", "fold02", "fold01")
ECOTYPES = ("SRKW", "TKW", "OKW", "NRKW", "Unspecified")
MODEL_NAMES = ("Binary", "Fine", "Coarse", "Three-class")


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _check_value(actual, expected, where):
    """Compare a printed cell, including lists of seed-ordered integer counts."""
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Paper table mismatch at {where}: {actual!r} != {expected!r}")
        return sum(_check_value(a, b, f"{where}[{i}]") for i, (a, b) in enumerate(zip(actual, expected)))
    if actual != expected:
        raise ValueError(f"Paper table mismatch at {where}: {actual!r} != {expected!r}")
    return int(isinstance(expected, (int, float)))


def _unit(column):
    if column.endswith("_pct"):
        return "percent (100 times a fraction; 1 means 1 percent)"
    if column.endswith("_pp"):
        return "percentage points (100 times a difference of fractions)"
    if column.endswith("_dbfs"):
        return "dB re FS"
    if column.endswith("_db"):
        return "dB"
    if column.endswith("_s"):
        return "seconds"
    if column.endswith("_score"):
        return "score on the 0 to 1 scale"
    if column == "sweep_similarity":
        return "dimensionless cosine similarity"
    if column == "binary_flags":
        return "binary decisions in seed_order (0=no flag; 1=flag)"
    if column == "file_start_date":
        return "ISO calendar date, or Total"
    if column == "windows_per_bout_or_total_bouts":
        return "window counts per bout; Total row contains the number of bouts"
    if column in {"collection", "role", "model", "ecotype", "site", "label", "half", "window", "match",
                  "calibration_weighting", "threshold_protocol", "input_transform"}:
        return "identifier or category"
    return "count (seed-ordered lists follow seed_order)"


def _table(name, page, columns, values, reference, precision, sources, notes=()):
    if len(values) != len(reference):
        raise ValueError(f"{name}: {len(values)} rows, manuscript has {len(reference)}")
    rows = [_clean(dict(zip(columns, v))) for v in values]
    display = [
        {key: (round(val, precision[key]) if val is not None and key in precision else val)
         for key, val in row.items()}
        for row in rows
    ]
    checks = 0
    for i, (row, expected) in enumerate(zip(display, reference)):
        if len(expected) != len(columns):
            raise ValueError(f"Internal reference column count for {name} row {i}")
        for key, cell in zip(columns, expected):
            checks += _check_value(row[key], cell, f"{name} row {i + 1} {key}")
    return {
        "schema": "orcatca.paper_table/v1", "table": name,
        "paper_source": {"file": "main(2).pdf" if not name.startswith("Table S") else "supplement(7).pdf", "page": page},
        "source_files": sources, "seed_order": list(SEEDS), "columns": columns,
        "units": {c: _unit(c) for c in columns},
        "display_decimal_places": precision, "rows": rows, "display_rows": display,
        "notes": list(notes),
        "validation": {"status": "matched_manuscript_printed_values", "numeric_cells_checked": checks,
                       "reference": "Manually transcribed printed cells; independent of computed rows"},
    }


def _table1(data):
    flow = read(data / "window_flow.csv")
    values = []
    for fold in FOLD_ORDER:
        row = [COLLECTIONS[fold]]
        for role, label, count in (("calibrate", "HW", "blocks"), ("calibrate", "AB", "blocks"),
                                   ("holdout", "HW", "recordings"), ("holdout", "AB", "recordings"),
                                   ("holdout", "KW", "recordings")):
            sub = flow[(flow.fold == fold) & (flow.role == role) & (flow.label == label)]
            row.extend((int(sub.windows.sum()), int(sub[count].sum())))
        values.append(row)
    reference = [
        ["Scripps", 12317, 33, 916, 52, 100, 2, 52, 17, 2539, 62],
        ["JASCO–ONC", 11876, 36, 1194, 39, 339, 286, 929, 104, 12693, 226],
        ["DFO", 14, 2, 123, 9, 113602, 5211, 9112, 3046, 24813, 1568],
    ]
    return _table("Table 1", 4, ["collection", "calibration_HW_windows", "calibration_HW_site_days",
        "calibration_AB_windows", "calibration_AB_site_days", "test_HW_windows", "test_HW_recordings",
        "test_AB_windows", "test_AB_recordings", "test_KW_windows", "test_KW_recordings"],
        values, reference, {}, ["data/window_flow.csv"],
        ["Parentheses in the manuscript count calibration site-days or test recordings; one recording may contain multiple labels."])


def _table2(data):
    full = binary_rows(read(data / "full_counts.csv"))
    values = []
    for fold in FOLD_ORDER:
        for role in ("calibrate", "holdout"):
            rows = full[(full.fold == fold) & (full.role == role)].sort_values("seed")
            if tuple(rows.seed) != SEEDS:
                raise ValueError("Incomplete seed panel for Table 2")
            values.append([COLLECTIONS[fold], role, rows.flagged_negative_windows.tolist(),
                int(rows.negative_windows.iloc[0]), 100 * rows.annotated_negative_flag_rate.mean(),
                rows.detected_target_windows.tolist(), int(rows.target_windows.iloc[0]), 100 * rows.target_recall.mean()])
    reference = [
        ["Scripps", "calibrate", [22,36,33],13233,0.23,[2576,2828,2873],3705,74.5],
        ["Scripps", "holdout", [9,11,16],152,7.89,[1496,1632,1867],2539,65.6],
        ["JASCO–ONC", "calibrate", [32,27,29],13070,0.22,[2366,2396,2577],3766,65.0],
        ["JASCO–ONC", "holdout", [32,38,45],1268,3.02,[7562,7394,8221],12693,60.9],
        ["DFO", "calibrate", [1,1,1],137,0.73,[1003,1221,1118],1423,78.3],
        ["DFO", "holdout", [9054,28787,15864],122714,14.59,[13108,18438,17140],24813,65.4],
    ]
    return _table("Table 2", 9, ["collection","role","flag_counts","non_target_windows","flag_rate_pct",
        "detection_counts","KW_windows","recall_pct"], values, reference, {"flag_rate_pct":2,"recall_pct":1},
        ["data/full_counts.csv"], ["Binary detector, alpha=0.01; means are over seeds 17, 29, 43, with each calibration/test pair sharing the threshold."])


def _table3(data):
    frame = read(data / "day_summary.csv")
    frame = frame[frame.method == BINARY]
    values=[]
    for fold in FOLD_ORDER:
        sub=frame[frame.fold == fold].sort_values("seed")
        values.append([COLLECTIONS[fold],int(sub.target_days.iloc[0]),sub.days_1.tolist(),sub.days_5.tolist(),
                       sub.extra_hits.tolist(),sub.on_new_days.tolist(),sub.additional_flags.tolist()])
    reference=[
        ["Scripps",46,[43,45,46],[46,46,46],[695,456,397],[24,5,0],[22,15,13]],
        ["JASCO–ONC",74,[73,72,72],[73,73,73],[3534,3245,2656],[0,1,1],[113,101,116]],
        ["DFO",223,[196,207,207],[217,207,210],[8762,1209,2561],[29,0,3],[20737,5122,6573]],
    ]
    return _table("Table 3",11,["collection","KW_site_days","days_detected_1pct","days_detected_5pct",
        "extra_KW_detections","detections_on_new_days","extra_non_target_flags"],values,reference,{},
        ["data/day_summary.csv","data/day_deletions.csv.gz","data/full_counts.csv","data/day_inventory.csv"],
        ["New site-days have zero KW detections at 1% and at least one at 5%; extra flags cover all non-targets."])


def _table_s1():
    rows=[
        {"setting":"Input","seconds":5,"sample_rate_hz":16000,"resampling":"scipy.signal.resample_poly; reduced rational ratio; Kaiser beta=5; zero extension"},
        {"setting":"Spectrum","window_samples":512,"window":"periodic Hann","hop_samples":160,"frames":497,"bins":234,
         "low_bin_hz":218.75,"high_bin_hz":7500,"power_floor":1e-12,"clip_dbfs":[-120,40],"scaling":"(x + 60) / 40"},
        {"setting":"Augmentation","copies":2,"copy_weights":"equal","probability":0.5,"beta_parameters":[0.3,0.3],
         "statistics":"per-bin temporal mean and standard deviation","donor":"another site if available; otherwise another file","evaluation":"disabled"},
        {"setting":"Network","stem_kernel":7,"stem_stride":2,"max_pool_kernel":3,"blocks_per_stage":2,
         "stage_channels":[32,64,128,256],"normalization":"group normalization","activation":"SiLU",
         "pooling_as_printed":"temporal mean and SD pooling","dropout":0.15,"logits":[2,3],"binary_score":"KW probability from the two-way softmax head"},
        {"setting":"Training","optimizer":"AdamW","weight_decay":0.001,"label_smoothing":0.02,"accumulated_batches":16,
         "batch_size":16,"warmup_epochs":3,"peak_learning_rate":0.0003,"schedule":"cosine decay",
         "ema_decay":0.995,"seeds":[17,29,43]},
        {"setting":"Selection","metric":"highest mean full ROC AUC over eligible selection sites",
         "site_requirement":"both classes; at least 20 non-target windows in at least 5 files","patience_epochs":10,"max_epochs":50},
    ]
    notes=[
        {"field":"Network.pooling_as_printed","paper":"temporal mean and SD pooling",
         "implementation":"AcousticNet.forward flattens both frequency and time before mean/variance pooling.",
         "source":"src/orcatca/model.py","status":"descriptive_difference"},
        {"field":"Spectrum","paper":"Table S1 does not describe cache quantization.",
         "implementation":"The recorded configuration caches features as float16; replay restores float32 after this quantization.",
         "source":"configs/recorded.yaml; analysis/rescore.py","status":"omitted_implementation_detail"},
    ]
    references={
        "configs/recorded.yaml":"a15c930871fca04aa73f30f7b2f0e73c5077338472ba0b256bcdc0d9597ce3ac",
        "src/orcatca/model.py":"8fcd6d2c29832007d67f01478af39506c669d51df5f00c413a9592db767404ab",
        "src/orcatca/audio.py":"77950fdefcdf5c4b371b3dba22a0ddbc40878cde0acccb40656cefe9d11d5436",
        "src/orcatca/cache.py":"188d5ac9d0dcc27d78b43e7504f577d67efdedc5666f6138e6363ef9a9601619",
        "src/orcatca/train.py":"8276023513fe271d20ff40aa4a6f38e9875a6b3b53a6651ddb78127463c3b373",
        "analysis/rescore.py":"0c57b73520674d9d0422e1cdf7c2d5227d10164da1232a5c14cd7c5f5e6bbf3c",
    }
    receipts={}
    for name,expected in references.items():
        path=BASE/name
        actual=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        receipts[name]={"reference_sha256":expected,"actual_sha256":actual,"matches_reference":actual==expected}
    changed=[name for name,item in receipts.items() if not item["matches_reference"]]
    if changed:
        notes.append({"status":"implementation_sources_modified_or_missing","source_files":changed,
                      "explanation":"The S1 text and the two implementation notes describe the pinned 8760ad3 sources. Modified or missing sources require a new code review; numerical paper-table checks do not verify their current behavior."})
    return {"schema":"orcatca.paper_table/v1","table":"Table S1","paper_source":{"file":"supplement(7).pdf","page":2},
            "source_files":list(references),"implementation_source_sha256":receipts,
            "rows":rows,"implementation_notes":notes,
            "validation":{"status":"manuscript_transcription_with_disclosed_implementation_differences","numeric_cells_checked":0}}


def _table_s2(data):
    rows=list(split_rates(read(data / "split_comparisons.csv")))
    values=[]
    for row in rows:
        values.append([COLLECTIONS[row["fold"]],int(row["rule"]*100),MODEL_NAMES[METHODS.index(row["objective"])]]+
                      [100*row[k] for k in ("check_HW","check_AB","test_HW","test_AB","projected","observed","difference","maximum","above_maximum")]+
                      [row["n_above_maximum"]])
    reference=[
        ["Scripps",1,"Binary",.33,1.38,2.93,17.95,.69,8.07,7.38,1.38,6.69,30],
        ["Scripps",1,"Fine",.38,1.22,2.57,20.96,.67,8.86,8.19,1.24,7.62,30],
        ["Scripps",1,"Coarse",.35,1.18,3.43,25.19,.63,10.88,10.24,1.18,9.69,30],
        ["Scripps",1,"Three-class",.38,1.17,3.87,31.35,.65,13.27,12.62,1.20,12.07,30],
        ["Scripps",5,"Binary",1.08,5.73,7.67,40.90,2.67,19.04,16.37,5.73,13.30,30],
        ["Scripps",5,"Fine",1.02,5.61,7.87,39.68,2.59,18.75,16.16,5.61,13.14,30],
        ["Scripps",5,"Coarse",1.09,6.12,8.,49.29,2.81,22.13,19.32,6.12,16.01,30],
        ["Scripps",5,"Three-class",1.05,5.96,9.33,52.18,2.73,23.99,21.26,5.96,18.03,30],
        ["JASCO–ONC",1,"Binary",.20,1.32,1.60,3.62,1.02,3.08,2.06,1.32,1.75,29],
        ["JASCO–ONC",1,"Fine",.34,1.86,2.53,5.41,1.45,4.64,3.19,1.86,2.78,30],
        ["JASCO–ONC",1,"Coarse",.24,1.77,1.93,3.75,1.36,3.26,1.90,1.77,1.50,28],
        ["JASCO–ONC",1,"Three-class",.32,1.62,3.69,4.86,1.27,4.55,3.27,1.62,2.92,30],
        ["JASCO–ONC",5,"Binary",1.22,7.01,10.21,12.39,5.46,11.80,6.35,7.01,4.80,26],
        ["JASCO–ONC",5,"Fine",1.35,7.81,12.21,15.81,6.08,14.85,8.76,7.81,7.03,26],
        ["JASCO–ONC",5,"Coarse",1.17,7.07,8.62,13.01,5.49,11.84,6.34,7.07,4.76,26],
        ["JASCO–ONC",5,"Three-class",1.41,8.14,18.31,18.66,6.34,18.56,12.22,8.14,10.42,29],
    ]
    columns=["collection","rule_pct","model","check_HW_pct","check_AB_pct","test_HW_pct","test_AB_pct",
             "projected_pct","observed_pct","excess_pp","maximum_check_pct","above_maximum_pp","count_above_maximum"]
    return _table("Table S2",3,columns,values,reference,{c:2 for c in columns[3:-1]},["data/split_comparisons.csv"],
        ["Differences are computed before rounding. M is the mean within-comparison maximum, not the maximum of two means. The 30 comparisons reuse recordings and are not independent replicates."])


def _table_s3(data):
    rows=list(thresholds(read(data/"full_counts.csv"),read(data/"split_comparisons.csv")))
    values=[]
    for fold in FOLD_ORDER:
        for alpha in (.01,.05):
            row=next(x for x in rows if x["fold"]==fold and x["alpha"]==alpha)
            values.append([row["collection"],int(alpha*100)]+[None if row[g] is None else row[g][s] for g in ("full","split") for s in ("mean","min","max")])
    reference=[
        ["Scripps",1,.9649,.9514,.9729,.9562,.8439,.9880],
        ["Scripps",5,.6354,.5271,.7084,.5991,.1892,.8558],
        ["JASCO–ONC",1,.9859,.9844,.9885,.9832,.9600,.9937],
        ["JASCO–ONC",5,.8012,.7801,.8161,.7695,.4097,.9582],
        ["DFO",1,.9853,.9826,.9898,None,None,None],
        ["DFO",5,.9760,.9723,.9792,None,None,None],
    ]
    columns=["collection","rule_pct"]+[f"{g}_{s}_score" for g in ("full","split") for s in ("mean","min","max")]
    return _table("Table S3",4,columns,values,reference,{c:4 for c in columns[2:]},["data/full_counts.csv","data/split_comparisons.csv"],
                  ["Full calibration uses 3 fitted thresholds; split calibration uses 30. DFO split results are null because HW support was insufficient."])


def _table_s4(data):
    rows=list(population_rates(binary_rows(read(data/"population_counts.csv"))))
    values=[]
    for fold in FOLD_ORDER:
        for eco in ECOTYPES:
            row=next(x for x in rows if x["fold"]==fold and x["ecotype"]==eco)
            out=[COLLECTIONS[fold],eco]
            for role in ("calibrate","holdout"):
                x=row[role]
                out += [None]*5 if x is None else [x["windows"],x["recordings"],x["blocks"],
                    [d["detected_target_windows"] for d in x["detections"]],100*x["recall"]]
            values.append(out)
    reference=[
        ["Scripps","SRKW",1661,110,10,[1331,1430,1467],84.8,81,5,5,[28,37,40],43.2],
        ["Scripps","TKW",999,81,8,[421,518,530],49.0,2113,49,35,[1310,1382,1593],67.6],
        ["Scripps","OKW",78,9,3,[36,37,35],46.2,344,8,6,[157,212,233],58.3],
        ["Scripps","NRKW",206,28,7,[127,142,156],68.8,None,None,None,None,None],
        ["Scripps","Unspecified",761,36,12,[661,701,685],89.7,1,1,1,[1,1,1],100.0],
        ["JASCO–ONC","SRKW",1813,152,8,[1097,1089,1186],62.0,7440,106,40,[4548,4436,4965],62.5],
        ["JASCO–ONC","TKW",726,39,11,[487,520,531],70.6,352,11,7,[223,204,234],62.6],
        ["JASCO–ONC","OKW",128,13,1,[63,51,76],49.5,None,None,None,None,None],
        ["JASCO–ONC","NRKW",1070,56,9,[713,731,778],69.2,None,None,None,None,None],
        ["JASCO–ONC","Unspecified",29,18,9,[6,5,6],19.5,4901,146,60,[2791,2754,3022],58.3],
        ["DFO","SRKW",648,25,5,[435,531,462],73.5,6546,454,26,[4078,5151,4838],71.6],
        ["DFO","TKW",48,5,3,[33,43,37],78.5,8524,472,85,[3958,5731,5164],58.1],
        ["DFO","OKW",None,None,None,None,None,1199,98,20,[703,991,943],73.3],
        ["DFO","NRKW",None,None,None,None,None,8231,471,81,[4234,6378,6011],67.3],
        ["DFO","Unspecified",727,29,9,[535,647,619],82.6,313,133,70,[135,187,184],53.9],
    ]
    columns=["collection","ecotype"]+[f"{role}_{c}" for role in ("calibration","test") for c in ("windows","recordings","site_days","detections","recall_pct")]
    return _table("Table S4",4,columns,values,reference,{"calibration_recall_pct":1,"test_recall_pct":1},["data/population_counts.csv"],
        ["Alpha=0.01, binary; absent populations are null, not zero. Detection counts follow seed_order."])


def _table_s5(data):
    acoustic=read(data/"acoustic_windows.csv").query("role=='all_SIO_annotated_negative'").set_index("id")
    rows=list(site_rates(read(data/"two_transfers_binary.csv"),binary_rows(read(data/"split_comparisons.csv")),acoustic))
    values=[[r["site"],r["label"],r["n"],r["recordings"],r["blocks"],r["full_flags"],100*r["full_rate"],
             r["split_flags"],100*r["split_rate"],100*r["contribution"]] for r in rows]
    reference=[
        ["Cape Elizabeth","AB",42,14,8,26,20.63,275,21.83,5.650],
        ["Cape Elizabeth","HW",100,2,2,9,3.,88,2.93,1.715],
        ["Quinault Canyon","AB",10,3,3,1,3.33,5,1.67,.019],
        ["Boundary Pass","AB",29,6,6,15,17.24,146,16.78,.354],
        ["Haro Strait North","AB",473,52,35,23,1.62,246,1.73,.153],
        ["Haro Strait South","AB",384,40,27,46,3.99,449,3.90,.780],
        ["Strait of Georgia","AB",43,6,6,18,13.95,167,12.95,.394],
        ["Strait of Georgia","HW",51,1,1,7,4.58,71,4.64,.179],
        ["Barkley Canyon","HW",288,285,12,6,.69,92,1.06,.197],
    ]
    columns=["site","label","windows","recordings","site_days","full_flags","full_rate_pct","split_flags","split_rate_pct","contribution_pp"]
    return _table("Table S5",5,columns,values,reference,{"full_rate_pct":2,"split_rate_pct":2,"contribution_pp":3},
        ["data/two_transfers_binary.csv","data/split_comparisons.csv","data/acoustic_windows.csv"],
        ["Full and split denominators are respectively 3 times and 30 times the window count. Contributions use the test group's total non-target count."])


def _table_s6(data):
    rows=list(level_groups(read(data/"acoustic_windows.csv").query("role=='all_SIO_annotated_negative'")))
    values=[[r["label"],r["median_db_re_fs"],r["half"],r["n"],r["full_flags"],100*r["full_rate"],r["split_flags"],100*r["split_rate"]] for r in rows]
    reference=[["AB",-71.57,"below",26,9,11.54,94,12.05],["AB",-71.57,"at_or_above",26,18,23.08,186,23.85],
               ["HW",-74.25,"below",50,8,5.33,78,5.20],["HW",-74.25,"at_or_above",50,1,.67,10,.67]]
    columns=["label","median_L10_dbfs","half","windows","full_flags","full_rate_pct","split_flags","split_rate_pct"]
    return _table("Table S6",6,columns,values,reference,{"median_L10_dbfs":2,"full_rate_pct":2,"split_rate_pct":2},
        ["data/acoustic_windows.csv"],["The printed Above row includes equality to the within-label median (at_or_above)."])


def _table_s7(data):
    win=read(data/"acoustic_windows.csv").set_index("number")
    pairs=read(data/"within_recording_pairs.csv")
    fits=binary_rows(read(data/"full_counts.csv"))
    cuts=fits.query("fold=='fold00' & role=='holdout'").set_index("seed").threshold
    values=[]
    for row in pairs.itertuples():
        w=win.loc[row.number]
        flags=[int(w[f"score_{seed}"] >= cuts.loc[seed]) for seed in SEEDS]
        values.append([f"W{row.number:03d}",row.label,flags,int(w.split_flags),w.low_decile_db,w.sweep_similarity,
            None if pd.isna(row.nearest) else f"W{int(row.nearest):03d}",row.separation_s,row.quiet_difference_db,row.rms_difference_db])
    reference=[
        ["W002","AB",[1,1,1],30,-64.56,.65,None,None,None,None],
        ["W003","AB",[0,1,1],22,-68.56,.82,None,None,None,None],
        ["W004","AB",[0,0,1],10,-70.53,.55,None,None,None,None],
        ["W005","AB",[0,0,1],11,-70.70,.79,None,None,None,None],
        ["W011","AB",[1,0,1],19,-73.50,.12,"W010",13.54,.30,-4.50],
        ["W015","AB",[1,0,1],20,-67.57,.13,"W014",89.34,1.84,6.12],
        ["W016","AB",[1,1,1],30,-70.38,.11,"W017",14.21,-.36,-4.31],
        ["W018","AB",[1,0,1],18,-67.88,.12,"W017",14.75,2.14,.73],
        ["W034","AB",[1,0,0],8,-70.93,.60,"W033",301.33,4.24,3.32],
        ["W035","AB",[0,1,0],10,-74.70,.64,"W037",375.38,-.92,-2.54],
        ["W036","AB",[0,0,1],9,-74.15,.68,"W037",224.19,-.37,1.09],
        ["W038","AB",[1,1,1],30,-70.99,.49,None,None,None,None],
        ["W039","AB",[1,1,1],28,-72.19,.11,None,None,None,None],
        ["W041","AB",[0,0,1],12,-73.03,.13,"W040",62.02,.71,3.81],
        ["W043","AB",[0,1,0],5,-76.64,.54,"W044",375.58,-.32,-5.55],
        ["W055","HW",[0,1,1],24,-75.86,.17,"W053",6.78,.59,-5.10],
        ["W059","HW",[0,1,1],13,-77.96,.09,"W060",97.65,-.66,-5.85],
        ["W067","HW",[0,0,1],8,-77.35,.17,"W066",44.82,.53,.72],
        ["W101","HW",[0,1,0],10,-73.82,.17,"W099",8.29,-1.01,1.76],
        ["W133","HW",[1,1,1],25,-74.81,.14,"W132",8.14,.16,3.85],
    ]
    columns=["window","label","binary_flags","split_flags","L10_dbfs","sweep_similarity","match","gap_s","delta_L10_db","delta_RMS_db"]
    return _table("Table S7",6,columns,values,reference,{c:2 for c in ("L10_dbfs","sweep_similarity","gap_s","delta_L10_db","delta_RMS_db")},
        ["data/within_recording_pairs.csv","data/acoustic_windows.csv","data/full_counts.csv"],
        ["flags use score >= threshold, seed order 17,29,43; split flags are out of 30; absent matches are null. Differences are flagged minus matched."])


def _table_s8(data):
    frame=binary_rows(read(data/"digital_gain.csv")).query("role=='holdout'")
    values=[]
    for gain in (-12,-6,0,6,12):
        row=[gain]
        for fold in FOLD_ORDER:
            sub=frame[(frame.fold==fold)&(frame.digital_gain_db==gain)]
            row.extend([100*sub.annotated_negative_flag_rate.mean(),100*sub.target_recall.mean()])
        values.append(row)
    reference=[[-12,19.08,77.7,7.05,75.2,22.04,73.0],[-6,12.50,71.4,4.76,68.8,17.86,69.3],
               [0,7.89,65.6,3.02,60.9,14.59,65.4],[6,5.92,59.9,2.21,54.0,11.77,61.4],[12,5.26,54.5,1.58,48.8,8.64,56.5]]
    columns=["gain_db"]+[f"{g}_{c}_pct" for g in ("Scripps","JASCO_ONC","DFO") for c in ("flags","recall")]
    return _table("Table S8",7,columns,values,reference,{c:(1 if "recall" in c else 2) for c in columns[1:]},
        ["data/digital_gain.csv"],["Full binary 1% thresholds remain fixed; resampled waveforms are scaled by 10**(gain_db/20) without clipping."])


def _table_s9(data):
    frame=binary_rows(read(data/"calibration_weights.csv"))
    values=[]
    for mode in ("natural","DFO_only","equal_collection"):
        row=[mode]
        for fold in FOLD_ORDER[:2]:
            sub=frame[(frame.fold==fold)&(frame["mode"]==mode)]
            if len(sub)!=3 or not sub.status.eq("computed").all():
                raise ValueError("Missing weighting condition for Table S9")
            row.extend([100*sub.target_annotated_negative_flag_rate.mean(),100*sub.target_target_recall.mean()])
        values.append(row)
    reference=[["natural",7.89,65.6,3.02,60.9],["DFO_only",10.31,73.3,4.63,71.5],["equal_collection",5.26,53.2,.74,25.8]]
    columns=["calibration_weighting"]+[f"{g}_{c}_pct" for g in ("Scripps","JASCO_ONC") for c in ("flags","recall")]
    return _table("Table S9",7,columns,values,reference,{c:(1 if "recall" in c else 2) for c in columns[1:]},["data/calibration_weights.csv"],
        ["natural=one vote per window; DFO_only=DFO windows only; equal_collection=equal weight per group within each label. Binary alpha=0.01."])


def _table_s10(data):
    files=read(data/"srkw_files.csv")
    pairs=read(data/"srkw_rule_pairs.csv")
    bands=read(data/"native_bands.csv")
    values=[]
    for r in files.sort_values("audio").itertuples():
        date=re.search(r"_(\d{6})_",r.audio).group(1)
        date=f"20{date[:2]}-{date[2:4]}-{date[4:6]}"
        p=pairs[pairs.block==r.block].sort_values("seed")
        b=bands[bands.recording==r.recording].sort_values("annotation_start_s")
        previous=b.annotation_end_s.cummax().shift()
        ids=(previous.isna() | (b.annotation_start_s-previous>1800)).cumsum()
        bouts=b.groupby(ids).size().tolist()
        values.append([date,int(r.windows),p.hits_1.tolist(),p.hits_5.tolist(),bouts])
    values.append(["Total",sum(x[1] for x in values),[sum(x[2][i] for x in values) for i in range(3)],
                   [sum(x[3][i] for x in values) for i in range(3)],6])
    reference=[
        ["2011-05-31",7,[1,4,2],[6,6,5],[7]],
        ["2011-06-07",61,[21,27,31],[45,50,48],[61]],
        ["2011-06-21",2,[1,2,2],[2,2,2],[2]],
        ["2011-10-07",3,[2,2,3],[3,3,3],[3]],
        ["2011-10-09",8,[3,2,2],[4,4,5],[4,4]],
        ["Total",81,[28,37,40],[60,65,63],6],
    ]
    return _table("Table S10",8,["file_start_date","windows","detections_1pct","detections_5pct","windows_per_bout_or_total_bouts"],
        values,reference,{},["data/srkw_files.csv","data/srkw_rule_pairs.csv","data/native_bands.csv"],
        ["One Cape Elizabeth Southern Resident recording per listed date. A new bout begins >30 minutes after the preceding annotation end; the Total row reports the number of bouts."])


def _table_s11(data):
    frame=read(data/"control_summary.csv")
    values=[]
    for fold in FOLD_ORDER[:2]:
        for protocol in ("full","subset"):
            for transform in ("raw","rms60","rms50"):
                selected=frame[(frame.fold==fold)&(frame.protocol==protocol)&(frame["transform"]==transform)]
                if len(selected)!=1:
                    raise ValueError("Missing Table S11 condition")
                r=selected.iloc[0]
                values.append([COLLECTIONS[fold],"Fixed" if protocol=="full" else "Subset",transform]+
                              [100*r[c] for c in ("test_AB","test_HW","observed","projected","difference","test_KW","dfo_KW")])
    reference=[
        ["Scripps","Fixed","raw",17.31,3.,7.89,None,None,43.21,90.95],
        ["Scripps","Fixed","rms60",14.74,1.,5.70,None,None,32.51,81.48],
        ["Scripps","Fixed","rms50",11.54,.67,4.39,None,None,28.40,75.31],
        ["Scripps","Subset","raw",21.47,3.67,9.76,.81,8.95,52.47,92.59],
        ["Scripps","Subset","rms60",18.91,1.33,7.35,.78,6.56,38.27,84.57],
        ["Scripps","Subset","rms50",18.59,1.33,7.24,.78,6.46,40.74,85.39],
        ["JASCO–ONC","Fixed","raw",3.66,1.28,3.02,None,None,60.08,65.02],
        ["JASCO–ONC","Fixed","rms60",2.22,.39,1.74,None,None,55.14,54.32],
        ["JASCO–ONC","Fixed","rms50",1.72,.20,1.31,None,None,47.33,46.91],
        ["JASCO–ONC","Subset","raw",5.47,3.24,4.88,1.12,3.76,75.72,74.07],
        ["JASCO–ONC","Subset","rms60",4.13,1.28,3.36,1.10,2.27,72.02,62.96],
        ["JASCO–ONC","Subset","rms50",5.06,1.18,4.02,1.31,2.72,73.25,66.05],
    ]
    columns=["collection","threshold_protocol","input_transform","AB_pct","HW_pct","observed_pct","projected_pct","excess_pp","test_SRKW_recall_pct","DFO_SRKW_recall_pct"]
    return _table("Table S11",9,columns,values,reference,{c:2 for c in columns[3:]},["data/control_summary.csv","data/control_comparisons.csv","data/control_scores.csv.gz"],
        ["This table uses the first normalization replay, not the original exported scores used by Tables 1–3. raw=Original, rms60=-60 dB re FS, rms50=-50 dB re FS. Fixed averages three fits; Subset averages both directions of three fits."])


def generate_paper_tables(data, output):
    """Write all 14 manuscript tables after checking every printed numeric cell.

    Table S1 is descriptive, so its known wording differences are disclosed
    separately. A numeric mismatch raises ValueError before any output is written.
    Returns a concise index and verification summary for the material manifest.
    """
    data,output=Path(data),Path(output)
    built={
        "table1.json":_table1(data),"table2.json":_table2(data),"table3.json":_table3(data),
        "table_s1.json":_table_s1(),"table_s2.json":_table_s2(data),"table_s3.json":_table_s3(data),
        "table_s4.json":_table_s4(data),"table_s5.json":_table_s5(data),"table_s6.json":_table_s6(data),
        "table_s7.json":_table_s7(data),"table_s8.json":_table_s8(data),"table_s9.json":_table_s9(data),
        "table_s10.json":_table_s10(data),"table_s11.json":_table_s11(data),
    }
    output.mkdir(parents=True,exist_ok=True)
    for name,body in built.items():
        (output/name).write_text(json.dumps(_clean(body),ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    return {
        "table_count":len(built),"numeric_tables_checked":13,
        "numeric_cells_checked":sum(x["validation"]["numeric_cells_checked"] for x in built.values()),
        "status":"all_numeric_table_cells_match_manuscript_display_precision",
        "implementation_notes":built["table_s1.json"]["implementation_notes"],
        "paper_tables":{x["table"]:{"file":name,"source_files":x["source_files"],"paper_source":x["paper_source"],
                       "validation":x["validation"]} for name,x in built.items()},
    }
