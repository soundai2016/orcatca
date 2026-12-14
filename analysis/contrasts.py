"""Compute label contributions, threshold tradeoffs, paired windows and playback samples."""

import numpy as np
import pandas as pd
from common import BINARY, read, write
from pair_audit import ordered


def summarize(src):
    d = read(src / "split_comparisons.csv")
    points = []
    for (fold, method, alpha), g in d.groupby(["fold", "method", "alpha"]):
        assert len(g) == 30
        p = (g.test_AB_n / g.test_negative).mean()
        ab = (g.test_AB_fpr - g.check_AB_fpr).mean()
        hw = (g.test_HW_fpr - g.check_HW_fpr).mean()
        assert ab > 0 and hw > 0
        delta = p * ab + (1 - p) * hw
        assert np.isclose(delta, g.difference.mean())
        points.append(
            dict(
                fold=fold,
                method=method,
                alpha=alpha,
                AB_weight=p,
                AB_change=ab,
                HW_change=hw,
                AB_term=p * ab,
                HW_term=(1 - p) * hw,
                AB_share=p * ab / delta,
                AB_share_equal=ab / (ab + hw),
                AB_weight_at_equal_contribution=hw / (ab + hw),
                above_maximum=(g.over_max > 0).sum(),
                observed_minus_maximum=g.over_max.mean(),
            )
        )
    shares = pd.DataFrame(points)
    test = shares[(shares.fold == "fold02") & (shares.alpha == 0.05)]
    assert len(test) == 4 and (test.AB_share > 0.5).all() and (test.AB_share_equal < 0.5).all()
    write(shares, src / "label_contributions.csv")
    s = read(src / "acoustic_windows.csv")
    a = s[s.role.eq("all_SIO_annotated_negative")]
    rows = []
    for r in a[a.full_seeds > 0].itertuples():
        c = a[
            (a.raw_class == r.raw_class) & (a.recording == r.recording) & a.full_seeds.eq(0)
        ].copy()
        c["dt"] = abs(c.start_s - r.start_s)
        c = c[c.dt >= 5].sort_values(["dt", "number"])
        row = dict(
            number=r.number,
            label=r.raw_class,
            recording=r.recording,
            full_seeds=int(r.full_seeds),
            eligible=len(c),
        )
        if len(c):
            u = c.iloc[0]
            row.update(
                nearest=u.number,
                separation_s=u["dt"],
                quiet_difference_db=r.low_decile_db - u.low_decile_db,
                rms_difference_db=r.inband_rms_db - u.inband_rms_db,
            )
        rows.append(row)
    pair = pd.DataFrame(rows)
    assert len(pair) == 20 and (pair.eligible > 0).sum() == 14
    assert set(pair[(pair.eligible > 0) & pair.full_seeds.eq(3)].number) == {16, 133}
    matched = pair[pair.eligible.gt(0)]
    assert matched.recording.nunique() == 8 and matched.nearest.nunique() == 12
    assert (matched.rms_difference_db > 0).sum() == 8
    assert np.allclose(
        [matched.quiet_difference_db.median(), matched.rms_difference_db.median()],
        [0.227738, 0.726248],
        atol=1e-5,
    )
    write(pair, src / "within_recording_pairs.csv")
    linking = read(src / "pair_audit.csv")
    assert set(s.audit_id) == set(linking.audit_id)
    assert (
        linking.sort_values("draw").query("draw>0").audit_id.tolist() == ordered(s.audit_id)[:12]
    )
    assert linking.paired_audio_matches.all() and linking.paired_plot_matches.all()
    assert (linking.similarity > linking.next_best).all()
    z = s.merge(linking, on=["number", "audit_id"], validate="1:1")
    assert len(z) == 201
    assert (linking.similarity > 0.999999).all()
    z["reference_example"] = z.number.isin([1, 2, 16, 17, 132, 133, 155, 159, 173, 184, 191, 194])
    v = z[z.reference_example | z.draw.gt(0)].sort_values("number").copy()
    v["window"] = v.number.map("W{:03d}".format)
    assert len(v) == 24 and v.raw_class.value_counts().to_dict() == {"AB": 9, "HW": 11, "KW": 4}
    assert v[v.full_seeds.gt(0)].number.tolist() == [2, 16, 41, 133]
    assert v[v.ecotype.eq("SRKW")].number.tolist() == [184, 191, 194]
    cols = [
        "number",
        "window",
        "audit_id",
        "id",
        "raw_class",
        "ecotype",
        "provider",
        "reference_example",
        "draw",
        "full_seeds",
        "split_flags",
        "audio_sha256",
    ]
    write(v[cols], src / "playback_set.csv")
    full = read(src / "full_counts.csv")
    pop = read(src / "population_counts.csv")

    def primary(t):
        return t[t.role.eq("holdout") & t.method.eq(BINARY)]

    keys = ["fold", "seed", "alpha"]
    counts = ["target_windows", "detected_target_windows"]
    ref = primary(full).set_index(keys)[counts].sort_index()
    grouped = primary(pop).groupby(keys)[counts].sum()
    pd.testing.assert_frame_equal(grouped, ref)
    t = primary(pop)[keys + ["held_collection", "ecotype"] + counts].join(
        ref.add_prefix("all_"), on=keys
    )
    t["annotated_share"] = t.target_windows / t.all_target_windows
    t["detected_share"] = t.detected_target_windows / t.all_detected_target_windows
    np.testing.assert_allclose(t.groupby(keys)[["annotated_share", "detected_share"]].sum(), 1)
    write(t, src / "population_representation.csv")
    cols = ["fold", "seed", "alpha"]
    filters = full.role.eq("holdout")
    v = full[filters & full.method.eq("natural_subtype_mixstyle")].set_index(cols)
    w = full[filters & full.method.eq(BINARY)].set_index(cols)
    paired = (
        v[["annotated_negative_flag_rate", "target_recall"]]
        - w[["annotated_negative_flag_rate", "target_recall"]]
    ).reset_index()
    write(paired, src / "paired_objectives.csv")
    original = read(src / "paired_heldout_intervals.csv")
    for r in original.itertuples():
        m = paired[(paired.fold == r.fold) & (paired.alpha == float(r.rule.split("_")[1]))].mean(
            numeric_only=True
        )
        assert np.allclose(
            [m.annotated_negative_flag_rate, m.target_recall], [r.delta_fpr, r.delta_recall]
        )
