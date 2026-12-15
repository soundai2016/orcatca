"""Numerical and input checks for the frozen paper material.

The replay and summary equations are preserved from the recorded analysis.
No training checkpoints, HTML, Git history or removed verification entrypoint
are needed to validate the distributed score tables and measured spectra.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from common import BINARY, SEEDS, binary_rows, read

PAPER_REVISION = "8760ad338b85bc2e7096a5731b88cccba9ce6fb0"
PAPER_REPOSITORY = "https://github.com/soundai2016/orcatca"
PAPER_INPUT_SHA256 = {
    "analysis/common.py": "f07e8441b96024d4c69ee261061767c46e8496693a0d9ceee2ea2a6612d442ac",
    "analysis/comparisons.py": "5164c2b335bce2a978c3a1465e571ff9fb1d9ba5aa7ab19fbba90596ac7f955d",
    "analysis/contrasts.py": "238a05ac08f3913f3d78afe3da924d55592a826d45ec8cb7c7ae2af90f4cce06",
    "analysis/pair_audit.py": "91d4ef74384f1d3caca97f22583c8027eaa2ce3788400a9219cc961c8e11704f",
    # Presentation revision only; frozen data and numerical-code hashes stay unchanged.
    "analysis/panels.py": "be2bd91ee97be0b7ffde43bda41c1f7823b263ca7d28ca3a1b8c34e70b6e21a1",
    "analysis/report.py": "e0c26e23bc11856578030a0c3a2d5fbd6ea0e46474b9859fd4277837e73df7e5",
    "data/JVO_intervals.csv": "9171de33681471142a8703045c99253870ee1c9199c1408ae70ede1f492f2489",
    "data/Scripps_all_decisions.csv": "d232e9ab6e5b54be632588a73552a33ed346d4fadae331cc837de092d87a9fb7",
    "data/acoustic_sensitivity.csv": "edadd933a559b42a86a9b957f6730f6811db7c1abba7bec6c48c63f4bde4c2dc",
    "data/acoustic_windows.csv": "30c0508f5340628ed7cd4911806663505e3fa4732d0b4ca358247ea270a2e77d",
    "data/alternate_splits.csv": "ea0d06180bea6cc7dcacd3702419c73b5854edbb14491c685f89175c7e7d01dd",
    "data/band_summary.csv": "0da5b1cf209f5a5a4a10523a6680668093d5b1e04e6402382cbbaa07da676583",
    "data/binary_thresholds.csv": "a095bc0d9dfb10b4aa20aee02c07feca92e7e106381b569cb3820636397acbb3",
    "data/bout_counts.csv": "713e60650340ed1f5aa0a7b97459fb2e8d9c403384b2044dc1b64a07ef348eee",
    "data/calibration_auc.csv": "39e82cab842ea93747c8a70c2c9738f6b8b23de10a8ccc34f19fd118e144691d",
    "data/calibration_membership.csv.gz": "17a70212886a0906ba489b7aea1d2aee9edaff3200589c6ccc7a9f055cf3618c",
    "data/calibration_weights.csv": "f368581853c9e0c0d8b3c96b3b1d7ff780a33e6b3aea9252f23420c7fe93c54e",
    "data/check_blocks.csv": "2794b7f7a1337e3c5b2f17346929acadd7647f0585bffd8df5f01deea773e269",
    "data/control_comparisons.csv": "06107149edeae306e23709b7bb87cab53aeb20172d3579c2f277138d2450717c",
    "data/control_fidelity.csv": "fe357a0d42be54c0b664025a82a78bac6a93f6f99bafe7ecf0213c7c86716af1",
    "data/control_mismatches.csv": "809db7647739bfc0fff96e9d0bb7b2788af5fb3fefda470dc6eaa7996a889fd1",
    "data/control_models.csv": "e95874d0419977198eaa73ab80fbc0b4c75d5f39fe4c09e16daac8927f1f0403",
    "data/control_repeat.npz": "458702db822ce77a54d1905c9c1b715e18ae291b95b4feeaead5dc03fe52c378",
    "data/control_repeat_audit.csv": "ac0cb74df5e6d319bcad3520fc3d1ea251aead89c2ef0aa27490cceee5528812",
    "data/control_scores.csv.gz": "a94485f5901d5453de3ea777571d7f28e2d87fb034a5b25089bb853cbcedbff1",
    "data/control_srkw_files.csv": "21c16f487ead3883126e960c8085dab53358c522f8ba22c6b43792753ec1c21d",
    "data/control_summary.csv": "ccc32617cdd622f3081d6198a55bcfef9523a7debe1c843d1308f4dbdad840ed",
    "data/control_switches.csv": "03f3233c147524b53d022d90b0029121a851c87b3cd782d0ef4ebccc1e365803",
    "data/control_windows.csv.gz": "0153d69bb6c1a467a30860e2ec9a16645c725bc54689c77196b307ab33864cbd",
    "data/day_deletions.csv.gz": "f9f83c1815a287755a502f5a826d4b5d8dbfe34fad221f168829e7225f0060f3",
    "data/day_inventory.csv": "7f1f77ad5fabda9956bac720ba4928a0a5eb6ca36f788635596ffacf66346eac",
    "data/day_pairs.csv.gz": "3d0885c14d7d4ab6eeb41ea559b715d686d3d22e7fb8f1ff52e0d71011c8a97b",
    "data/day_summary.csv": "c69e1f4f7704771fc853a08f9210cc61d335dc66b3c34a6a14bcd8660a058f6c",
    "data/delete_one_block.csv": "67bbab35c9522a6c6d8cdd67e542c3e667a4310c9fd710b83f80e182356bb7f3",
    "data/digital_gain.csv": "a5229555acb77ec1e62776d227081a4b8aa4097cd6720eb375acf2813610709d",
    "data/exclusions.csv": "5687551c159b64f762f699a63e3a120ffe1846688e457cf96c33a790c6f59d17",
    "data/fit_index.csv": "44aaad7cf06e5b98978ad54ca679036966a7a73767db81b93d7e709323b4258f",
    "data/full_counts.csv": "0111d1e223dc1c46dc8ef8a653d920aabfb0ddc1d283166f8066ae65c918eb5c",
    "data/gap_bounds.csv": "889fd8b6bc60651aa2acb031912ddcc9659f1156a73913fba554a13aab641349",
    "data/gap_support.csv": "21a81576cd884b571c82d823adf4500a7d230e43b506a259e4aeb2aa07d6996a",
    "data/inspection_notes.csv": "1bba783eccd34a3ad795a1d2fbf9c2780a1f2c38cf0c534eb5c15ec47b600146",
    "data/label_contributions.csv": "a57d4bc78bc15c407b33bd3007f7916e2603328d40fd508a78688a1d7cd68093",
    "data/native_bands.csv": "fc38ae68de9153bc065f8beba71cc867529edd6b0c399beedf6d719cccf7a5e5",
    "data/omission_sensitivity.csv": "fe86a21c68b90179fed8bcf27b049f4e05538081966d10189e08eedd8c146153",
    "data/pair_audit.csv": "219bb060ad64cdc8e15a649361bb62b2c1a12ac0aae6073c64319ab0865d9b75",
    "data/paired_heldout_intervals.csv": "586664f1029383860f4b2668c16e0d51b430742909aa77204184302eec0a2a36",
    "data/paired_objectives.csv": "05dd569b50b38b119bd8004954a16fcba363a8387695a63773a38bbd50cc4610",
    "data/pattern_sensitivity.csv": "fd23316b068962d70a22e200aa6197572149f4f04efffaef5503b7589b7fbc7e",
    "data/playback_set.csv": "499929cfdcfba6ca9803886ec590432b26145df6f8b1fe054c0b1b230f4f3240",
    "data/population_counts.csv": "31ca194ee814c044def0083c79709383125c435ec24b715d9ecbd57d99f97006",
    "data/population_representation.csv": "b65584bb76de838255d15937a0786886ed4367150d15341057035c527441a78e",
    "data/population_standardization.csv": "6bad6d6af0ccbebe9e68a5cf0c29eb6fc1418a5c3bbbf428f4b15ae51f9f6ccc",
    "data/recall_by_call_type.csv": "d5c749c2fa3ef5d73ac3d93787cd9e343f52cd2a0451edd30fb4dcc2db6097bc",
    "data/recording_rates.csv": "032c231412424975b42f2aa6d5c02f84ebe901d94bf31e5c7a5bb52f6b73da3f",
    "data/site_contributions.csv": "baf1a2ffec5a84953b08bf83af590ac5a32259755dee3a662d849ef0ff3a7cdd",
    "data/split_comparisons.csv": "24ab83091db07eda0431418c16c7d3f1b686a1aab3cd8a2f9468a94754f33fd8",
    "data/split_summary.csv": "52335bcf13b0dc4e68016665c8cc69b522202610c157c684289ff61501388380",
    "data/srkw_files.csv": "3011265d66c99246e7ac86a2b9adafb9edc9da4914ab04c792482ed1ee2d6b82",
    "data/srkw_rule_pairs.csv": "cf1f3cb47d9298d813b16eac2b74056d3546ba0b85f1bdc7260522e21ef4c555",
    "data/transfer_bootstrap_audit.json": "2a0e59265456a16120c910ccd555094cf22444ef3655faba0ef42f49298bcb6c",
    "data/transfer_scores.csv": "f4fc61ae101fe71d1c7bbf1a308645a8065c4cb9383739cd7fc350e0ebb53502",
    "data/two_transfers_binary.csv": "5f2ad58a470f0c2069cb1cc06232e3e4374d63df1c5ad62de2b742c6ea35f1da",
    "data/window_flow.csv": "619e564f55c9940e85c7415b9cce3dc0e98445cb66c985da78904fde0a3de5a2",
    "data/within_recording_pairs.csv": "bd0f97ddde948a277ff9253f3345b083eb88a9f20f3c94001b49981c40f743b2",
    "measured/001.npy": "bc3e76dc91c1fd22ef0f8c778d63ba1f73e38b492adfa814c62125bec5ce198e",
    "measured/002.npy": "50c6fe6028a34ae841e8b564b309ac92c875f0b2723d90ba0e3a1cc325a8d0e9",
    "measured/016.npy": "5a85e1c43a5b2ec8287d7c49916a0a454ae4b7fcc3066d83a940ee3b7b9db03e",
    "measured/017.npy": "55e7cbbb5c6588cc78e7b1dab743271af362bd4936527bc76b305b85dcb273f1",
    "measured/132.npy": "6e6dcf1c19fc329375b65a5a75f0f18bc78fad5f00b44445b9b6b06856d906a0",
    "measured/133.npy": "06dbb53fd109a3009dfcad978e4e4f364b7e54482173efc743208a773c1e8abc",
    "measured/155.npy": "e9d38d7e27458a44291f0c16bda5d66ea802ebeac8e6e63aee531c9a5034ab57",
    "measured/159.npy": "7c1f2c949e9e4622235776597cc87750c7801588208624383787f2dd25c969c3",
    "measured/173.npy": "a63587cbf0d2f786c08f226853747fb37f0ad4b555dafa8ec0939975fad16708",
    "measured/184.npy": "e52d7757a7e6325a8cad8a496c9f5ead6024bcbf8172a46599b0d66f682a00c8",
    "measured/191.npy": "82e3f97ee417ea70fb54726c3f2a483f108184179072ee61505f0868c215745e",
    "measured/194.npy": "f03ebbfa7b2162d399c1d77bc7642bdd291a26e7afeae32a7c0397ba05eb0790"
}

DERIVED_TABLES = (
    "day_summary", "srkw_rule_pairs", "control_summary",
    "control_fidelity", "control_repeat_audit", "control_mismatches",
    "control_switches", "control_srkw_files", "control_comparisons",
    "recording_rates", "bout_counts", "band_summary", "gap_bounds",
    "split_summary", "site_contributions", "population_standardization",
    "acoustic_sensitivity", "label_contributions", "population_representation",
    "within_recording_pairs", "paired_objectives", "playback_set",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_inputs(root, *, include_code=True):
    """Reject input drift from the paper snapshot before publishing material."""
    checked = {}
    for relative, expected in PAPER_INPUT_SHA256.items():
        if relative.startswith("analysis/") and not include_code:
            continue
        path = Path(root) / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe paper input: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(
                f"Paper input differs from recorded revision {PAPER_REVISION}: "
                f"{relative}. Restore the recorded input before making paper material."
            )
        checked[relative] = actual
    return checked


def compare_derived(reference, regenerated):
    """Check recalculated tables against the distributed full-precision tables."""
    for name in DERIVED_TABLES:
        pd.testing.assert_frame_equal(
            read(Path(reference) / f"{name}.csv"),
            read(Path(regenerated) / f"{name}.csv"),
            check_exact=False, rtol=1e-10, atol=1e-13,
        )
    pd.testing.assert_frame_equal(
        read(Path(reference) / "day_pairs.csv.gz"),
        read(Path(regenerated) / "day_pairs.csv.gz"),
    )
    return {
        "tables_checked": [f"{name}.csv" for name in DERIVED_TABLES] + ["day_pairs.csv.gz"],
        "relative_tolerance": 1e-10,
        "absolute_tolerance": 1e-13,
    }


def replay(folder):
    """Recompute decisions from one score per window and fit, including equality."""
    scores = read(folder / "transfer_scores.csv")
    ref = read(folder / "two_transfers_binary.csv").set_index(["fold", "id"])
    split = read(folder / "split_comparisons.csv")
    whole = read(folder / "full_counts.csv")
    whole = whole[whole.role.eq("holdout") & whole.fold.isin(ref.index.levels[0])]
    assert len(scores) == 17040 and len(split) == 480 and len(whole) == 48
    assert ref.index.is_unique and len(ref) == 1420
    assert not scores.duplicated(["fold", "method", "seed", "id"]).any()
    assert split.check_threshold.eq(split.test_threshold).all()
    assert not split.duplicated(["fold", "method", "seed", "alpha", "repeat", "side"]).any()
    assert not whole.duplicated(["fold", "method", "seed", "alpha"]).any()
    assert scores.score.between(0, 1).all()
    total = 0
    for (fold, method, seed), sub in scores.groupby(["fold", "method", "seed"]):
        orig = ref.loc[fold].sort_index()
        sub = sub.set_index("id").sort_index()
        pd.testing.assert_series_equal(sub.raw_class, orig.raw_class)
        if method == BINARY:
            np.testing.assert_array_equal(sub.score, orig["score_" + str(seed)])
        for table, split_run in ((split, True), (whole, False)):
            rows = table[(table.fold == fold) & (table.seed == seed) & (table.method == method)]
            assert len(rows) == (20 if split_run else 2) and set(rows.alpha) == {0.01, 0.05}
            cut = rows.test_threshold if split_run else rows.threshold
            flags = sub.score.to_numpy()[:, None] >= cut.to_numpy()[None, :]
            np.testing.assert_array_equal(
                flags.sum(0), rows.test_fp if split_run else rows.flagged_negative_windows
            )
            for label in ("HW", "AB"):
                eligible = sub.raw_class.eq(label).to_numpy()
                field = "test_" + label + "_fp" if split_run else label + "_flagged"
                denom = "test_" + label + "_n" if split_run else label + "_windows"
                assert rows[denom].eq(eligible.sum()).all()
                np.testing.assert_array_equal(flags[eligible].sum(0), rows[field])
            total += flags.size
    assert total == 374880
    print(f"Replayed {total:,} decisions across 480 split and 48 full settings.")
    primary = binary_rows(split)
    assert len(primary) == 60 and (primary.difference > 0).all()
    audit = read(folder / "pair_audit.csv")
    source = read(folder / "acoustic_windows.csv")
    assert len(audit) == len(source) == 201 and audit.number.is_unique
    pd.testing.assert_series_equal(
        audit.set_index("number").audit_id.sort_index(),
        source.set_index("number").audit_id.sort_index(),
    )
    assert (audit.similarity > audit.next_best).all() and audit.similarity.min() > 0.999999
    assert audit.paired_audio_matches.all() and audit.paired_plot_matches.all()


def summarize(folder):
    def table(name):
        return read(folder / (name + ".csv"))

    fits = table("fit_index")
    assert len(fits) == 36 and fits.epochs.sum() == 903
    calls = table("recall_by_call_type")
    assert len(calls) == 216 and calls.call_type.eq("Unspecified").all()
    blocks = table("check_blocks")
    cal = read(folder / "calibration_membership.csv.gz")
    assert cal.groupby("fold").size().tolist() == [16938, 1560, 16836]
    assert cal.groupby(["fold", "recording"]).block.nunique().max() == 1
    assert cal.query("fold=='fold01' & raw_class=='HW'").block.nunique() == 2
    for f in ("fold00", "fold02"):
        member = cal[cal.fold == f].groupby(["block", "raw_class"]).size().unstack(fill_value=0)
        for k in range(5):
            rows = blocks[(blocks.fold == f) & (blocks.repeat == k)].set_index("block").sort_index()
            assert rows.index.equals(member.index)
            np.testing.assert_array_equal(rows[["AB", "HW", "KW"]], member[["AB", "HW", "KW"]])
    assert not blocks.duplicated(["fold", "repeat", "block"]).any()
    counts = blocks.groupby(["fold", "repeat", "side"])[["AB", "HW", "KW"]].sum()
    d = table("split_comparisons")
    for x in d.itertuples():
        w = counts.loc[x.fold, x.repeat, x.side]
        assert (w.AB, w.HW, w.KW) == (x.check_AB_n, x.check_HW_n, x.check_positive)
    check_ab = d.check_AB_fp / d.check_AB_n
    check_hw = d.check_HW_fp / d.check_HW_n
    weights = d.test_AB_n / d.test_negative
    estimated = weights * check_ab + (1 - weights) * check_hw
    observed = (d.test_AB_fp + d.test_HW_fp) / d.test_negative
    np.testing.assert_allclose(d.projected, estimated)
    np.testing.assert_allclose(d.difference, observed - estimated)
    results = (
        binary_rows(d).groupby(["fold", "seed"])[["projected", "test_fpr", "difference"]].mean()
    )
    print("Split analysis, percentages and difference in percentage points")
    print((results.groupby("fold").mean().rename(columns={"test_fpr": "observed"}) * 100).round(4))
    thresholds = binary_rows(table("binary_thresholds"))
    bound = thresholds[thresholds.binding_label]
    assert len(bound) == 69 and bound.subtype.eq("AB").all()
    raw = table("Scripps_all_decisions")
    assert len(raw) == 24 * 152 and (raw.flagged == (raw.score >= raw.threshold)).all()
    notes = table("inspection_notes")
    x = table("acoustic_windows")
    main = x.iloc[:152].set_index("id")
    assert set(main[main.all_full_flags > 0].number) == set(notes.number)
    assert len(notes) == 53 and x.audit_id.is_unique
    np.testing.assert_equal(
        raw.groupby("id").flagged.sum().loc[main.index].values, main.all_full_flags.values
    )
    full = binary_rows(table("full_counts"))
    split = binary_rows(d)
    omitted = table("omission_sensitivity")
    for fold, score in table("two_transfers_binary").groupby("fold"):
        check = split[split.fold == fold]
        effect = score.split_flags / 30 - score.raw_class.map(
            {label: check["check_" + label + "_fpr"].mean() for label in ["AB", "HW"]}
        )
        ordered = np.sort(effect.to_numpy())[::-1]
        for row in omitted[omitted.fold == fold].itertuples():
            assert np.isclose(ordered[row.omitted :].mean(), row.difference)
        for seed in SEEDS:
            column = "score_" + str(seed)
            z = full[(full.fold == fold) & (full.seed == seed) & (full.role == "holdout")].iloc[0]
            assert (score[column] >= z.threshold).sum() == z.flagged_negative_windows
