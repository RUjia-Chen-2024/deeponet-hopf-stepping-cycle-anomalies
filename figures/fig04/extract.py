"""Extract the identifier-free display sample and verify stage summaries."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("HOPF_STUDY_ROOT", HERE.parents[1]/"FOG_final_fit2s"))
STAGES = ["normal", "pre", "abnormal"]
STATS = ["beta0", "r0", "ru", "d", "inner", "freq", "sigma"]


def figure_inputs():
    source = ROOT
    results = Path("mechanisms/results")
    names = sorted((source / results / "records").glob("*/stages.csv"))
    assert len(names) == 21
    origins = pd.concat([pd.read_csv(path) for path in names], ignore_index=True)
    support = pd.read_csv(source / results / "stage_support.csv")
    saved_means = pd.read_csv(source / results / "stage_means.csv").set_index("stage").loc[STAGES]
    contrasts = pd.read_csv(source / results / "pre_minus_normal.csv").set_index("metric")
    assert len(origins) == 13580 and origins.participant.nunique() == 7
    assert not origins.duplicated(["record", "origin_time"]).any()
    np.testing.assert_array_equal(origins.groupby("stage").size().loc[STAGES], [4622, 3359, 5599])
    complete = origins.groupby("record").stage.nunique()
    retained = complete.index[complete.eq(3)]
    assert set(retained) == set(support.loc[support.all_three_stages, "record"])
    origins = origins[origins.record.isin(retained)]
    assert origins.participant.nunique() == 6 and origins.record.nunique() == 20
    np.testing.assert_array_equal(origins.groupby("stage").size().loc[STAGES], [4622, 3257, 5071])
    np.testing.assert_allclose(origins.ru, np.sqrt(-origins.beta0), atol=1e-6)
    np.testing.assert_allclose(origins.d, origins.r0-origins.ru, atol=1e-6)
    np.testing.assert_array_equal(origins.inner, origins.r0 < origins.ru)

    records = origins.groupby(["participant", "record", "stage"])[STATS].mean()
    participants = records.groupby(["participant", "stage"]).mean()
    means = participants.groupby("stage").mean().loc[STAGES]
    np.testing.assert_allclose(means.to_numpy(float), saved_means[STATS].to_numpy(float), atol=1e-12)
    np.testing.assert_allclose((means.loc["pre"]-means.loc["normal"]).to_numpy(float),
                               contrasts.loc[STATS, "estimate"].to_numpy(float), atol=1e-12)
    return origins, means, contrasts


def display_sample(origins):
    rng = np.random.default_rng(2026)
    points = []
    for _, participant in origins.groupby("participant", sort=True):
        names = sorted(participant.record.unique())
        minimum, remainder = divmod(10, len(names))
        quotas = {record: minimum + int(i < remainder) for i, record in enumerate(rng.permutation(names))}
        assert sum(quotas.values()) == 10
        for record in names:
            same_record = participant[participant.record.eq(record)]
            for index, stage in enumerate(STAGES):
                ordered = same_record[same_record.stage.eq(stage)].sort_values("origin_time")
                assert len(ordered) >= quotas[record]
                strata = np.array_split(np.arange(len(ordered)), quotas[record])
                chosen = ordered.iloc[[rng.choice(group) for group in strata]]
                points.append(chosen.assign(stage_index=index))
    sample = pd.concat(points, ignore_index=True)
    assert len(sample) == 180 and not sample.duplicated(["record", "origin_time"]).any()
    assert sample.groupby(["participant", "stage"]).size().eq(10).all()
    assert sample.groupby("stage").size().eq(60).all()
    xy = sample[["beta0", "r0", "stage_index"]].to_numpy()
    return xy[rng.permutation(len(xy))]



if __name__ == "__main__":
    private = Path(os.environ["HOPF_PRIVATE_PLOT_DIR"])
    private.mkdir(parents=True, exist_ok=True)
    origins, means, contrasts = figure_inputs()
    pd.DataFrame(display_sample(origins),columns=["beta0","r0","stage_index"]).to_csv(private/"fig04_sample.csv",index=False)
    means.to_csv(private/"fig04_stage_means.csv")
    contrasts.to_csv(private/"fig04_pre_minus_normal.csv")
