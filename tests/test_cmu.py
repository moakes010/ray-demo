import numpy as np
import pandas as pd
import pytest

import cmu_evtol as cmu
import cmu_synthetic


@pytest.fixture(scope="module")
def cell_csv(tmp_path_factory):
    out = tmp_path_factory.mktemp("cells")
    cmu_synthetic.write_cell("VAH01", str(out), n_cycles=6, seed=0)
    return out / "VAH01.csv"


def test_loader_finds_every_mission(cell_csv):
    found = cmu.load_missions(str(cell_csv))
    assert [m["cycle"] for m in found] == [1, 2, 3, 4, 5, 6]
    assert all(m["group"] == "baseline" for m in found)
    assert all(abs(m["landing_start"] - 875) < 10 for m in found)      # 75 s takeoff + 800 s cruise


def test_loader_handles_either_current_sign(cell_csv, tmp_path):
    df = pd.read_csv(cell_csv)
    df["I_mA"] *= -1
    flipped = tmp_path / "VAH01.csv"
    df.to_csv(flipped, index=False)
    a, b = cmu.load_missions(str(cell_csv)), cmu.load_missions(str(flipped))
    np.testing.assert_allclose(a[0]["i"], b[0]["i"])


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "VAH99.csv"
    pd.DataFrame({"time_s": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        cmu.load_missions(str(path))


def test_circuit_fit_is_tight(cell_csv):
    fit = cmu.fit_cycle(cmu.load_missions(str(cell_csv))[0], cmu.DEFAULT_CFG)
    assert fit["rmse"] < 0.02
    assert 0.005 < fit["r0"] < 0.06                                    # simulated with 0.018 ohm


def test_failed_cycles_are_reported_not_dropped(cell_csv):
    good = cmu.load_missions(str(cell_csv))[:2]
    bad = dict(good[0], v=np.full_like(good[0]["v"], np.nan), cycle=99)
    rows, skipped = cmu.rows_for(good + [bad], cmu.DEFAULT_CFG)
    assert len(rows) == 2
    assert [(cell, cycle) for cell, cycle, _ in skipped] == [("VAH01", 99)]


def test_held_out_predictions_cover_every_row():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f: rng.normal(size=120) for f in cmu.FEATURES})
    df["cell"] = np.repeat([f"c{k}" for k in range(6)], 20)
    df["physics"] = 3.0 + 0.1 * df["r0"]
    df["v_min_landing"] = df["physics"] + 0.05
    pred = cmu.leave_cells_out_predictions(df, n_iter=1)
    assert all(np.isfinite(p).all() for p in pred.values())
