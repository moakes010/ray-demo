# UAV battery endurance on Ray

[![CI](https://github.com/moakes010/battery-ray-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/moakes010/battery-ray-demo/actions/workflows/ci.yml)

A small, self-contained example of **Ray** (with sklearn and Optuna) on an autonomy
problem: *how much flight time does this multirotor have left?*

The physics is a three-line ODE: an equivalent-circuit battery model driven by a flight
power profile. That keeps the problem easy to follow, so the focus stays on how Ray
distributes each stage.

> **Status:** the pipeline logic has been run end to end serially. The Ray entry points
> have not yet been run on a real Ray cluster. See [Status](#status).

There are two parts:

- **`demo.py`**: a synthetic multirotor fleet. Everything is simulated, so the answer is known.
- **`demo_cmu.py`**: the same physics / ML / hybrid comparison on the **real Carnegie Mellon
  eVTOL battery dataset** (see below). The synthetic part sets up the method; this part shows
  it holding (or not) on measured cells.

## Run it

```bash
pip install -r requirements.txt
python check_core.py        # serial sanity check, no Ray or Optuna (~30 s)
python demo.py --smoke      # tiny Ray run to confirm the setup (~1 min)
python demo.py              # full demo: 4,000 flights, 300 Tune trials, 1,000 stress flights
```

Outputs `demo_results.png` (six panels) and `demo_results.json` in the current directory.
Keep the Ray dashboard open while it runs; the address is printed at startup.

On a cluster (for example, KubeRay on Kubernetes):

```bash
python demo.py --address auto --storage /shared/ray_results
```

`ray.init` ships this folder to the workers via `runtime_env={"working_dir": ...}`.
The cluster image needs the packages in `requirements.txt`. Multi-node Tune runs
need a `--storage` path every node can reach.

## The model

```
dSOC/dt = -I / (3600 Q)
dVk/dt  = -Vk / tau_k + I / C_k            k = 1, 2  (RC pairs)
V       = OCV(SOC) - I R0 - V1 - V2
```

Motors demand power, so current solves `R0 I^2 - E I + P = 0` each step: as voltage
sags, current rises. Resistance grows in the cold and with cycle age; capacity shrinks.
Each simulated pack also has manufacturing spread. Flights end at a loaded-voltage cutoff,
which gives every log a ground-truth "time to cutoff."

## The five stages, and the Ray pattern each one shows

| Stage | What it does | Ray pattern |
|---|---|---|
| 1. Fleet simulation | Flies 4,000 missions across five conditions (nominal, cold, heavy payload, aged pack, worst case) | `@ray.remote` tasks, batched 25 flights per task; results **stay in the object store** (`ray.wait(fetch_local=False)`) |
| 2. Model identification | Fits the circuit parameters to flight logs. The model structure (one or two RC pairs) is itself a search choice | **Ray Tune + `OptunaSearch`** with a define-by-run space; **ASHA** scores each trial on blocks of flights and stops weak ones early; `tune.with_parameters` puts the logs in the object store once |
| 3. Features | Builds remaining-time snapshots from every flight | Tasks receive **ObjectRefs from stage 1 directly**; data moves worker to worker, never through the driver. The identified model is shared once with `ray.put` |
| 4. Predictors | Tunes gradient-boosting models (pure ML and physics-plus-ML hybrid) | sklearn `RandomizedSearchCV` unchanged, run on **Ray's joblib backend** (`register_ray()` then `parallel_backend("ray")`) |
| 5. Stress test | Flies 1,000 fresh missions per condition and scores every predictor | Embarrassingly parallel Monte Carlo tasks |

Each stage times a small serial run of the same function and extrapolates, so the
chart shows serial-versus-Ray wall-clock per stage.

## Real data: the CMU eVTOL battery dataset

**Paper:** A. Bills, S. Sripad, L. Fredericks, M. Guttenberg, D. Charles, E. Frank,
V. Viswanathan, "A battery dataset for electric vertical takeoff and landing aircraft,"
*Scientific Data* 10, 344 (2023). https://doi.org/10.1038/s41597-023-02180-5

**Data:** CMU KiltHub, https://doi.org/10.1184/R1/14226830 (CC-BY-4.0)

22 Sony-Murata VTC6 18650 cells (3.0 Ah) cycled through an eVTOL mission (takeoff 54 W for
75 s, cruise 16 W for 800 s, landing 54 W for 105 s, then rest and a CC-CV recharge), with
reference performance tests every 50 cycles; about 21,000 cycles in all. Three cells run the
baseline, and each of the rest changes one factor: cruise length, discharge power, charge
current, end-of-charge voltage, or thermal-chamber temperature.

The same group has a follow-on paper applying large-scale distributed Bayesian analysis to
this data: "Massively Distributed Bayesian Analysis of Electric Aircraft Battery Degradation,"
*ACS Energy Letters* (2023), https://doi.org/10.1021/acsenergylett.3c01216.

### How it maps onto the synthetic demo

| Synthetic demo | CMU data |
|---|---|
| 6S pack, multirotor mission profile | Single VTC6 cell, the paper's takeoff/cruise/landing profile |
| Scenarios: cold, heavy, aged, worst | The paper's one-factor-at-a-time test matrix, plus natural aging over cycles |
| Question: time remaining to cutoff | Question: **minimum voltage during landing**, predicted at end of cruise |
| Circuit fit tuned by Ray Tune + Optuna | Same, but scored on how well the *physics* predicts landing voltage |
| Physics / ML / hybrid | Same three, with **leave-cells-out** cross-validation |

Landing is the high-power phase drawn from a depleted cell, so its voltage sag is the safety
margin that matters most.

### Run it

Download the cell CSVs (`VAH01.csv`, `VAH02.csv`, ...) from KiltHub into one folder, then:

```bash
python demo_cmu.py --data path/to/evtol_data --smoke    # every 5th cycle, quick check
python demo_cmu.py --data path/to/evtol_data            # all ~21,000 cycles
```

To dry-run before downloading, generate synthetic cells in the dataset's exact CSV schema:

```bash
python cmu_synthetic.py --out synthetic_cmu --cycles 300
python demo_cmu.py --data synthetic_cmu --smoke
```

Outputs `cmu_results.png`, `cmu_results.json`, and `cmu_cycle_table.csv` (one row per cycle:
fitted parameters, features, truth, and each model's held-out prediction).

On a multi-node cluster, put the data folder on storage every node can read; the tasks open
the CSVs by path.

### The Ray stages

| Stage | Ray pattern |
|---|---|
| 1. Load | One task per cell CSV; parsed missions stay in the object store |
| 2. Tune the circuit fit | Ray Tune + OptunaSearch over structure (1 or 2 RC pairs), time constants, OCV resolution and smoothing. ASHA scores each config on blocks of cells and stops weak ones |
| 3. Fit every cycle | ~21,000 small fits, chunked into tasks that read each cell's missions from the object store |
| 4. Models | Nested leave-cells-out search on Ray's joblib backend |

Each per-cycle fit uses **variable projection**: Optuna searches the nonlinear parameters
(time constants, OCV knot count, smoothing), and for each choice the OCV curve and resistances
come from one bounded linear least-squares solve. It's fast enough that 21,000 fits are a
comfortable Ray workload.

### Results on synthetic cells

With synthetic cells (not the real data), leave-cells-out landing-voltage error was about
9 mV for physics, 13 mV for pure ML, and 2 mV for the hybrid. Pure ML failed badly on
conditions only one cell tested (35 C chamber, 4.0 V charge), because leave-cells-out means
it never saw them. The hybrid, anchored by the physics, held up much better. Expect different
numbers on the real cells; that comparison is the point of running it.

## Design notes

- **Same code, serial or distributed.** Every task is a plain function wrapped with
  `ray.remote`; the serial baselines call the unwrapped versions.
- **Keep data where it's made.** Flight logs are generated on workers and consumed on
  workers. The driver only pulls the few hundred logs the circuit fit needs.
- **Task granularity matters.** One flight takes a few milliseconds, so tasks batch 25.
  Try `--chunk 1` to show the scheduling overhead.
- **Pruning is a compute multiplier.** In panel 2, gray trials were stopped by ASHA after
  a fraction of the flights, so more of the trial budget goes to promising candidates.
- **Envelope coverage is why cheap simulation matters.** Stage 4 also trains models on
  nominal flights only, to show what happens when the training data misses part of the envelope.

Mean absolute error in seconds, from a serial run with 2,000 training flights and 200 fresh
test flights per condition (random search in place of Optuna):

| Condition | Physics | ML, full fleet | Hybrid, full fleet | ML, nominal only | Hybrid, nominal only |
|---|---|---|---|---|---|
| nominal | 103 | 39 | 38 | 40 | 40 |
| cold | 104 | 49 | 48 | 56 | 57 |
| heavy | 76 | 36 | 35 | 119 | 74 |
| aged | 108 | 41 | 41 | 61 | 105 |
| worst | 59 | 42 | 42 | 91 | 97 |

Trained on the full simulated fleet, both models beat physics alone in every condition. Trained
on nominal flights only, pure ML is worse than physics on heavy and worst-case flights. The
hybrid helps on heavy flights but not on aged or worst-case ones, so adding physics doesn't
replace covering the envelope.

## Continuous integration

Every push runs the serial check, then both demos in smoke mode on a local Ray instance
(`demo_cmu.py` uses synthetic cells). Timings appear in the run summary, and the plots and JSON
are attached as artifacts. To run the full synthetic demo, start the workflow by hand from the
Actions tab and tick the "full" option.

CI uses one small machine, so it shows that the Ray code works, not how it scales.

## Files

| File | Contents |
|---|---|
| `battery.py` | Circuit model and closed-loop power-driven simulation |
| `missions.py` | Mission power profiles, operating scenarios, flight logs |
| `identify.py` | Current-driven model replay, voltage-fit objective, Optuna search space |
| `predict.py` | Physics forward predictor, snapshot features, sklearn models |
| `demo.py` | Ray orchestration, timing, plots (synthetic fleet) |
| `check_core.py` | The whole synthetic pipeline serially, with random search in place of Optuna |
| `cmu_evtol.py` | CMU dataset loader, per-cycle circuit fit, landing-voltage physics, leave-cells-out models |
| `demo_cmu.py` | Ray orchestration for the CMU data |
| `cmu_synthetic.py` | Synthetic cells in the CMU CSV schema, for dry runs |
| `evtol_data.py` | Alternative CMU loader with a figshare download helper; not used by the demos |
| `raytools.py` | Shared Ray helpers |

## Status

The synthetic pipeline (`check_core.py`) and the CMU pipeline functions (on synthetic cells) have
been run end to end serially. `demo.py` and `demo_cmu.py` have been run against a stand-in for Ray
and Optuna, which checks the control flow, results handling and plotting. They have **not yet been
run on real Ray**, so there are no measured speedups here yet.

`demo_cmu.py` has **not yet been run on the real CMU files**, only on synthetic cells written in
the column schema published in the paper. The loader infers three things that are worth checking
on the first real cell: the current sign (from the discharge-energy counter), which rows are the
mission (the longest run above 2 A, which excludes charging and the C/5 reference tests), and
where landing starts (the final high-power run). Plot one cycle's `v`, `i`, and
`landing_start` from `cmu_evtol.load_missions("VAH01.csv")` to confirm. The Ray calls follow
the current Ray docs (`tune.report(dict)`, `ray.tune.RunConfig`, metric and mode on `OptunaSearch`
for define-by-run spaces, `ray.util.joblib.register_ray`). Run `python demo.py --smoke` first.

The synthetic physics is illustrative, not a validated battery model: parameters are plausible
for a 6S, 10 Ah pack on a ~6 kg multirotor.
