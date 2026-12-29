# Design

## The battery model

```
dSOC/dt = -I / (3600 Q)                     state of charge
dVk/dt  = -Vk / tau_k + I / C_k             k = 1, 2 (RC pairs)
V       = OCV(SOC) - I R0 - V1 - V2         terminal voltage
```

Motors demand power, not current, so each step solves `R0 I^2 - E I + P = 0`. As voltage sags,
current rises. Resistance grows in the cold and with age, and capacity shrinks. Every simulated
pack also varies slightly, as real ones do. A flight ends when the loaded voltage hits a cutoff, so
every log carries its true time to cutoff.

Three predictors answer "how many seconds are left?":

- **Physics:** fit the circuit to flight logs, then simulate forward.
- **ML:** gradient boosting on logged measurements.
- **Hybrid:** gradient boosting that learns the physics model's error.

## Two kinds of search

The pipeline searches for parameters twice, and the two searches need opposite designs.

**Fitting the circuit: cheap trials, lots of data.** Scoring one candidate on one flight takes about
60 microseconds. The first version of this demo ran it as a Ray Tune experiment, where every trial
gets its own worker process. The full run showed what that costs: trials started about 2 seconds
apart to do about 20 milliseconds of work each.

| | Flights scored per candidate | Candidates | Time |
|---|---|---|---|
| Ray Tune, one process per trial | 300 | 300 | 607 s |
| Batches sent to the data | 4,000 | 300 | 33 s |

`raytools.search_in_place` asks Optuna for 20 candidates at a time. Each Ray task scores all 20 on
the flight logs it was handed, and the driver adds up the partial scores. The logs never pass
through the driver. The cost is that candidates in one batch can't learn from each other.

**Tuning the ML models: expensive trials.** One cross-validation fold fits two models and takes
seconds, so a process per trial is a small overhead and Ray Tune fits well. Trials report after every
fold, and ASHA stops weak ones early. In the full run it stopped 20 of 30 trials and skipped 68 of
150 folds. The one-core estimate in the results counts only the folds that ran, so the speedup shown
is from running in parallel, not from stopping early.

Both final models use the same hyperparameters whether they are trained on all flights or only on
normal ones, so that comparison shows the effect of the training data alone.

## Other choices

- **Keep data where it is made.** Flight logs are created on workers and read on workers. Tasks
  receive references, and waiting uses `fetch_local=False`.
- **Batch small work.** One flight takes milliseconds, so a task flies 25.
- **Seed every flight.** A retried task returns exactly the same bytes. That is why a run that lost a
  worker can be checked against a clean run by checksum.
- **Compare like with like.** One-core estimates pin numerical libraries to one thread, as Ray does
  for one-CPU tasks. They time a small sample and scale it up, so treat them as approximate.
- **Report what was skipped.** Battery cycles that can't be fitted are listed, and the run stops if
  more than 2% are skipped.

## Prediction error

Average error in seconds, on 200 new flights per condition, from the full run:

| Condition | Physics | ML, all conditions | Hybrid, all conditions | ML, normal only | Hybrid, normal only |
|---|---|---|---|---|---|
| normal | 82 | 37 | 37 | 37 | 37 |
| cold | 94 | 46 | 46 | 51 | 66 |
| heavy payload | 71 | 34 | 35 | 132 | 70 |
| aged battery | 183 | 40 | 40 | 57 | 91 |
| worst case | 62 | 39 | 39 | 112 | 121 |

Trained on all conditions, both ML models beat physics everywhere. Trained on normal flights only,
ML is worse than physics for heavy and worst-case flights. The hybrid helps with heavy payloads
but does worse than plain ML on cold, aged and worst-case flights, so adding physics doesn't replace
covering the conditions.

## Carnegie Mellon battery data

`demo_cmu.py` applies the same method to a public dataset: 22 lithium-ion cells cycled through an
eVTOL flight profile, about 21,000 cycles in all. The question becomes how low the voltage will drop
during landing, predicted at the end of cruise. Models are tested on cells they never saw.

> A. Bills et al., "A battery dataset for electric vertical takeoff and landing aircraft,"
> *Scientific Data* 10, 344 (2023). https://doi.org/10.1038/s41597-023-02180-5
> Data: https://doi.org/10.1184/R1/14226830 (CC-BY-4.0)

**This has not been run on the real files yet.** CI runs it on generated cells in the same column
format. There, the average error on unseen cells was 5 mV for physics, 15 mV for ML and 3 mV for the
hybrid. Those numbers check the code; they say nothing about real cells.

To run it on the real data, download the cell files (`VAH01.csv` and so on) into one folder:

```bash
python -m uav_battery.demo_cmu --data path/to/evtol_data --smoke
python -m uav_battery.demo_cmu --data path/to/evtol_data
```

Check three things the loader infers on the first real cell: the sign of the current, which rows are
the flight, and where landing starts. On a multi-node cluster, the folder must be on storage that
every node can read.

Each cycle's fit uses variable projection: Optuna searches the time constants, curve resolution
and smoothing, and for each choice the open-circuit curve and resistances come from one bounded
linear least-squares solve.
