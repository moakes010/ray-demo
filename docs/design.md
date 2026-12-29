# Design

## The battery model

```
dSOC/dt = -I / (3600 Q)                     state of charge
dVk/dt  = -Vk / tau_k + I / C_k             k = 1, 2 (RC pairs)
V       = OCV(SOC) - I R0 - V1 - V2         terminal voltage
```

Motors demand power, not current, so each step solves `R0 I^2 - E I + P = 0`. As voltage sags,
current rises. Resistance grows in the cold and with every charge cycle, and capacity shrinks. Both
the fit and the forecast use the battery's recorded age. Every simulated pack also varies slightly, as
real ones do. A flight ends when the loaded voltage hits a cutoff, so
every log carries its true time to cutoff.

Three predictors answer "how many seconds are left?":

- **Physics:** fit the circuit to flight logs, then simulate forward.
- **ML:** gradient boosting on logged measurements.
- **Hybrid:** gradient boosting that learns the physics model's error.

## Two kinds of search

The pipeline searches for parameters twice, and the two searches need opposite designs.

**Searching for the circuit: cheap trials, lots of data.** Scoring one candidate on one flight takes about
60 microseconds. The first version of this demo ran it as a Ray Tune experiment, where every trial
gets its own worker process. The full run showed what that costs: trials started about 2 seconds
apart to do about 20 milliseconds of work each.

| | Flights scored per candidate | Candidates | Time |
|---|---|---|---|
| Ray Tune, one process per trial | 300 | 300 | 607 s |
| Batches sent to the data | 4,000 | 300 | 24 s |

`raytools.search_in_place` asks Optuna for 20 candidates at a time. Each Ray task scores all 20 on
the flight logs it was handed, and the driver adds up the partial scores. The logs never pass
through the driver. The cost is that candidates in one batch can't learn from each other.

**Tuning the ML models: expensive trials.** One cross-validation fold fits two models and takes
seconds, so a process per trial is a small overhead and Ray Tune fits well. Trials report after every
fold, and ASHA stops weak ones early. In the full run it stopped 16 of 30 trials and skipped 50 of
150 folds. The one-core estimate in the results counts only the folds that ran, so the speedup shown
is from running in parallel, not from stopping early.

Both final models use the same hyperparameters whether they are trained on all flights or only on
normal ones, so that comparison shows the effect of the training data alone.

## Refining the fit, and how far to trust it

The search gets close (average voltage error 0.130 V). Least squares then finishes the job: each Ray task
returns a small matrix for its flights, the driver adds them up and solves for the next step. 9 steps
take 8 s and bring the error to 0.096 V.

A good fit doesn't mean every fitted value is right. The last column shows how far each one could move,
with the others adjusting, before the fit gets 1% worse:

| Value | True | Fitted | Could move by |
|---|---|---|---|
| Capacity (Ah) | 10 | 10.5 | 1.07x |
| Resistance R0 (ohm) | 0.018 | 0.0189 | 1.17x |
| Fast lag resistance R1 (ohm) | 0.008 | 0.00848 | 1.40x |
| Fast lag time (s) | 15 | 19.4 | 1.92x |
| Slow lag resistance R2 (ohm) | 0.006 | 0.0181 | 4.17x |
| Slow lag time (s) | 250 | 830 | 4.27x |
| Resistance rise in the cold | 0.02 | 0.0199 | 1.11x |
| Capacity lost in the cold | 0.006 | 0.00489 | 1.51x |
| Resistance gained per charge cycle | 0.0008 | 0.000765 | 1.30x |
| Capacity lost per charge cycle | 0.0004 | 0.000394 | 1.21x |

Capacity, the main resistance and ageing are held within about 30%, and land within 6% of the truth. The slow
lag is barely held at all: over a 15-minute flight, a lag that takes many minutes looks much like extra
capacity. That's harmless for predicting voltage on similar flights, but the slow-lag values shouldn't
be read as measurements.

An earlier version ignored battery age. That alone tripled the voltage error even with the true values,
and pushed the fitted ones off to compensate. Using age, and adding this refinement, cut the physics
error on aged batteries from 183 s to 74 s.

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
| normal | 73 | 38 | 37 | 38 | 38 |
| cold | 80 | 46 | 46 | 54 | 51 |
| heavy payload | 65 | 34 | 35 | 136 | 73 |
| aged battery | 74 | 40 | 39 | 67 | 45 |
| worst case | 71 | 39 | 38 | 107 | 89 |

Trained on all conditions, both ML models beat physics everywhere. Trained on normal flights only,
ML does much worse than physics on heavy and worst-case flights. The hybrid holds up better than plain
ML there, but physics alone is still safer. Adding physics softens the problem; covering the
conditions in training fixes it.

## Real batteries

`demo_cmu.py` applies the same method to a public dataset: 22 lithium-ion cells put through an eVTOL
profile (takeoff, cruise, landing) hundreds or thousands of times, with one factor changed per cell. Landing draws
high power from a nearly empty cell, so the question is how low the voltage will drop, predicted at
the end of cruise.

> A. Bills et al., "A battery dataset for electric vertical takeoff and landing aircraft,"
> *Scientific Data* 10, 344 (2023). https://doi.org/10.1038/s41597-023-02180-5
> Data: https://doi.org/10.1184/R1/14226830 (CC-BY-4.0)

Average error in millivolts over 20,924 flights. ML and the hybrid are always tested on cells they
weren't trained on:

| Condition | Cells | Flights | Physics | ML | Hybrid | Previous flight |
|---|---|---|---|---|---|---|
| baseline | 3 | 2,383 | 37 | 25 | 13 | 6 |
| chamber 20 C | 2 | 1,362 | 41 | 13 | 14 | 3 |
| chamber 30 C | 1 | 1,400 | 61 | 31 | 54 | 2 |
| chamber 35 C | 1 | 900 | 25 | 16 | 21 | 4 |
| charge C/2 | 2 | 1,758 | 39 | 19 | 20 | 8 |
| charge 1.5C | 2 | 1,145 | 30 | 9 | 7 | 4 |
| charge to 4.0 V | 1 | 268 | 173 | 250 | 94 | 4 |
| charge to 4.1 V | 1 | 682 | 148 | 73 | 82 | 12 |
| cruise 400 s | 1 | 2,302 | 72 | 67 | 18 | 4 |
| cruise 600 s | 2 | 2,158 | 21 | 33 | 25 | 6 |
| cruise 1000 s | 3 | 1,693 | 42 | 16 | 13 | 5 |
| power -10% | 2 | 2,670 | 21 | 21 | 15 | 4 |
| power -20% | 1 | 2,203 | 75 | 84 | 36 | 4 |
| **All** | **22** | **20,924** | **48** | **38** | **24** | **5** |

- **The hybrid is best overall on a new cell,** but not everywhere. Plain ML is as good or better in 5 of
  the 13 conditions, including all three chamber temperatures.
- **Cells charged to less than full are the hard case.** Their landings go deeper than anything in cruise,
  so the physics has to extrapolate, and only one cell was tested at each voltage.
- **"Same as last time" wins easily.** Batteries age slowly, so a cell's previous flight predicts the next
  one to within 5 mV. The models don't get that history. They are for a cell with no flights yet, or
  for a new kind of mission.
- **One caution:** the circuit fit's five settings were tuned on a tenth of all flights, including cells
  later used for testing. ML and hybrid training never saw those cells.

### What the real files taught the loader

The first version was only tested on generated cells, and it found no usable flights in the real files.
The generated cells now copy the first two of these, and the first four have tests:

- The cycle counter restarts partway through, so one number covers several flights. Flights are now found
  from the current over time.
- The discharge counters run negative, which flipped the current's sign.
- The recording can drop out briefly during landing, which moved the detected start of landing.
- The recorded landing length gave the answer away when a landing was cut short. The planned length is
  used instead.
- One cell (VAH12) had the wrong condition label in this code. Its flights show a 400 s cruise at full power.

12 long discharges out of 20,936 weren't usable flights, mostly because they had no takeoff.

The [Real battery data](../.github/workflows/real-data.yml) workflow downloads the files, checks them
against their published checksums, and reruns all of this. It is started by hand.

Each flight's fit uses variable projection: Optuna searches the time constants, curve resolution and
smoothing, and for each choice the open-circuit curve and resistances come from one bounded linear
least-squares solve.
