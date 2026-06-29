# Restaurant Resource Planning System — Self-Learning Forecaster

A forecasting system that predicts, for any upcoming day, the three things a
restaurant needs to plan resources — and **gets more accurate every time a
manager corrects it**. It is not a one-shot model; it is a feedback loop.

For each day it answers:

1. **Covers** (customers) to expect, **broken down by hour**.
2. **Staff** to schedule, by **role and station**.
3. **Ingredients** to order, accounting for **shelf life and supplier lead time**.

When reality disagrees with a prediction — *"you predicted 120 covers, we only
got 85 because it rained"* — the manager feeds the correction back in and the
model adjusts its coefficients. Over time its predictions converge toward
accuracy.

---

## The core idea: a control loop, not a black box

```
   [PREDICT] -> [SCHEDULE / ORDER] -> [REALITY] -> [CORRECT]
   covers/hr     staff + food         actual #s    adjust weights
        ^                                              |
        +----------------------------------------------+
                (each correction makes the next prediction better)
```

Staffing and ingredient ordering are **derivations** off the covers forecast,
so they improve automatically as the brain learns.

## The learning rule (the heart of it)

Covers for an hour are modelled as a weighted sum of interpretable features:

```
predicted_covers(hour) =  hour_baseline[hour]      # learned lunch/dinner profile
                        +  w_weekend * is_weekend
                        +  w_weather * weather_severity   # rain etc. (negative)
                        +  w_holiday * is_holiday
```

Each manager correction applies **one step of gradient descent on squared
error** — the LMS / Widrow–Hoff rule:

```
    w  <-  w  +  eta_t * (actual - predicted) * x
```

with a **decaying learning rate** `eta_t = eta0 / (1 + kappa * t)` so the model
learns fast early and settles quietly later (Robbins–Monro). The error on a
sample shrinks geometrically by a factor `(1 - eta * |x|^2)` per update, which
gives the stability condition `0 < eta < 2 / |x|^2`. Features are deliberately
kept on comparable scales (0/1, plus weather in `[0,1]`) so one learning rate is
stable for every weight.

Because each weight maps to a real driver, the model is fully explainable, and —
since the synthetic data is built from **known hidden coefficients** — we can
prove the learner works by watching it *rediscover* them.

---

## Results (default run: 365 days, seed 42)

```
Mean daily cover error:  first 14 days = 101.8  ->  last 14 days = 8.2   (92% better)
```

| Figure (`outputs/`) | What it shows |
|---|---|
| `cover_error.png` | Forecast error falls from ~150 to <10 covers/day and flattens. |
| `weight_convergence.png` | Learned coefficients (solid) climb onto their true values (dashed). |
| `hourly_profile.png` | The learned hourly demand curve matches the true lunch & dinner peaks. |
| `waste_shortage.png` | Food waste (over-ordering) and shortages (under-ordering) both spike at cold-start then collapse to near-zero. |

**Honest note:** `weekend` and the hourly weights land essentially on the true
line; `weather` (-13 vs -15) and `holiday` (~10 vs 8) lag slightly because they
are *sparse* — weather is bad only ~30% of days and holidays are rare, so those
coefficients simply get fewer corrections to learn from. That is expected
behaviour of online learning, not a bug.

---

## Project layout

```
predict/
├── main.py                  # CLI: generate | simulate | predict | correct
├── run_tests.py             # zero-dependency test runner
├── requirements.txt
├── data/
│   ├── menu.json            # dishes -> recipe (ingredient->qty), station
│   ├── ingredients.json     # shelf_life_days, lead_time_days, safety_stock
│   ├── staff_roles.json     # role, covers_per_staff, min_on_shift, station
│   └── history.csv          # generated synthetic history (attached dataset)
├── src/
│   ├── config.py            # all constants + hyper-parameters
│   ├── data_generator.py    # synthetic data with KNOWN hidden coefficients
│   ├── features.py          # (day,hour) -> feature vector
│   ├── covers_model.py      # the online LMS learner  <-- the brain
│   ├── staffing.py          # covers -> staff by role/station (+ minimums)
│   ├── inventory.py         # covers -> orders (lead time + shelf life + spoilage)
│   ├── simulate.py          # the feedback loop + metric logging
│   └── plots.py             # convergence / weight / waste figures
├── tests/                   # unit tests (learner convergence, inventory, staffing)
└── outputs/                 # generated charts, simulation_log.csv, model_state.json
```

---

## How to run

```bash
# 1. set up an isolated environment
python -m venv .venv
.venv\Scripts\activate            # Windows  (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 2. generate the synthetic dataset (writes data/history.csv)
python main.py generate

# 3. run the feedback loop -> prints metrics, writes charts + log to outputs/
python main.py simulate

# 4. predict for a specific day (loads the trained model)
python main.py predict --date 2025-12-31 --holiday
python main.py predict --date 2025-08-16 --weather 0.6     # 0=clear .. 1=severe

# 5. feed a manager correction back in (persists the updated model)
python main.py correct --date 2025-08-16 --actual 95 --weather 0.6

# run the tests
python run_tests.py
```

`predict` outputs hourly covers, the staffing plan by role/station, and the
ingredient order list. `correct` applies one learning step and saves the model.

---

## The dataset

`data/history.csv` is generated, not real (none was provided). It is **long
format** — one row per day-hour: `date, dow, weekend, weather, holiday, hour,
covers`. It is produced from hidden "true" coefficients in
`src/data_generator.py`:

* per-hour baselines with a lunch peak (12–13) and dinner peak (19–20)
* `+10` covers/hour on weekends, `+8` on holidays
* up to `-15` covers/hour in bad weather (scaled by severity)
* Gaussian noise so the data is not perfectly predictable

Knowing the truth is what lets `weight_convergence.png` prove the learner
recovers it.

---

## Modelling choices & assumptions

* **Linear / online by design.** The brief says *"adjust its coefficients ...
  until predictions converge"* — linear models have interpretable coefficients
  that map to that wording, and online gradient descent updates them per
  correction. A deep net's millions of weights would not.
* **No global bias term**; one indicator per operating hour acts as the per-hour
  intercept (avoids the dummy-variable collinearity trap).
* **Staffing** uses covers-per-staff ratios with per-role minimums and rolls
  hourly demand into lunch/dinner shifts (you hire for shifts, not single hours).
* **Inventory** uses a base-stock policy: order up to forecast demand over
  `lead_time + 1 + safety` days, **capped** so you never hold more than can be
  used before it spoils. Stock is batch-aged and consumed FIFO; expiry → waste,
  unmet demand → shortage.
* **Weather is treated as a known forecast** (weather forecasts exist); only its
  *effect* is learned.

## Limitations / possible extensions

* Demand is modelled additively; real demand has multiplicative interactions
  (a rainy weekend). The feature set extends naturally to capture these.
* Sparse drivers (holidays) need more history to pin down precisely.
* Staffing ratios are fixed config; they could also be made learnable from
  "we scheduled 4 but needed 6" corrections, using the same update rule.
* A natural next step is a small web UI for managers to enter corrections and
  view forecasts/charts.
