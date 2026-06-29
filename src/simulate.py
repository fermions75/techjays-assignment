"""The feedback loop — predict, plan, reveal reality, correct, repeat.

Each simulated day:
  1. inventory rolls over (receive deliveries, age stock, discard spoiled)
  2. forecast covers for today + the ordering horizon
  3. place ingredient orders and plan staffing from the forecast
  4. reality is revealed (true model + noise)
  5. consume actual ingredient usage -> record waste & shortage
  6. manager correction feeds back into the learner (weights move)

We log every metric per day so the convergence story is provable.
"""
from datetime import date

import numpy as np
import pandas as pd

from . import config
from . import inventory as inv_mod
from . import staffing
from .covers_model import CoversModel
from .data_generator import build_calendar, true_covers_by_hour, true_weights


def run_simulation(n_days=180, seed=config.DEFAULT_SEED, start=None,
                   learning_rate=None, decay=None):
    start = start or date(2025, 1, 1)
    cal = build_calendar(start, n_days, seed=seed)
    rng = np.random.default_rng(seed + 1)

    model = CoversModel(learning_rate=learning_rate, decay=decay)
    menu = inv_mod.load_menu()
    ingredients = inv_mod.load_ingredients()
    roles = staffing.load_roles()
    inv = inv_mod.Inventory(ingredients)
    inv.prefill(inv_mod.ingredients_for_covers(config.PREFILL_COVERS, menu))

    true_w, names = true_weights()

    # how far ahead the order policy ever needs to look
    horizon = min(30, max(
        max(x["lead_time_days"] + x["safety_stock_days"] + 1 for x in ingredients),
        max(x["shelf_life_days"] for x in ingredients),
    ))

    logs, weight_hist = [], []

    for i, ctx in enumerate(cal):
        inv.start_day()

        # --- forecast today + the ordering horizon ---
        pred_by_hour = model.predict_day(ctx)
        pred_total = sum(pred_by_hour.values())

        forecast_need = []
        for k in range(1, horizon + 1):
            fctx = cal[i + k] if i + k < len(cal) else ctx
            forecast_need.append(
                inv_mod.ingredients_for_covers(model.predict_total(fctx), menu)
            )

        # --- place orders + plan staffing ---
        for ing, qty in inv_mod.plan_orders(inv, forecast_need).items():
            inv.place_order(ing, qty)
        sched = staffing.schedule_day(pred_by_hour, roles)
        planned_labor = staffing.total_labor_hours(sched)

        # --- reveal reality ---
        actual_by_hour = true_covers_by_hour(ctx, rng=rng, noise=True)
        actual_total = sum(actual_by_hour.values())

        # --- consume actual usage; record shortage ---
        actual_need = inv_mod.ingredients_for_covers(actual_total, menu)
        day_short = sum(inv.consume(ing, qty)[1] for ing, qty in actual_need.items())

        needed_labor = staffing.total_labor_hours(staffing.schedule_day(actual_by_hour, roles))

        # --- metrics ---
        abs_err = abs(actual_total - pred_total)
        logs.append({
            "i": i, "date": ctx["date"], "dow": ctx["dow"], "weekend": ctx["weekend"],
            "weather": ctx["weather"], "holiday": ctx["holiday"],
            "pred_total": round(pred_total, 1), "actual_total": actual_total,
            "abs_err": round(abs_err, 1),
            "ape": round(abs_err / max(actual_total, 1) * 100, 1),
            "planned_labor_h": planned_labor, "needed_labor_h": needed_labor,
            "labor_gap_h": planned_labor - needed_labor,
            "shortage_units": round(day_short, 2),
            "cum_waste_units": round(sum(inv.waste.values()), 2),
        })
        weight_hist.append(model.weights.copy())

        # --- the correction: this is what makes it self-learning ---
        model.learn_from_correction(ctx, actual_by_hour=actual_by_hour)
        inv.end_day()

    df = pd.DataFrame(logs)
    df["waste_units"] = df["cum_waste_units"].diff().fillna(df["cum_waste_units"]).clip(lower=0)
    return {
        "log": df,
        "weight_history": np.array(weight_hist),
        "feature_names": names,
        "true_weights": true_w,
        "model": model,
        "inventory": inv,
    }
