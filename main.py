"""Command-line interface for the restaurant forecaster.

    python main.py generate [--days 180] [--seed 42]
    python main.py simulate [--days 180] [--seed 42]
    python main.py predict  --date 2025-08-16 [--weather 0.0] [--holiday]
    python main.py correct  --date 2025-08-16 --actual 240 [--weather 0.6] [--holiday]
"""
import argparse
from datetime import date

from src import config, plots, staffing
from src import inventory as inv_mod
from src import simulate as sim
from src.covers_model import CoversModel
from src.data_generator import generate_history


def _ctx(args):
    d = date.fromisoformat(args.date)
    return {
        "date": args.date,
        "weekend": d.weekday() in config.WEEKEND_WEEKDAYS,
        "weather": args.weather,
        "holiday": args.holiday,
    }


def cmd_generate(args):
    f, n = generate_history(n_days=args.days, seed=args.seed)
    print(f"Wrote {n} hourly rows ({args.days} days) to {f}")


def cmd_simulate(args):
    res = sim.run_simulation(n_days=args.days, seed=args.seed)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = res["log"]
    df.to_csv(config.OUTPUT_DIR / "simulation_log.csv", index=False)
    figs = plots.make_all(res)
    res["model"].save(config.MODEL_STATE_FILE)

    first = df.head(14)["abs_err"].mean()
    last = df.tail(14)["abs_err"].mean()
    print(f"Simulated {len(df)} days (seed {args.seed}).")
    print(f"  Mean daily cover error:  first 14 days = {first:5.1f}  ->  "
          f"last 14 days = {last:5.1f}   ({100*(1-last/first):.0f}% better)")
    print(f"  Total food waste:        {df['waste_units'].sum():8.0f} kg")
    print(f"  Total shortage:          {df['shortage_units'].sum():8.0f} kg")
    print(f"  Saved model state, simulation_log.csv and {len(figs)} charts to "
          f"{config.OUTPUT_DIR}")


def cmd_predict(args):
    model = CoversModel.load(config.MODEL_STATE_FILE)
    ctx = _ctx(args)
    by_hour = model.predict_day(ctx)
    total = sum(by_hour.values())
    menu = inv_mod.load_menu()
    roles = staffing.load_roles()
    sched = staffing.schedule_day(by_hour, roles)
    need = inv_mod.ingredients_for_covers(total, menu)

    tag = []
    if ctx["weekend"]:
        tag.append("weekend")
    if ctx["holiday"]:
        tag.append("holiday")
    if ctx["weather"]:
        tag.append(f"weather={ctx['weather']}")
    print(f"\n{args.date} ({', '.join(tag) or 'normal weekday'}): "
          f"predicted {total:.0f} covers\n")
    print("  hourly covers:")
    for h in config.HOURS:
        bar = "#" * int(by_hour[h] / 2)
        print(f"    {h:02d}:00  {by_hour[h]:5.0f}  {bar}")
    print("\n  staffing (dinner shift):")
    for role, n in sched["shifts"]["dinner"].items():
        print(f"    {role:12s} {n}")
    print("\n  top ingredient orders (kg):")
    for ing, q in sorted(need.items(), key=lambda kv: -kv[1])[:8]:
        print(f"    {ing:12s} {q:6.1f}")


def cmd_correct(args):
    model = CoversModel.load(config.MODEL_STATE_FILE)
    ctx = _ctx(args)
    before = model.predict_total(ctx)
    model.learn_from_correction(ctx, actual_total=args.actual)
    after = model.predict_total(ctx)
    model.save(config.MODEL_STATE_FILE)
    print(f"Correction applied for {args.date}: actual = {args.actual} covers.")
    print(f"  Same-day prediction moved {before:.0f} -> {after:.0f} "
          f"(toward {args.actual}).  Learning steps so far: {model.t}.")


def build_parser():
    p = argparse.ArgumentParser(description="Restaurant self-learning forecaster")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write synthetic history.csv")
    g.add_argument("--days", type=int, default=365)
    g.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("simulate", help="run the feedback loop + make charts")
    s.add_argument("--days", type=int, default=365)
    s.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    s.set_defaults(func=cmd_simulate)

    pr = sub.add_parser("predict", help="predict covers/staff/orders for a date")
    pr.add_argument("--date", required=True)
    pr.add_argument("--weather", type=float, default=0.0)
    pr.add_argument("--holiday", action="store_true")
    pr.set_defaults(func=cmd_predict)

    c = sub.add_parser("correct", help="feed a manager correction back in")
    c.add_argument("--date", required=True)
    c.add_argument("--actual", type=float, required=True)
    c.add_argument("--weather", type=float, default=0.0)
    c.add_argument("--holiday", action="store_true")
    c.set_defaults(func=cmd_correct)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
