"""Inventory: turn a covers forecast into ingredient orders, then track stock.

Two real-world constraints drive everything here:
  * lead time  — an order placed today only arrives `lead_time_days` later, so
    today's order must cover demand that far out.
  * shelf life — perishables spoil; ordering more than can be used before they
    expire just creates waste (the exact money-loss the brief calls out).

Order policy is a base-stock (order-up-to) rule with a shelf-life cap:
    target   = forecast demand over (lead + 1 + safety) days
    order    = max(0, target - on_hand - on_order)
    order    = min(order, usable-before-spoilage)   # shelf-life cap
"""
import json
import math
from collections import defaultdict

from . import config


def load_menu(path=None):
    with open(path or config.MENU_FILE) as f:
        return json.load(f)["dishes"]


def load_ingredients(path=None):
    with open(path or config.INGREDIENTS_FILE) as f:
        return json.load(f)["ingredients"]


def ingredients_for_covers(total_covers, menu):
    """Explode covers -> dish counts -> ingredient quantities (kg)."""
    need = defaultdict(float)
    for dish in menu:
        dishes = total_covers * dish["mix_share"]
        for ing, per_dish in dish["recipe"].items():
            need[ing] += dishes * per_dish
    return dict(need)


class Inventory:
    """Batch-aged stock with lead-time deliveries, spoilage and shortages."""

    def __init__(self, ingredients):
        self.cfg = {i["name"]: i for i in ingredients}
        self.day = 0
        self.batches = {n: [] for n in self.cfg}    # name -> list of [age, qty]
        self.pending = {n: [] for n in self.cfg}    # name -> list of [arrival_day, qty]
        self.waste = defaultdict(float)             # cumulative spoiled qty
        self.shortage = defaultdict(float)          # cumulative unmet demand
        self.ordered = defaultdict(float)           # cumulative ordered qty

    # ---- queries ----------------------------------------------------------
    def on_hand(self, ing):
        return sum(q for _, q in self.batches[ing])

    def on_order(self, ing):
        return sum(q for _, q in self.pending[ing])

    # ---- setup ------------------------------------------------------------
    def prefill(self, daily_need):
        """Warm-start with a few days of stock so day 0 isn't a total stockout."""
        for ing, info in self.cfg.items():
            days = info["lead_time_days"] + info["safety_stock_days"] + 1
            qty = daily_need.get(ing, 0.0) * days
            qty = min(qty, daily_need.get(ing, 0.0) * info["shelf_life_days"])
            if qty > 0:
                self.batches[ing].append([1, qty])

    # ---- daily cycle ------------------------------------------------------
    def start_day(self):
        """Age stock + discard spoiled, then receive any deliveries due today."""
        spoiled = {}
        for ing, info in self.cfg.items():
            shelf = info["shelf_life_days"]
            kept, lost = [], 0.0
            for age, qty in self.batches[ing]:
                age += 1
                if age >= shelf:                    # used up its life -> waste
                    lost += qty
                else:
                    kept.append([age, qty])
            # receive deliveries arriving today as fresh (age 0)
            still_pending = []
            for arrival, qty in self.pending[ing]:
                if arrival <= self.day:
                    kept.append([0, qty])
                else:
                    still_pending.append([arrival, qty])
            self.pending[ing] = still_pending
            self.batches[ing] = kept
            self.waste[ing] += lost
            spoiled[ing] = lost
        return spoiled

    def place_order(self, ing, qty):
        if qty <= 1e-9:
            return
        arrival = self.day + self.cfg[ing]["lead_time_days"]
        self.pending[ing].append([arrival, qty])
        self.ordered[ing] += qty

    def consume(self, ing, qty):
        """Consume FIFO (oldest first). Returns (used, shortfall)."""
        remaining = qty
        self.batches[ing].sort(key=lambda b: -b[0])   # oldest (highest age) first
        used = 0.0
        for batch in self.batches[ing]:
            if remaining <= 1e-9:
                break
            take = min(batch[1], remaining)
            batch[1] -= take
            remaining -= take
            used += take
        self.batches[ing] = [b for b in self.batches[ing] if b[1] > 1e-9]
        if remaining > 1e-9:
            self.shortage[ing] += remaining
        return used, remaining

    def end_day(self):
        self.day += 1


def plan_orders(inv, forecast_need_per_day):
    """Base-stock order policy with a shelf-life cap.

    forecast_need_per_day: list indexed by days-ahead (0 = tomorrow), each a
    dict ingredient -> forecast need that day.
    """
    orders = {}
    n = len(forecast_need_per_day)
    for ing, info in inv.cfg.items():
        lead = info["lead_time_days"]
        safety = info["safety_stock_days"]
        shelf = info["shelf_life_days"]

        horizon = min(lead + 1 + safety, n)
        target = sum(forecast_need_per_day[d].get(ing, 0.0) for d in range(horizon))
        position = inv.on_hand(ing) + inv.on_order(ing)
        order = max(0.0, target - position)

        # shelf-life cap: don't stock more than can be used before it spoils
        usable_window = min(shelf, n)
        usable = sum(forecast_need_per_day[d].get(ing, 0.0) for d in range(usable_window))
        cap = max(0.0, usable - inv.on_hand(ing))
        orders[ing] = min(order, cap)
    return orders
