"""Tests for the inventory engine: explosion, lead time, shelf life, shortage."""
from src import inventory as inv_mod


def _ingredients():
    return [
        {"name": "tomato", "unit": "kg", "shelf_life_days": 5, "lead_time_days": 2,
         "safety_stock_days": 1, "supplier": "x"},
        {"name": "salmon", "unit": "kg", "shelf_life_days": 2, "lead_time_days": 1,
         "safety_stock_days": 1, "supplier": "y"},
    ]


def test_ingredient_explosion():
    menu = [{"name": "Pizza", "station": "oven", "mix_share": 0.5,
             "recipe": {"tomato": 0.2}}]
    need = inv_mod.ingredients_for_covers(100, menu)
    # 100 covers * 0.5 dishes/cover * 0.2 kg/dish = 10 kg
    assert abs(need["tomato"] - 10.0) < 1e-9


def test_lead_time_delivery():
    inv = inv_mod.Inventory(_ingredients())
    inv.place_order("tomato", 50)          # lead 2 days
    inv.start_day(); inv.end_day()         # day 0 -> nothing yet
    assert inv.on_hand("tomato") == 0
    inv.start_day(); inv.end_day()         # day 1 -> still pending
    assert inv.on_hand("tomato") == 0
    inv.start_day()                        # day 2 -> arrives
    assert abs(inv.on_hand("tomato") - 50) < 1e-9


def test_shelf_life_spoilage():
    inv = inv_mod.Inventory(_ingredients())
    inv.batches["salmon"].append([0, 10])  # fresh salmon, shelf life 2 days
    inv.start_day(); inv.end_day()         # age 1
    assert inv.on_hand("salmon") == 10
    inv.start_day()                        # age 2 >= shelf 2 -> spoils
    assert inv.on_hand("salmon") == 0
    assert abs(inv.waste["salmon"] - 10) < 1e-9


def test_shortage_recorded():
    inv = inv_mod.Inventory(_ingredients())
    inv.batches["tomato"].append([0, 4])
    used, short = inv.consume("tomato", 10)
    assert abs(used - 4) < 1e-9
    assert abs(short - 6) < 1e-9
    assert abs(inv.shortage["tomato"] - 6) < 1e-9


def test_order_policy_respects_shelf_life_cap():
    inv = inv_mod.Inventory(_ingredients())
    # huge forecast need but salmon shelf life is only 2 days -> order is capped
    forecast = [{"salmon": 100.0} for _ in range(10)]
    orders = inv_mod.plan_orders(inv, forecast)
    # cap = usable over shelf-life window (2 days) = 200, minus on_hand 0
    assert orders["salmon"] <= 200.0 + 1e-9
