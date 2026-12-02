import math
import unittest
from statistics import NormalDist

from optimization.inventory_policy import compute_inventory_policy


BASE = dict(
    mean_demand=10.0,
    demand_std=3.0,
    lead_time=4,
    service_level=0.95,
    annual_demand=3650.0,
    holding_cost=0.01,
    order_cost=50.0,
)


class InventoryPolicyTest(unittest.TestCase):
    def test_safety_stock_is_z_times_std_times_sqrt_lead_time(self):
        result = compute_inventory_policy(**BASE)
        z = NormalDist().inv_cdf(0.95)
        self.assertAlmostEqual(result.safety_stock, z * 3.0 * math.sqrt(4), places=6)

    def test_reorder_point_is_lead_time_demand_plus_safety_stock(self):
        result = compute_inventory_policy(**BASE)
        self.assertAlmostEqual(result.reorder_point, 10.0 * 4 + result.safety_stock, places=6)

    def test_eoq_uses_annual_holding_cost(self):
        # sqrt(2 * 3650 * 50 / (0.01 * 365)) = sqrt(100000)
        result = compute_inventory_policy(**BASE)
        self.assertAlmostEqual(result.eoq, math.sqrt(100000.0), places=6)

    def test_higher_service_level_needs_more_safety_stock(self):
        low = compute_inventory_policy(**{**BASE, "service_level": 0.90})
        high = compute_inventory_policy(**{**BASE, "service_level": 0.99})
        self.assertGreater(high.safety_stock, low.safety_stock)

    def test_zero_demand_variation_means_no_safety_stock(self):
        result = compute_inventory_policy(**{**BASE, "demand_std": 0.0})
        self.assertEqual(result.safety_stock, 0.0)
        self.assertAlmostEqual(result.reorder_point, 40.0, places=6)

    def test_zero_costs_do_not_crash_and_eoq_is_at_least_one(self):
        result = compute_inventory_policy(
            **{**BASE, "annual_demand": 0.0, "holding_cost": 0.0, "order_cost": 0.0}
        )
        self.assertGreaterEqual(result.eoq, 1.0)
        self.assertTrue(math.isfinite(result.eoq))


if __name__ == "__main__":
    unittest.main()
