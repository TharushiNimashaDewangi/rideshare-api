"""
test_cost_share_service.py
─────────────────────────────────────────────────────────────
Worked-example correctness tests for the Shapley cost-allocation
logic (compute_shapley, in main.py), run directly against known
hand-computable cases — before anything touches Firestore.

Run with:
    pytest test_cost_share_service.py -v
or just:
    python3 test_cost_share_service.py

These import compute_shapley from main.py rather than duplicating
the formula here, so they double as a regression test for the exact
function the live /shapley/calculate and /rides/{ride_id}/cost-share
endpoints both use.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
─────────────────────────────────────────────────────────────
"""

from main import compute_shapley


def _assert_valid_allocation(passengers, total_cost, solo_costs, allocation,
                              label):
    """
    Checks the two guarantees a Shapley allocation must satisfy,
    regardless of the exact numbers:
      - Efficiency:            allocations sum to the total trip cost.
      - Individual rationality: nobody pays more than their solo cost.
    """
    total_allocated = sum(allocation.values())
    assert abs(total_allocated - total_cost) < 0.05, (
        f"[{label}] Efficiency violated: allocations sum to "
        f"{total_allocated}, expected {total_cost}"
    )
    for p in passengers:
        assert allocation[p] <= solo_costs[p] + 0.01, (
            f"[{label}] Individual rationality violated: {p} pays "
            f"{allocation[p]} but solo cost is only {solo_costs[p]}"
        )


def test_two_passengers_equal_solo_cost():
    """
    2 passengers, identical solo cost -> by symmetry they must split
    the (discounted) shared cost exactly equally.
    """
    passengers = ["A", "B"]
    solo_costs = {"A": 1000.0, "B": 1000.0}
    total_cost = 1080.0  # 1000 * (1 + 0.08 * 1) detour factor for pair

    allocation = compute_shapley(passengers, total_cost, solo_costs)

    assert allocation["A"] == allocation["B"] == 540.0, (
        f"Expected an even 540/540 split, got {allocation}"
    )
    _assert_valid_allocation(passengers, total_cost, solo_costs, allocation,
                              "two_equal")


def test_three_passengers_from_readme_example():
    """
    The 3-passenger example already documented in ShapleyRequest's own
    json_schema_extra in main.py (amali/kasun/nimal), so this test
    doubles as a check that the endpoint's own example is sane.
    """
    passengers = ["amali_001", "kasun_002", "nimal_003"]
    solo_costs = {
        "amali_001": 950.0,
        "kasun_002": 680.0,
        "nimal_003": 520.0,
    }
    total_cost = 1150.0

    allocation = compute_shapley(passengers, total_cost, solo_costs)

    # The passenger with the highest solo cost drives the coalition
    # cost the most and should end up paying the most of the three;
    # the cheapest solo trip should end up paying the least.
    assert allocation["amali_001"] > allocation["kasun_002"] > allocation["nimal_003"], (
        f"Expected pay ordering amali > kasun > nimal, got {allocation}"
    )
    _assert_valid_allocation(passengers, total_cost, solo_costs, allocation,
                              "three_readme_example")


def test_four_passengers_one_much_cheaper():
    """
    4 passengers where one has a much cheaper solo cost than the
    other three (e.g. a very short detour). That passenger should
    end up paying noticeably less than an equal 25% split would give.
    """
    passengers = ["P1", "P2", "P3", "P4"]
    solo_costs = {"P1": 1000.0, "P2": 1000.0, "P3": 1000.0, "P4": 200.0}
    total_cost = 1240.0  # 1000 * (1 + 0.08 * 3) detour factor for 4

    allocation = compute_shapley(passengers, total_cost, solo_costs)

    equal_share = total_cost / 4  # 310.0
    assert allocation["P4"] < equal_share, (
        f"Expected P4 (cheap solo cost) to pay less than an equal "
        f"split ({equal_share}), got {allocation['P4']}"
    )
    # P1/P2/P3 are symmetric (identical solo cost) -> must pay equally.
    assert allocation["P1"] == allocation["P2"] == allocation["P3"], (
        f"Expected P1/P2/P3 to pay equally by symmetry, got {allocation}"
    )
    _assert_valid_allocation(passengers, total_cost, solo_costs, allocation,
                              "four_one_cheap")


def test_larger_group_uses_approximation_and_still_valid():
    """
    n=8 exceeds the exact-computation cap (max_exact=6 by default), so
    this exercises the Monte Carlo approximation path. It won't match
    an exact figure, but efficiency and individual rationality must
    still hold — those aren't approximated away.
    """
    passengers = [f"U{i}" for i in range(8)]
    solo_costs = {p: 500.0 + 50.0 * i for i, p in enumerate(passengers)}
    total_cost = sum(solo_costs.values()) * 0.6  # arbitrary shared total

    allocation = compute_shapley(passengers, total_cost, solo_costs)

    _assert_valid_allocation(passengers, total_cost, solo_costs, allocation,
                              "eight_approximate")


if __name__ == "__main__":
    tests = [
        test_two_passengers_equal_solo_cost,
        test_three_passengers_from_readme_example,
        test_four_passengers_one_much_cheaper,
        test_larger_group_uses_approximation_and_still_valid,
    ]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} worked-example tests passed.")
