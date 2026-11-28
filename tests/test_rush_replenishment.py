from dataclasses import replace

import pytest

from warrantycost.parts_authorization.analysis import rush_replenishment, waiting_loss_cents
from warrantycost.parts_authorization.contracts import PartsRequest
from warrantycost.pipeline import run


def request(case, part, *, units=2, risk=.2, distance=1, fee=3900, cost=10000, appliance="FR-98"):
    return PartsRequest.parse(dict(claim=case, appliance=appliance, code="主机-NC", part=part, units=units,
                                   risk=risk, distance=distance, inspection_fee=fee, cost_cents=cost))


def by_claim(plan):
    return {row["claim"]: row for row in plan["selections"]}


def test_waiting_loss_uses_repair_cost_times_replacement_success_rate():
    row = request("W-1", "P-1", cost=50000, risk=.25)
    assert waiting_loss_cents(row) == pytest.approx(37500.0)


def test_rush_covers_full_order_and_never_reserves_partial_units():
    # 无现货、工单要 3 件、额度只给 2：凑不齐整单时不占任何急补件
    row = request("W-1", "P-1", units=3, cost=40000, risk=.1)
    plan = rush_replenishment([row], {"P-1": 0}, {}, budget=2)
    assert plan["rush_used"] == 0 and plan["selections"] == []
    assert plan["skipped"][0]["claim"] == "W-1"
    # 额度足够整单时，现货先抵扣 1 件，急补 2 件
    plan = rush_replenishment([row], {"P-1": 1}, {}, budget=3)
    line = by_claim(plan)["W-1"]
    assert line["现货抵扣"] == 1 and line["急补件数"] == 2
    assert plan["rush_used"] == 2
    assert line["待料损失（元）"] == pytest.approx(360.0)


def test_rush_optimizes_recovered_loss_not_largest_gap_first():
    # 大件缺口单（3 件）能开的工单少；高损失小件组合在额度 4 内更划算
    big = request("BIG", "P-1", units=3, cost=30000, risk=.1)       # 损失 270 元
    hi_a = request("HI-A", "P-2", units=2, cost=60000, risk=.1)     # 损失 540 元
    hi_b = request("HI-B", "P-2", units=2, cost=55000, risk=.1)     # 损失 495 元
    plan = rush_replenishment([big, hi_a, hi_b], {"P-1": 0, "P-2": 0}, {}, budget=4)
    claims = set(by_claim(plan))
    assert claims == {"HI-A", "HI-B"}
    assert plan["rush_used"] == 4
    assert plan["recovered_loss_yuan"] == pytest.approx(1035.0)
    assert {row["claim"] for row in plan["skipped"]} == {"BIG"}


def test_free_stock_is_shared_and_deducted_before_rush_units():
    a = request("A", "P-1", units=2, cost=20000, risk=.0)
    b = request("B", "P-1", units=2, cost=20000, risk=.0)
    plan = rush_replenishment([a, b], {"P-1": 3}, {}, budget=3)
    lines = by_claim(plan)
    assert sum(row["现货抵扣"] for row in lines.values()) == 3
    assert plan["part_plan"][0]["现货抵扣"] == 3
    assert plan["rush_used"] == 1
    assert sum(row["急补件数"] for row in lines.values()) == 1


def test_inspection_outlier_and_duplicate_orders_are_never_rush_released():
    inspect_first = request("INS", "P-1", risk=.8, fee=100, cost=90000)
    outlier = request("OUT", "P-1", distance=99, cost=90000)
    dup_one = request("DUP", "P-2", cost=10000)
    dup_two = replace(dup_one, part="P-3")
    plan = rush_replenishment([inspect_first, outlier, dup_one, dup_two],
                              {"P-1": 0, "P-2": 0, "P-3": 0}, {}, budget=10)
    assert plan["selections"] == [] and plan["rush_used"] == 0
    reasons = {row["claim"]: row["reason"] for row in plan["excluded"]}
    assert reasons["INS"] == "需要先拆检"
    assert reasons["OUT"] == "工况超出历史"
    assert reasons["DUP"] == "重复申请待查"


def test_late_postings_and_quarantine_are_not_counted_as_spot_stock():
    # 调用方只传入当班可授权现货；隔离件/迟到入库不进入 stock，缺 2 件必须急补
    row = request("W-1", "P-1", units=2, cost=10000, risk=.2)
    plan = rush_replenishment([row], {"P-1": 0}, {}, budget=2)
    assert by_claim(plan)["W-1"]["急补件数"] == 2


def test_existing_reservations_remain_respected():
    row = request("W-1", "P-1", units=2, cost=10000, risk=.2)
    # 现货 3 件但已被既有授权预留 2 件，只剩 1 件可抵扣
    plan = rush_replenishment([row], {"P-1": 3}, {"P-1": 2}, budget=2)
    line = by_claim(plan)["W-1"]
    assert line["现货抵扣"] == 1 and line["急补件数"] == 1
    with pytest.raises(ValueError, match="AUTHORIZATION_EXCEEDS_PHYSICAL_STOCK"):
        rush_replenishment([row], {"P-1": 1}, {"P-1": 2}, budget=2)


def test_rush_plan_is_deterministic_for_identical_inputs():
    rows = [request(f"W-{index}", "P-1" if index % 2 else "P-2",
                    units=2, cost=10000 + index * 100, risk=.1 + index * .01)
            for index in range(8)]
    stock = {"P-1": 1, "P-2": 1}
    first = rush_replenishment(rows, stock, {}, budget=5)
    second = rush_replenishment(list(reversed(rows)), dict(stock), {}, budget=5)
    assert first == second
    # 同损失组合按保修单字典序固定取舍
    tie_a = request("TIE-A", "P-9", units=1, cost=10000, risk=.3)
    tie_b = request("TIE-B", "P-9", units=1, cost=10000, risk=.3)
    tie_plan = rush_replenishment([tie_b, tie_a], {"P-9": 0}, {}, budget=1)
    assert set(by_claim(tie_plan)) == {"TIE-A"}


def test_orders_fully_covered_by_free_stock_are_released_without_rush_units():
    # 现货凑齐整单时不耗急补额度，但仍应放行并计入挽回损失
    a = request("FREE-A", "P-1", units=2, cost=50000, risk=.1)
    b = request("FREE-B", "P-1", units=2, cost=40000, risk=.1)
    plan = rush_replenishment([a, b], {"P-1": 5}, {}, budget=3)
    assert plan["rush_used"] == 0
    assert set(by_claim(plan)) == {"FREE-A", "FREE-B"}
    assert plan["recovered_loss_yuan"] == pytest.approx(810.0)


def test_budget_zero_and_invalid_policy_are_guarded():
    row = request("W-1", "P-1", units=1, cost=10000)
    plan = rush_replenishment([row], {"P-1": 0}, {}, budget=0)
    assert plan["rush_used"] == 0 and plan["skipped"]
    with pytest.raises(ValueError, match="APPROVAL_POLICY_OUT_OF_RANGE"):
        rush_replenishment([row], {"P-1": -1}, {}, budget=1)
    with pytest.raises(ValueError, match="APPROVAL_POLICY_OUT_OF_RANGE"):
        rush_replenishment([row], {"P-1": 1}, {}, budget=-1)
    with pytest.raises(ValueError, match="APPROVAL_POLICY_OUT_OF_RANGE"):
        rush_replenishment([row], {"P-1": 1}, {}, budget=1, threshold=1.5)


def test_sample_snapshot_contains_rush_evidence_within_budget():
    result = run(15)
    rush = result["rush_plan"]
    assert 0 <= rush["rush_used"] <= rush["budget"] == 6
    assert rush["recovered_loss_yuan"] > 0
    # 急补不改变既有授权：预留件数仍受当班额度约束
    assert result["metrics"]["已预留备件"] <= 15
    # 每个急补整单都满足 现货抵扣+急补件数=整单用量
    for line in rush["selections"]:
        assert line["现货抵扣"] + line["急补件数"] == line["units"]
    # 先拆检/超工况工单不出现在建议里
    blocked = {row["claim"] for row in rush["excluded"]}
    assert not (blocked & set(by_claim(rush)))
    # 急补件数守恒
    assert rush["rush_used"] == sum(item["急补件数"] for item in rush["part_plan"])
    assert result["metrics"]["急补建议件数"] == rush["rush_used"]


def test_rush_plan_stays_stable_across_repeated_runs():
    first = run(15)["rush_plan"]
    second = run(15)["rush_plan"]
    assert first == second
