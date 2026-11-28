from collections import Counter, defaultdict
from .contracts import PartsRequest


def economic_choice(row: PartsRequest, *, distance_limit, threshold):
    expected_loss = row.cost_cents * row.risk
    avoidable = expected_loss-row.inspection_fee
    if row.distance > distance_limit:
        return "工况超出历史", avoidable
    if row.risk >= threshold and avoidable > 0:
        return "需要先拆检", avoidable
    return "可申请更换", avoidable


def make_plan(requests, stock, allowance, *, threshold=.40, distance_limit=6.5):
    if not 0 <= threshold <= 1 or allowance < 0 or any(n < 0 for n in stock.values()):
        raise ValueError("APPROVAL_POLICY_OUT_OF_RANGE")
    duplicated=Counter(row.claim for row in requests)
    used=Counter()
    used_total=0
    decisions=[]
    conflicts=[]
    for row in requests:
        state, avoidable=economic_choice(row,distance_limit=distance_limit,threshold=threshold)
        conflicts.append((state,avoidable,row))
    for state, avoidable, row in sorted(conflicts,key=lambda item:(item[0]!="可申请更换",item[2].risk,item[2].claim)):
        reserved=0
        if duplicated[row.claim]>1:
            state="重复申请待查"
        elif state=="可申请更换":
            if row.units > stock.get(row.part,0)-used[row.part]:
                state="备件可用量不足"
            elif row.units > allowance-used_total:
                state="当班授权额度不足"
            else:
                state="批准换件"
                reserved=row.units
                used[row.part]+=reserved
                used_total+=reserved
        decisions.append(dict(claim=row.claim,appliance=row.appliance,code=row.code,part=row.part,parts_reserved=reserved,
                              risk=round(row.risk,4),cost_yuan=round(row.cost_cents/100,2),net_avoidable_yuan=round(avoidable/100,2),reason=state))
    return decisions, dict(used)


def waiting_loss_cents(row: PartsRequest) -> float:
    """待料损失＝预测维修成本×换件成功率（换件成功率＝1−无效更换概率）。"""
    return row.cost_cents*(1.0-row.risk)


def _validate_rush_policy(stock, budget, threshold, distance_limit):
    if (not 0 <= threshold <= 1 or budget < 0
            or any(n < 0 for n in stock.values())
            or distance_limit < 0):
        raise ValueError("APPROVAL_POLICY_OUT_OF_RANGE")


def _part_states(rows, free, budget):
    """枚举单个备件的工单子集：件内 0-1 背包，现货先抵扣整单用量。

    返回 急补件数 -> 最优组合（同件数比待料损失，再按保修单字典序）。
    被剪枝的同键次优子集在后续任意追加下都不会反超（件数相同、损失更低，
    新增工单对两者贡献一致），因此按件数保留单一最优组合不损失全局最优。
    """
    states = {0: {"claims": (), "loss": 0.0, "need": 0}}
    for row in sorted(rows, key=lambda item: item.claim):
        for rush_units, option in tuple(states.items()):
            next_need = option["need"] + row.units
            next_rush = max(0, next_need-free)
            if next_rush > budget:
                continue
            candidate = {"claims": option["claims"] + (row.claim,),
                         "loss": option["loss"] + waiting_loss_cents(row),
                         "need": next_need}
            incumbent = states.get(next_rush)
            if incumbent is None or candidate["loss"] > incumbent["loss"] or (
                    candidate["loss"] == incumbent["loss"] and candidate["claims"] < incumbent["claims"]):
                states[next_rush] = candidate
    return states


def rush_replenishment(requests, stock, reserved, budget, *, threshold=.40, distance_limit=6.5):
    """在急补件数内，按待料损失最大化选择可被急补放行的缺件工单。

    规则：
    - 先拆检、工况超出历史、重复申请的工单不靠急补放行；
    - 迟到入库（未发布或未到仓）与隔离件不在 ``stock`` 内，天然不计现货；
    - 已批准预留 ``reserved`` 照旧占用现货，急补只看剩余可授权库存；
    - 整单用量凑不齐就不占急补件（不做部分批准）；
    - 相同输入重算结果一致：背包按固定键序，同值按保修单字典序取舍。
    """
    _validate_rush_policy(stock, budget, threshold, distance_limit)
    parts = set(stock) | set(reserved)
    free_stock = {part: stock.get(part, 0)-reserved.get(part, 0) for part in parts}
    if any(amount < 0 for amount in free_stock.values()):
        raise ValueError("AUTHORIZATION_EXCEEDS_PHYSICAL_STOCK")

    duplicated = Counter(row.claim for row in requests)
    grouped = defaultdict(list)
    excluded = []
    for row in requests:
        state, _ = economic_choice(row, distance_limit=distance_limit, threshold=threshold)
        if duplicated[row.claim] > 1:
            state = "重复申请待查"
        if state != "可申请更换":
            excluded.append({"claim": row.claim, "part": row.part, "reason": state})
        else:
            grouped[row.part].append(row)

    # 每个备件枚举可选子集（现货抵扣计入件内权重），再做跨备件分组背包。
    part_options = []
    for part in sorted(grouped):
        rows = sorted(grouped[part], key=lambda item: item.claim)
        states = _part_states(rows, free_stock.get(part, 0), budget)
        part_options.append((part, {row.claim: row for row in rows}, states))

    def claim_list(picks):
        return sorted(claim for claims in picks.values() for claim in claims)

    dp = {0: {"loss": 0.0, "picks": {}}}
    for part, lookup, states in part_options:
        # 该件零急补件数下的最优子集：不耗额度，但现货能凑齐的整单仍应放行。
        zero_option = states[0]
        updated = {0: {"loss": zero_option["loss"], "picks": {part: zero_option["claims"]}}}
        for used_budget, base in tuple(dp.items()):
            for part_rush, option in states.items():
                next_budget = used_budget + part_rush
                if next_budget > budget:
                    continue
                candidate = {"loss": base["loss"] + option["loss"],
                             "picks": {**base["picks"], part: option["claims"]}}
                incumbent = updated.get(next_budget)
                if (incumbent is None or candidate["loss"] > incumbent["loss"]
                        or (candidate["loss"] == incumbent["loss"]
                            and claim_list(candidate["picks"]) < claim_list(incumbent["picks"]))):
                    updated[next_budget] = candidate
        dp = updated

    # 同样满足额度时不取多余件数：先比损失，再比更少急补件。
    best_budget = max(dp, key=lambda key: (dp[key]["loss"], -key))
    best = dp[best_budget]

    selections = []
    recovered_cents = 0.0
    part_summaries = []
    for part, lookup, states in part_options:
        claims = best["picks"].get(part, ())
        chosen_rows = [lookup[claim] for claim in claims]
        total_need = sum(row.units for row in chosen_rows)
        free = free_stock.get(part, 0)
        free_used = min(free, total_need)
        rush_units = max(0, total_need-free)
        recovered = sum(waiting_loss_cents(row) for row in chosen_rows)
        recovered_cents += recovered
        part_summaries.append({"part": part, "剩余现货": free, "现货抵扣": free_used,
                               "急补件数": rush_units, "覆盖工单": len(chosen_rows),
                               "挽回损失（元）": round(recovered/100, 2)})
        remaining_free = free
        for row in chosen_rows:
            free_taken = min(remaining_free, row.units)
            remaining_free -= free_taken
            selections.append(_rush_row(row, part, free_taken=free_taken,
                                        rush_units=row.units-free_taken))

    selected_claims = {item["claim"] for item in selections}
    skipped = []
    for part, lookup, states in part_options:
        for claim, row in lookup.items():
            if claim not in selected_claims:
                skipped.append({"claim": claim, "part": part, "units": row.units,
                                "待料损失（元）": round(waiting_loss_cents(row)/100, 2),
                                "reason": "急补额度内无法凑齐整单"})

    selections.sort(key=lambda item: item["claim"])
    skipped.sort(key=lambda item: item["claim"])
    excluded.sort(key=lambda item: (item["claim"], item["part"]))
    return {
        "budget": budget,
        "rush_used": sum(item["急补件数"] for item in part_summaries),
        "recovered_loss_yuan": round(recovered_cents/100, 2),
        "selections": selections,
        "part_plan": part_summaries,
        "skipped": skipped,
        "excluded": excluded,
    }


def _rush_row(row: PartsRequest, part: str, *, free_taken: int, rush_units: int) -> dict:
    loss = waiting_loss_cents(row)
    return {"claim": row.claim, "appliance": row.appliance, "part": part,
            "units": row.units, "现货抵扣": free_taken, "急补件数": rush_units,
            "换件成功率": round(1.0-row.risk, 4),
            "待料损失（元）": round(loss/100, 2),
            "挽回损失（元）": round(loss/100, 2)}
