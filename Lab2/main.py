"""Laboratory 2: capacitated transportation LP, HiGHS and independent checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import highspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

BASE = Path(__file__).resolve().parent
TOL = 1e-7
OPTIONS = {"solver": "simplex", "simplex_strategy": 1, "presolve": "on",
           "primal_feasibility_tolerance": 1e-9,
           "dual_feasibility_tolerance": 1e-9, "threads": 1, "random_seed": 10111}
INTERPRETATION = {
    "optimal": "Доказан минимум затрат при выполнении всего спроса.",
    "infeasible": "Полностью удовлетворить спрос при данных запасах и ёмкостях невозможно.",
    "unbounded": "Цель не ограничена; для данной модели с конечными границами это ошибка постановки.",
    "time_limit": "Лимит времени: доказательство оптимальности не получено.",
}


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate_data():
    """The draw order and PCG64 generator are part of the data specification."""
    rng = np.random.default_rng(10111)
    demand = rng.integers(18, 31, 6).tolist()
    stock = rng.integers(35, 55, 4).tolist()
    cost = rng.integers(20, 91, (4, 6)).tolist()
    capacity = rng.integers(12, 26, (4, 6)).tolist()
    return {"student": "Малышев Артём Вячеславович", "group": "Б24-517",
            "N": 11, "Q": 1, "Y": 26, "variant": 1, "seed": 10111,
            "generator": "NumPy default_rng / PCG64; demand[18,31), stock[35,55), cost[20,91), capacity[12,26); this draw order",
            "units": {"stock_demand_capacity_flow": "т/сутки", "cost": "сотен руб./т", "objective": "сотен руб./сутки"},
            "warehouse_labels": [f"S{i+1}" for i in range(4)],
            "shop_labels": [f"M{j+1}" for j in range(6)],
            "stock": stock, "demand": demand, "cost": cost, "capacity": capacity}


def arrays(data):
    return tuple(np.asarray(data[k], dtype=float) for k in ("stock", "demand", "cost", "capacity"))


def load_data(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["variant"] == 1 + ((17*data["N"] + 7*data["Q"] + data["Y"]) % 20) == 1
    assert data["seed"] == 10000 + 100*data["Q"] + data["N"] == 10111
    s, d, c, u = arrays(data)
    assert s.shape == (4,) and d.shape == (6,) and c.shape == u.shape == (4, 6)
    assert all(np.isfinite(a).all() and (a >= 0).all() for a in (s, d, c, u))
    return data


def build_model(data):
    s, d, c, u = arrays(data)
    # Warehouse inequalities followed by shop equalities; x is flattened rowwise.
    A = np.zeros((10, 24))
    for i in range(4):
        A[i, 6*i:6*(i+1)] = 1
    for j in range(6):
        A[4+j, j::6] = 1
    row_lower = np.r_[np.full(4, -highspy.kHighsInf), d]
    row_upper = np.r_[s, d]
    indices = np.concatenate([np.flatnonzero(row) for row in A]).astype(np.int32)
    starts = np.r_[0, np.cumsum(np.count_nonzero(A, axis=1))].astype(np.int32)
    values = A[A != 0]
    return c.ravel(), u.ravel(), row_lower, row_upper, starts, indices, values


def solve_model(data, log_path):
    log_path.write_text("", encoding="utf-8")
    h = highspy.Highs()
    for key, value in {**OPTIONS, "log_file": str(log_path), "log_to_console": False}.items():
        assert h.setOptionValue(key, value) == highspy.HighsStatus.kOk, key
    c, u, lower, upper, starts, indices, values = build_model(data)
    assert h.addVars(24, np.zeros(24), u) == highspy.HighsStatus.kOk
    assert h.changeColsCost(24, np.arange(24, dtype=np.int32), c) == highspy.HighsStatus.kOk
    assert h.addRows(10, lower, upper, len(values), starts, indices, values) == highspy.HighsStatus.kOk
    begin = perf_counter()
    run_status = h.run()
    elapsed = perf_counter() - begin
    model_status = h.getModelStatus()
    status_map = {highspy.HighsModelStatus.kOptimal: "optimal",
                  highspy.HighsModelStatus.kInfeasible: "infeasible",
                  highspy.HighsModelStatus.kUnbounded: "unbounded",
                  highspy.HighsModelStatus.kTimeLimit: "time_limit"}
    status = status_map.get(model_status, "other")
    result = {"status": status, "solver_status": h.modelStatusToString(model_status),
              "run_status": str(run_status), "interpretation": INTERPRETATION.get(status, "Требуется отдельная диагностика статуса."),
              "seconds": elapsed, "simplex_iterations": h.getInfo().simplex_iteration_count}
    if status == "optimal":
        sol = h.getSolution()
        result.update(objective=float(h.getObjectiveValue()),
                      flow=np.asarray(sol.col_value).reshape(4, 6).tolist(),
                      supply_dual=sol.row_dual[:4], demand_dual=sol.row_dual[4:],
                      bound_dual=np.asarray(sol.col_dual).reshape(4, 6).tolist())
    else:
        result.update(objective=None, flow=None)
    return result


def verify_solution(data, flow, objective):
    """Only raw data, NumPy and a numeric plan: no model matrix or solver object."""
    s, d, c, u = arrays(data)
    x = np.asarray(flow, dtype=float)
    assert x.shape == (4, 6) and np.isfinite(x).all()
    dispatched, delivered = x.sum(axis=1), x.sum(axis=0)
    remaining = s - dispatched
    node_residuals = np.r_[dispatched + remaining - s, delivered - d]
    bound_violation = float(max(0, np.max(-x), np.max(x-u), np.max(dispatched-s)))
    node_violation = float(np.max(np.abs(node_residuals)))
    recomputed = float(np.sum(c*x))
    objective_error = float(abs(recomputed - objective))
    nodes = [{"node": f"S{i+1}", "available": float(s[i]), "outflow": float(dispatched[i]),
              "remaining": float(remaining[i]), "balance_error": float(node_residuals[i])} for i in range(4)]
    nodes += [{"node": f"M{j+1}", "demand": float(d[j]), "inflow": float(delivered[j]),
               "balance_error": float(delivered[j]-d[j])} for j in range(6)]
    arcs = [{"from": f"S{i+1}", "to": f"M{j+1}", "flow": float(x[i,j]),
             "capacity": float(u[i,j]), "lower_violation": float(max(0, -x[i,j])),
             "upper_violation": float(max(0, x[i,j]-u[i,j]))} for i, j in itertools.product(range(4), range(6))]
    return {"passed": max(bound_violation, node_violation, objective_error) <= TOL,
            "tolerance": TOL, "max_bound_violation": bound_violation,
            "max_node_balance_error": node_violation, "recomputed_objective": recomputed,
            "objective_error": objective_error, "nodes": nodes, "arcs": arcs}


def verify_dual(data, result):
    s, d, c, u = arrays(data)
    x = np.asarray(result["flow"])
    a, b = np.asarray(result["supply_dual"]), np.asarray(result["demand_dual"])
    z = np.minimum(np.asarray(result["bound_dual"]), 0)
    reduced = c-a[:, None]-b[None, :]-z
    violation = float(max(0, np.max(a), np.max(z), np.max(-reduced)))
    dual_objective = float(a@s+b@d+np.sum(z*u))
    gap = float(abs(result["objective"]-dual_objective))
    comp = float(max(np.max(np.abs(a*(s-x.sum(axis=1)))),
                     np.max(np.abs(z*(u-x))), np.max(np.abs(reduced*x))))
    return {"passed": max(violation, gap, comp) <= TOL,
            "dual_objective": dual_objective, "duality_gap": gap,
            "max_dual_violation": violation, "max_complementarity_error": comp}


def infeasibility_cut(data):
    """Enumerate store subsets in the source/warehouses/stores/sink network."""
    s, d, _, u = arrays(data)
    best = None
    for bits in itertools.product((False, True), repeat=6):
        selected = np.array(bits)
        if not selected.any():
            continue
        contributions = np.minimum(s, u[:, selected].sum(axis=1))
        required = float(d[selected].sum())
        capacity = float(contributions.sum())
        if best is None or required-capacity > best["deficit"]:
            best = {"shops": [f"M{j+1}" for j in np.flatnonzero(selected)],
                    "required": required, "cut_capacity": capacity,
                    "warehouse_contributions": contributions.tolist(), "deficit": required-capacity}
    best["passed"] = bool(best["deficit"] > TOL)
    best["meaning"] = "For this shop subset, required delivery exceeds the capacity of all possible incoming supply."
    return best


def greedy(data):
    s, d, c, u = arrays(data)
    x = np.zeros_like(c)
    supply_left, demand_left = s.copy(), d.copy()
    begin = perf_counter()
    for k in sorted(range(24), key=lambda k: (c.ravel()[k], k)):
        i, j = divmod(k, 6)
        amount = min(supply_left[i], demand_left[j], u[i, j])
        x[i, j] = amount
        supply_left[i] -= amount
        demand_left[j] -= amount
    elapsed = perf_counter()-begin
    return {"flow": x.tolist(), "objective": float(np.sum(c*x)), "seconds": elapsed,
            "unserved_demand": float(np.maximum(demand_left, 0).sum())}


def scenario_inputs(data, base_flow):
    base_flow = np.asarray(base_flow)
    i, j = np.unravel_index(np.argmax(base_flow), base_flow.shape)
    # Primary key: maximum absolute flow; ties: smaller warehouse, then shop.
    _, _, _, u = arrays(data)
    active = np.where((u > 0) & (np.abs(base_flow-u) <= TOL), base_flow, -1)
    ai, aj = np.unravel_index(np.argmax(active), active.shape)
    assert active[ai, aj] >= 0, "No active arc for the overload experiment"
    failure = json.loads(json.dumps(data))
    failure["capacity"][i][j] = 0
    growth = json.loads(json.dumps(data))
    growth["demand"] = (np.asarray(data["demand"])*1.2).tolist()
    overload = json.loads(json.dumps(data))
    overload["capacity"][ai][aj] *= .8
    inputs = {"base": data, "failure": failure, "growth": growth, "overload": overload}
    changes = {"base": "Исходные условия",
               "failure": f"Отказ S{i+1}->M{j+1}: capacity {u[i,j]:g}->0",
               "growth": "Спрос всех магазинов +20%",
               "overload": f"Ёмкость S{ai+1}->M{aj+1} -20%: {u[ai,aj]:g}->{.8*u[ai,aj]:g}"}
    return inputs, changes, (int(i), int(j)), (int(ai), int(aj))


def verify_results(data, results):
    inputs, _, _, _ = scenario_inputs(data, results["scenarios"]["base"]["flow"])
    checks = {}
    for name, result in results["scenarios"].items():
        if result["status"] == "optimal":
            primal = verify_solution(inputs[name], result["flow"], result["objective"])
            dual = verify_dual(inputs[name], result)
            checks[name] = {"passed": primal["passed"] and dual["passed"], "primal": primal, "dual": dual}
        elif result["status"] == "infeasible":
            certificate = infeasibility_cut(inputs[name])
            checks[name] = {"passed": certificate["passed"], "cut_certificate": certificate}
        else:
            checks[name] = {"passed": False, "status": result["status"]}
    g = results["greedy"]
    checks["greedy"] = verify_solution(data, g["flow"], g["objective"])
    checks["all_passed"] = bool(all(check["passed"] for check in checks.values()))
    assert checks["all_passed"], "Independent verification failed"
    return checks


def plot_network(data, result, out):
    s, d, _, u = arrays(data)
    x = np.asarray(result["flow"])
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.8))
    for i, ax in enumerate(axes.ravel()):
        for j in range(6):
            end = (4., 5.-j)
            active = abs(x[i,j]-u[i,j]) <= TOL
            color = "#8f351e" if active else ("#244d65" if x[i,j] > TOL else "#777777")
            ax.add_patch(FancyArrowPatch((0,2.5), end, arrowstyle="->", mutation_scale=8,
                                        shrinkA=16, shrinkB=13, color=color, linewidth=1.1))
            px, py = 2.45, 2.5 + .6125*(end[1]-2.5)
            ax.text(px, py, f"{x[i,j]:g}/{u[i,j]:g}", fontsize=9, ha="center", va="center",
                    color=color, bbox=dict(facecolor="white", edgecolor="none", pad=.5))
            ax.scatter(*end, s=340, facecolor="white", edgecolor="#333333", zorder=4)
            ax.text(*end, f"M{j+1}", fontsize=9, ha="center", va="center", zorder=5)
        ax.scatter(0, 2.5, s=540, facecolor="white", edgecolor="#333333", zorder=4)
        ax.text(0, 2.5, f"S{i+1}", fontsize=10, ha="center", va="center", zorder=5)
        ax.set_title(f"Склад {i+1}: {x[i].sum():g} из {s[i]:g}", fontsize=10)
        ax.set(xlim=(-.55,4.45), ylim=(-.5,5.5))
        ax.axis("off")
    fig.suptitle("Поток / ёмкость, т/сутки\nM1–M6 в панелях — одни и те же магазины", fontsize=10)
    fig.tight_layout(rect=(0,0,1,.92))
    fig.savefig(out/"network_base.pdf", bbox_inches="tight")
    fig.savefig(out/"network_base.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def tex_num(value):
    if abs(value) < 1e-10:
        value = 0
    return f"{value:.6g}".replace(".", "{,}")


def latex_table(path, columns, header, rows):
    body = [r"\begin{center}", r"\begin{tabular}{@{}"+columns+r"@{}}", r"\toprule",
            " & ".join(header)+r"\\", r"\midrule"]
    body += [" & ".join(map(str, row))+r"\\" for row in rows]
    body += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    path.write_text("\n".join(body)+"\n", encoding="utf-8")


def report(data, results, checks, out):
    inputs, changes, failed_arc, overloaded_arc = scenario_inputs(data, results["scenarios"]["base"]["flow"])
    base = results["scenarios"]["base"]
    s, d, c, u = arrays(data)
    x = np.asarray(base["flow"])
    scenario_rows = []
    for name, result in results["scenarios"].items():
        ss, dd, cc, uu = arrays(inputs[name])
        csv_rows = []
        if result["flow"] is not None:
            xx, zz = np.asarray(result["flow"]), np.minimum(result["bound_dual"],0)
            for i, j in itertools.product(range(4), range(6)):
                csv_rows.append({"warehouse": f"S{i+1}", "shop": f"M{j+1}", "flow": float(xx[i,j]),
                                 "capacity": float(uu[i,j]), "unit_cost": float(cc[i,j]),
                                 "total_cost": float(cc[i,j]*xx[i,j]),
                                 "saturated": bool(abs(xx[i,j]-uu[i,j]) <= TOL and uu[i,j] > 0),
                                 "capacity_shadow": float(zz[i,j])})
        write_csv(out/f"solution_{name}.csv", csv_rows,
                  ["warehouse","shop","flow","capacity","unit_cost","total_cost","saturated","capacity_shadow"])
        primal = checks[name].get("primal", {})
        scenario_rows.append({"scenario": name, "change": changes[name], "status": result["status"],
                              "objective": result["objective"],
                              "change_vs_base": None if result["objective"] is None else result["objective"]-base["objective"],
                              "simplex_iterations": result["simplex_iterations"], "seconds": result["seconds"],
                              "independent_check": checks[name]["passed"],
                              "max_balance_error": primal.get("max_node_balance_error"),
                              "certified_shortfall": checks[name].get("cut_certificate",{}).get("deficit",0)})
    write_csv(out/"scenarios.csv", scenario_rows)
    node_rows = []
    for i in range(4):
        node_rows.append({"node":f"S{i+1}","available_or_demand":float(s[i]),"outflow_or_inflow":float(x[i].sum()),
                          "unshipped_stock":float(s[i]-x[i].sum()),"shadow":base["supply_dual"][i]})
    for j in range(6):
        node_rows.append({"node":f"M{j+1}","available_or_demand":float(d[j]),"outflow_or_inflow":float(x[:,j].sum()),
                          "unshipped_stock":0,"shadow":base["demand_dual"][j]})
    write_csv(out/"nodes_base.csv", node_rows)
    g = results["greedy"]
    write_csv(out/"solution_greedy.csv", [{"warehouse":f"S{i+1}","shop":f"M{j+1}","flow":g["flow"][i][j]}
              for i,j in itertools.product(range(4),range(6))])
    gap = (g["objective"]-base["objective"])/base["objective"]*100 if checks["greedy"]["passed"] else None
    write_csv(out/"heuristic.csv", [{"method":"HiGHS","feasible":True,"objective":base["objective"],"gap_percent":0,"seconds":base["seconds"]},
                                   {"method":"cheapest_first","feasible":checks["greedy"]["passed"],"objective":g["objective"] if gap is not None else None,"gap_percent":gap,"seconds":g["seconds"]}])
    active = [(i,j) for i,j in itertools.product(range(4),range(6)) if abs(x[i,j]-u[i,j]) <= TOL]
    latex_table(out/"input_table.tex", "c"+"c"*7,
                [r"$i\backslash j$"]+[str(j+1) for j in range(6)]+[r"$s_i$"],
                [[str(i+1)]+[f"{c[i,j]:g}/{u[i,j]:g}" for j in range(6)]+[tex_num(s[i])] for i in range(4)]
                +[[r"$d_j$"]+[tex_num(v) for v in d]+["---"]])
    latex_table(out/"flow_table.tex", "c"+"c"*8,
                [r"$i\backslash j$"]+[str(j+1) for j in range(6)]+["Отгрузка","Остаток"],
                [[str(i+1)]+[tex_num(v) for v in x[i]]+[tex_num(x[i].sum()),tex_num(s[i]-x[i].sum())] for i in range(4)]
                +[["Получено"]+[tex_num(v) for v in x.sum(axis=0)]+[tex_num(x.sum()),tex_num(s.sum()-x.sum())]])
    latex_table(out/"active_table.tex", "ccc", ["Дуга",r"$x_{ij}=u_{ij}$",r"$z_{ij}$"],
                [[f"$S_{i+1}\\to M_{j+1}$",tex_num(u[i,j]),tex_num(base["bound_dual"][i][j])] for i,j in active])
    ru_names={"base":"Базовый","failure":"Отказ дуги","growth":"Спрос +20\\%","overload":"Ёмкость −20\\%"}
    latex_table(out/"scenario_table.tex", "llrrr", ["Сценарий","Статус",r"$C$",r"$\Delta C$","Итерации"],
                [[ru_names[r["scenario"]],r["status"],"---" if r["objective"] is None else tex_num(r["objective"]),
                  "---" if r["change_vs_base"] is None else tex_num(r["change_vs_base"]),str(r["simplex_iterations"])] for r in scenario_rows])
    macros={"BaseCost":base["objective"],"SupplyTotal":s.sum(),"DemandTotal":d.sum(),
            "GrowthDemand":np.sum(inputs['growth']['demand']),"FailureCost":results['scenarios']['failure']['objective'],
            "OverloadCost":results['scenarios']['overload']['objective'],"GreedyCost":g['objective'],"GapPercent":round(gap,2),
            "Shortfall":checks['growth'].get('cut_certificate',{}).get('deficit',0),
            "OldCapacity":u[overloaded_arc],"NewCapacity":.8*u[overloaded_arc],
            "BaseMillis":round(base['seconds']*1000,3),"GreedyMillis":round(g['seconds']*1000,3)}
    text="\n".join(r"\newcommand{"+"\\"+name+"}{"+tex_num(value)+"}" for name,value in macros.items())
    text += "\n"+r"\newcommand{\ChangedRoute}{$S_{"+str(failed_arc[0]+1)+r"}\to M_{"+str(failed_arc[1]+1)+r"}$}"
    text += "\n"+r"\newcommand{\SupplyDual}{$("+",".join(tex_num(v) for v in base['supply_dual'])+r")$}"
    text += "\n"+r"\newcommand{\DemandDual}{$("+",".join(tex_num(v) for v in base['demand_dual'])+r")$}"
    (out/"numbers.tex").write_text(text+"\n",encoding="utf-8")
    plot_network(data, base, out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate-data", action="store_true", help="Explicitly recreate data.json using seed 10111")
    parser.add_argument("--verify-only", action="store_true", help="Check saved plans using NumPy without starting the solver")
    args=parser.parse_args()
    data_path=BASE/"data.json"
    if args.regenerate_data:
        dump_json(data_path,generate_data())
    data=load_data(data_path)
    out=BASE/"outputs";out.mkdir(exist_ok=True)
    digest=hashlib.sha256(data_path.read_bytes()).hexdigest()
    if args.verify_only:
        results=json.loads((out/"results.json").read_text(encoding="utf-8"))
        assert results["metadata"]["data_sha256"] == digest, "Data differs from the saved run"
        checks=verify_results(data,results)
        dump_json(out/"verification.json",checks)
        print("PASS: saved Lab2 plans, all nodes/arcs, costs, duals, greedy and infeasibility cut")
        return
    base=solve_model(data,out/"solver_base.log")
    assert base["status"]=="optimal",base["interpretation"]
    inputs, changes, _, _=scenario_inputs(data,base["flow"])
    scenarios={"base":base}
    for name in ("failure","growth","overload"):
        scenarios[name]=solve_model(inputs[name],out/f"solver_{name}.log")
    results={"metadata":{"Python":platform.python_version(),"HiGHS":highspy.Highs().version(),
                          "NumPy":np.__version__,"SciPy":version("scipy"),"Matplotlib":matplotlib.__version__,
                          "data_sha256":digest,"options":OPTIONS,"tolerance":TOL},
             "scenarios":scenarios,"greedy":greedy(data),"scenario_changes":changes}
    checks=verify_results(data,results)
    dump_json(out/"results.json",results)
    dump_json(out/"verification.json",checks)
    report(data,results,checks,out)
    for name,result in scenarios.items():
        print(f"{name}: {result['status']}; objective={result['objective']}; independent_check={checks[name]['passed']}")
    print(f"greedy: objective={results['greedy']['objective']}; feasible={checks['greedy']['passed']}")
    print("PASS: Lab2 complete")


if __name__=="__main__":
    main()
