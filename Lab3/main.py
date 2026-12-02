"""Facility-location experiment: HiGHS solutions and independent NumPy checks."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter

import highspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
TOL = 1e-7
FORMS = ("strong", "aggregate", "large_m")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate_instance(m, n, seed):
    """Fixed generation order and distributions; all monetary coefficients per day."""
    rng = np.random.default_rng(seed)
    warehouses = rng.uniform(0, 100, (m, 2))
    clients = rng.uniform(0, 100, (n, 2))
    demand = rng.integers(8, 19, n)
    capacity = np.ceil(demand.sum() * 1.65 / m * rng.uniform(.8, 1.2, m))
    fixed = rng.integers(90, 221, m)
    distance = np.linalg.norm(warehouses[:, None, :] - clients[None, :, :], axis=2)
    cost = np.round(1 + .12 * distance, 2)
    return dict(seed=seed, m=m, n=n, demand=demand.tolist(), capacity=capacity.tolist(),
                fixed_cost=fixed.tolist(), transport_cost=cost.tolist(),
                warehouse_coordinates=np.round(warehouses, 4).tolist(),
                client_coordinates=np.round(clients, 4).tolist())


def generate_data(path):
    data = dict(variant=dict(N=11, Q=1, Y=26, V=1, seed=10111),
                units=dict(flow="t/day", capacity="t/day", fixed_cost="money/day",
                           transport_cost="money/t", coordinates="synthetic coordinate units"),
                generator=dict(numpy_rng="default_rng/PCG64", seed=10111,
                    order="warehouse coordinates, client coordinates, demand, capacity factor, fixed cost",
                    coordinates="U[0,100)", demand="integers [8,19)",
                    capacity="ceil(1.65*sum(demand)/m*U[0.8,1.2))",
                    fixed_cost="integers [90,221)", transport_cost="round(1+0.12*Euclidean distance,2)"),
                base=generate_instance(6, 8, 10111),
                scenarios=[dict(name="base", capacity_factor=1., demand_factor=1.),
                           dict(name="scarce", capacity_factor=.8, demand_factor=1.),
                           dict(name="stress", capacity_factor=.8, demand_factor=1.2)],
                scale=[dict(m=m, n=int(np.ceil(4*m/3)), seed=10111+1000*m)
                       for m in (10, 20, 40)],
                solver=dict(time_limit=20., mip_rel_gap=1e-8, threads=1, random_seed=10111,
                            presolve="on", lp_algorithm="simplex", large_m_multiplier=1000.))
    write_json(path, data)
    for spec in data["scale"]:
        write_json(path.parent/"data"/f"scale_{spec['m']}.json",generate_instance(**spec))
    return data


def load_data(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["variant"] == dict(N=11, Q=1, Y=26, V=1, seed=10111)
    assert data["base"]["m"] >= 6 and data["base"]["n"] >= 8
    for spec in data["scale"]:
        source=path.parent/"data"/f"scale_{spec['m']}.json"
        if not source.exists():
            raise FileNotFoundError(f"{source} is missing; run main.py --generate explicitly")
    return data


def scenario(base, spec):
    result = dict(base)
    result["capacity"] = (np.array(base["capacity"]) * spec["capacity_factor"]).tolist()
    result["demand"] = (np.array(base["demand"]) * spec["demand_factor"]).tolist()
    result["name"] = spec["name"]
    return result


def arrays(data):
    return tuple(np.asarray(data[key], dtype=float) for key in
                 ("demand", "capacity", "fixed_cost", "transport_cost"))


def build_model(data, form, integer, multiplier=1000., fixed_y=None):
    d, k, fixed, cost = arrays(data)
    m, n = cost.shape
    nx = m*n
    row_i, col_i, values, lower, upper = [], [], [], [], []

    def row(columns, coefficients, lo=-highspy.kHighsInf, hi=highspy.kHighsInf):
        index = len(lower)
        columns, coefficients = list(columns), list(coefficients)
        row_i.extend([index]*len(columns)); col_i.extend(columns); values.extend(coefficients)
        lower.append(lo); upper.append(hi)

    for j in range(n):
        row(range(j, nx, n), np.ones(m), d[j], d[j])
    for i in range(m):
        ids = list(range(i*n, (i+1)*n))
        row(ids, np.ones(n), hi=k[i])  # Physical capacity is retained in every formulation.
        big_m = min(k[i], d.sum()) * (multiplier if form == "large_m" else 1.)
        row(ids + [nx+i], [1.]*n + [-big_m], hi=0.)
        if form == "strong":
            for j in range(n):
                row([i*n+j, nx+i], [1., -min(k[i], d[j])], hi=0.)
    matrix = csr_matrix((values, (row_i, col_i)), shape=(len(lower), nx+m))
    lp = highspy.HighsLp()
    lp.num_col_ = nx+m; lp.num_row_ = len(lower)
    lp.col_cost_ = np.r_[cost.ravel(), fixed]
    lp.col_lower_ = np.zeros(nx+m)
    lp.col_upper_ = np.r_[np.full(nx, highspy.kHighsInf), np.ones(m)]
    if fixed_y is not None:
        lp.col_lower_ = np.r_[np.zeros(nx), fixed_y]
        lp.col_upper_ = np.r_[np.full(nx, highspy.kHighsInf), fixed_y]
    lp.row_lower_ = np.asarray(lower); lp.row_upper_ = np.asarray(upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = matrix.indptr.astype(np.int32)
    lp.a_matrix_.index_ = matrix.indices.astype(np.int32)
    lp.a_matrix_.value_ = matrix.data
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kContinuous]*nx + [highspy.HighsVarType.kInteger]*m
    return lp


def solve(data, form, integer, options, log_path=None, fixed_y=None):
    model = build_model(data, form, integer, options["large_m_multiplier"], fixed_y)
    h = highspy.Highs()
    for name, value in dict(output_flag=log_path is not None, log_to_console=False,
            threads=options["threads"], random_seed=options["random_seed"], presolve="on",
            time_limit=options["time_limit"], mip_rel_gap=options["mip_rel_gap"],
            primal_feasibility_tolerance=1e-8, dual_feasibility_tolerance=1e-8,
            mip_feasibility_tolerance=TOL).items():
        assert h.setOptionValue(name, value) == highspy.HighsStatus.kOk
    if not integer: h.setOptionValue("solver", "simplex")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # HiGHS appends logs; remove only this known output file before a repeat run.
        if log_path.exists(): log_path.unlink()
        h.setOptionValue("log_file", str(log_path))
    h.passModel(model)
    start = perf_counter(); h.run(); elapsed = perf_counter()-start
    status = h.modelStatusToString(h.getModelStatus())
    info, solution = h.getInfo(), h.getSolution()
    feasible = bool(solution.value_valid)
    result = dict(formulation=form, kind="MILP" if integer else "LP", status=status,
        seconds=elapsed, highs_seconds=h.getRunTime(), rows=model.num_row_, columns=model.num_col_,
        nonzeros=len(model.a_matrix_.value_), feasible=feasible,
        objective=float(info.objective_function_value) if feasible else None,
        mip_gap=float(info.mip_gap) if integer and feasible else None,
        mip_dual_bound=float(info.mip_dual_bound) if integer and feasible else None,
        nodes=int(info.mip_node_count) if integer else 0,
        simplex_iterations=int(info.simplex_iteration_count), seed=data["seed"])
    if feasible:
        m, n = data["m"], data["n"]
        vector = np.asarray(solution.col_value)
        result["x"] = vector[:m*n].reshape(m, n).tolist()
        result["y"] = vector[m*n:].tolist()
        result["opened"] = [i+1 for i, y in enumerate(result["y"]) if y > .5]
        result["fractional_y"] = {str(i+1):y for i,y in enumerate(result["y"]) if TOL < y < 1-TOL}
        result["check"] = verify(data, result["x"], result["y"], result["objective"],
                                  integer, form, options["large_m_multiplier"])
        assert result["check"]["passed"], result["check"]
    return result


def verify(data, x, y, objective, integer, form="strong", multiplier=1000.):
    """Independent domain equations; no model matrix or solver object is used."""
    d, k, fixed, cost = arrays(data)
    x, y = np.asarray(x), np.asarray(y)
    supply = x.sum(axis=1)
    big_m = np.minimum(k, d.sum()) * (multiplier if form == "large_m" else 1.)
    checks = dict(demand_max_abs=float(np.max(np.abs(x.sum(axis=0)-d))),
        physical_capacity_max_excess=float(max(0., np.max(supply-k))),
        aggregate_big_m_max_excess=float(max(0., np.max(supply-big_m*y))),
        disaggregated_big_m_max_excess=float(max(0., np.max(x-np.minimum(k[:,None],d[None,:])*y[:,None]))),
        lower_bound_max_excess=float(max(0., -np.min(x), -np.min(y))),
        upper_y_max_excess=float(max(0., np.max(y-1))),
        integrality_max_abs=float(np.max(np.abs(y-np.rint(y)))),
        objective_recomputed=float(np.sum(cost*x)+fixed@y))
    checks["objective_abs_error"] = abs(checks["objective_recomputed"]-objective)
    required = ["demand_max_abs", "physical_capacity_max_excess", "aggregate_big_m_max_excess",
                "lower_bound_max_excess", "upper_y_max_excess", "objective_abs_error"]
    if form == "strong" or integer: required.append("disaggregated_big_m_max_excess")
    if integer: required.append("integrality_max_abs")
    checks.update(tolerance=TOL, required_checks=required,
        passed=bool(all(checks[name] <= TOL for name in required)),
        demand_residuals=(x.sum(axis=0)-d).tolist(), capacity_slacks=(k-supply).tolist(),
        aggregate_big_m_slacks=(big_m*y-supply).tolist())
    return checks


def greedy(data):
    start = perf_counter()
    d, k, fixed, cost = arrays(data)
    m, n = cost.shape
    # Open in ascending fixed cost per tonne plus mean route cost, until capacity suffices.
    order = np.argsort(fixed/k+cost.mean(axis=1), kind="stable")
    y = np.zeros(m)
    for i in order:
        y[i] = 1
        if k@y >= d.sum()-TOL: break
    remaining_demand, remaining_capacity = d.copy(), k*y
    x = np.zeros((m, n))
    for i,j in sorted(itertools.product(range(m),range(n)), key=lambda ij:(cost[ij],ij)):
        amount = min(remaining_capacity[i],remaining_demand[j])
        x[i,j] += amount; remaining_capacity[i] -= amount; remaining_demand[j] -= amount
    value = float(np.sum(cost*x)+fixed@y)
    elapsed = perf_counter()-start
    check = verify(data,x,y,value,True)
    assert check["passed"], check
    return dict(objective=value, seconds=elapsed, opened=(np.flatnonzero(y)+1).tolist(),
                x=x.tolist(), y=y.tolist(), check=check)


def export_solution(name, data, result):
    if not result["feasible"]: return
    d,k,fixed,cost = arrays(data)
    rows = [dict(variable="y", warehouse=i+1, client="", value=y, unit="binary/opening share",
                 objective_coefficient=fixed[i]) for i,y in enumerate(result["y"])]
    rows += [dict(variable="x", warehouse=i+1, client=j+1, value=result["x"][i][j], unit="t/day",
                  objective_coefficient=cost[i,j]) for i,j in itertools.product(range(data["m"]),range(data["n"]))]
    write_csv(ROOT/"results"/f"solution_{name}.csv", rows)


def enumerate_open_sets(data, options):
    records = []
    for bits in itertools.product((0,1),repeat=data["m"]):
        if np.dot(data["capacity"],bits) < sum(data["demand"])-TOL:
            records.append(dict(y=bits, status="infeasible: capacity sum", objective=None)); continue
        r = solve(data,"strong",False,options,fixed_y=np.array(bits))
        assert r["status"] == "Optimal"
        records.append(dict(y=bits,status=r["status"],objective=r["objective"],checked=r["check"]["passed"]))
    feasible = [r for r in records if r["objective"] is not None]
    best = min(feasible,key=lambda r:r["objective"])
    return dict(total_sets=len(records),feasible_sets=len(feasible),best=best,sets=records)


def summary_row(name,data,lp,mip,heuristic):
    optimal = mip["status"] == "Optimal"
    return dict(case=name,seed=data["seed"],warehouses=data["m"],clients=data["n"],
        total_demand=sum(data["demand"]),total_capacity=sum(data["capacity"]),
        lp_objective=lp["objective"],mip_objective=mip["objective"],mip_status=mip["status"],
        lp_relative_excess_percent=100*(mip["objective"]-lp["objective"])/mip["objective"],
        exact_integrality_gap=optimal,mip_gap=mip["mip_gap"],mip_dual_bound=mip["mip_dual_bound"],
        nodes=mip["nodes"],lp_seconds=lp["seconds"],mip_seconds=mip["seconds"],
        opened=";".join(map(str,mip["opened"])),greedy_opened=";".join(map(str,heuristic["opened"])),
        greedy_objective=heuristic["objective"],greedy_seconds=heuristic["seconds"],
        greedy_excess_percent=100*(heuristic["objective"]-mip["objective"])/mip["objective"])


def figures(scale_rows):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10})
    fig, axes = plt.subplots(1,2,figsize=(9,3.2))
    sizes = [r["warehouses"] for r in scale_rows]
    axes[0].plot(sizes,[r["mip_seconds"] for r in scale_rows],"o-",label="MILP")
    axes[0].plot(sizes,[r["lp_seconds"] for r in scale_rows],"s--",label="LP")
    axes[0].set(xlabel="Warehouse candidates",ylabel="Measured solve time, s")
    axes[0].legend()
    axes[1].plot(sizes,[r["lp_relative_excess_percent"] for r in scale_rows],"o-",label="(incumbent - LP) / incumbent")
    axes[1].plot(sizes,[100*r["mip_gap"] for r in scale_rows],"s--",label="HiGHS MIP gap")
    axes[1].set(xlabel="Warehouse candidates",ylabel="Gap, %")
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(ROOT/"results"/"scaling.png",dpi=180); plt.close(fig)


def report_tables(data, results, scenario_rows, formulation_rows, scale_rows):
    """Numerical report fragments are regenerated from this exact run."""
    def number(value, digits=2):
        if abs(value) < 5e-8: value=0.
        if abs(value-round(value)) < 1e-7: return str(round(value))
        return f"{value:.{digits}f}"
    def table(headers,rows,columns):
        return "\\begin{center}\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}"+columns+"@{}}\n\\toprule\n"+ \
            " & ".join(headers)+r"\\"+"\n\\midrule\n"+ \
            "\n".join(" & ".join(map(str,row))+r"\\" for row in rows)+ \
            "\n\\bottomrule\n\\end{tabular}\n\\end{center}"
    commands={}
    commands["CostTable"]=table([r"$i\backslash j$"]+[str(j) for j in range(1,9)],
        [[i+1]+[number(v) for v in row] for i,row in enumerate(data["base"]["transport_cost"])],"c"+"r"*8)
    commands["ParameterTable"]=table(["Склад"]+list(map(str,range(1,7))),
        [[r"$K_i$, т/сутки"]+list(map(number,data["base"]["capacity"])),
         [r"$a_i$, ден. ед./сутки"]+list(map(number,data["base"]["fixed_cost"]))],"l"+"r"*6)
    for kind,label in [("lp","Lp"),("mip","Mip")]:
        result=results["scenarios"]["base"][kind]
        commands[label+"FlowTable"]=table(["Склад",r"$y_i$"]+[rf"$x_{{i{j}}}$" for j in range(1,9)],
            [[i+1,number(result["y"][i],4)]+[number(v,4) for v in row]
             for i,row in enumerate(result["x"])],"cc"+"r"*8)
    names={"base":"Базовый","scarce":"Дефицитный","stress":"Стрессовый"}
    commands["ScenarioTable"]=table(["Сценарий",r"$\sum d_j$",r"$\sum K_i$","Открыты",r"$z_{LP}$",r"$z_{IP}$"],
        [[names[r["case"]],number(r["total_demand"]),number(r["total_capacity"]),r["opened"].replace(";",","),
          number(r["lp_objective"],3),number(r["mip_objective"],3)] for r in scenario_rows],"lrrlrr")
    commands["GreedyTable"]=table(["Сценарий","Открыты",r"$z_G$",r"$g_G$, \%",r"$t_G$, мс",r"$t_{IP}$, мс"],
        [[names[r["case"]],r["greedy_opened"].replace(";",","),number(r["greedy_objective"],3),
          number(r["greedy_excess_percent"],3),number(1000*r["greedy_seconds"],3),
          number(1000*r["mip_seconds"],3)] for r in scenario_rows],"llrrrr")
    commands["ScaleTable"]=table([r"$m$",r"$n$","Seed",r"$z_{IP}$",r"$g_{LP}$, \%","Узлы",r"$t_{LP}$, с",r"$t_{IP}$, с"],
        [[r["warehouses"],r["clients"],r["seed"],number(r["mip_objective"]),number(r["lp_relative_excess_percent"],3),
          r["nodes"],number(r["lp_seconds"],4),number(r["mip_seconds"],4)] for r in scale_rows],"rrrrrrrr")
    form_names={"strong":"S: усиленная","aggregate":"A: агрегатная","large_m":"L: большой M"}
    commands["FormulationTable"]=table(["Форма",r"$z_{LP}$",r"$g_{LP}$, \%",r"$t_{LP}$, мс",r"$t_{IP}$, мс","Узлы"],
        [[form_names[r["formulation"]],number(r["lp_objective"],3),number(r["lp_gap_percent"],3),
          number(1000*r["lp_seconds"],3),number(1000*r["mip_seconds"],3),r["nodes"]] for r in formulation_rows],"lrrrrr")
    commands["ModelSizeTable"]=table(["Форма","Переменные","Бинарные","Строки","Ненулевые",r"$\max|A_{uv}|$"],
        [[form_names[r["formulation"]],r["columns"],6,r["rows"],r["nonzeros"],number(r["max_coefficient"])]
         for r in formulation_rows],"lrrrrr")
    base=results["scenarios"]["base"]
    values=dict(BaseLp=number(base["lp"]["objective"],6),BaseMip=number(base["mip"]["objective"],6),
        BaseGap=number(scenario_rows[0]["lp_relative_excess_percent"],6),BaseNodes=str(base["mip"]["nodes"]),
        EnumFeasible=str(results["enumeration"]["feasible_sets"]),
        BaseFixed=number(np.array(data["base"]["fixed_cost"])@np.array(base["mip"]["y"])),
        BaseTransport=number(np.sum(np.array(data["base"]["transport_cost"])*np.array(base["mip"]["x"]))))
    for name, value in values.items(): commands[name]=value
    text="% Generated by main.py from the current results; do not edit numerical tables.\n"
    text+="\n".join("\\newcommand{\\"+name+"}{"+value+"}" for name,value in commands.items())
    (ROOT/"results"/"tables.tex").write_text(text+"\n",encoding="utf-8")


def run(data):
    options=data["solver"]
    results=dict(versions=dict(python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,highspy=highspy.Highs().version(),matplotlib=matplotlib.__version__),
        variant=data["variant"],options=options,scenarios={},formulations={},scale={})
    scenario_rows=[]
    for spec in data["scenarios"]:
        instance=scenario(data["base"],spec); name=spec["name"]
        lp=solve(instance,"strong",False,options,ROOT/"logs"/f"{name}_strong_lp.log")
        mip=solve(instance,"strong",True,options,ROOT/"logs"/f"{name}_strong_mip.log")
        assert lp["status"]=="Optimal" and mip["status"]=="Optimal"
        heuristic=greedy(instance)
        results["scenarios"][name]=dict(data=instance,lp=lp,mip=mip,greedy=heuristic)
        scenario_rows.append(summary_row(name,instance,lp,mip,heuristic))
        export_solution(f"{name}_strong_lp",instance,lp); export_solution(f"{name}_strong_mip",instance,mip)
        print(name,mip["status"],round(mip["objective"],6),"open",mip["opened"],flush=True)
    base=data["base"]
    formulation_rows=[]
    for form in FORMS:
        if form=="strong":
            lp,mip=results["scenarios"]["base"]["lp"],results["scenarios"]["base"]["mip"]
        else:
            lp=solve(base,form,False,options,ROOT/"logs"/f"base_{form}_lp.log")
            mip=solve(base,form,True,options,ROOT/"logs"/f"base_{form}_mip.log")
        assert lp["status"]=="Optimal" and mip["status"]=="Optimal"
        results["formulations"][form]=dict(lp=lp,mip=mip)
        export_solution(f"base_{form}_lp",base,lp); export_solution(f"base_{form}_mip",base,mip)
        formulation_rows.append(dict(formulation=form,lp_objective=lp["objective"],mip_objective=mip["objective"],
            lp_gap_percent=100*(mip["objective"]-lp["objective"])/mip["objective"],
            lp_seconds=lp["seconds"],mip_seconds=mip["seconds"],nodes=mip["nodes"],
            mip_gap=mip["mip_gap"],dual_bound=mip["mip_dual_bound"],status=mip["status"],
            rows=mip["rows"],columns=mip["columns"],nonzeros=mip["nonzeros"],
            max_coefficient=max(base["capacity"])*(1000 if form=="large_m" else 1)))
    enumeration=enumerate_open_sets(base,options)
    results["enumeration"]=enumeration
    for form in FORMS:
        assert abs(results["formulations"][form]["mip"]["objective"]-enumeration["best"]["objective"])<=TOL
    assert results["formulations"]["strong"]["lp"]["objective"] >= results["formulations"]["aggregate"]["lp"]["objective"]-TOL
    assert results["formulations"]["aggregate"]["lp"]["objective"] >= results["formulations"]["large_m"]["lp"]["objective"]-TOL
    scale_rows=[]
    for spec in data["scale"]:
        name=f"scale_{spec['m']}"
        instance=json.loads((ROOT/"data"/f"{name}.json").read_text(encoding="utf-8"))
        assert all(instance[key]==spec[key] for key in ("m","n","seed"))
        lp=solve(instance,"strong",False,options,ROOT/"logs"/f"{name}_lp.log")
        mip=solve(instance,"strong",True,options,ROOT/"logs"/f"{name}_mip.log")
        assert lp["status"]=="Optimal" and mip["feasible"]
        heuristic=greedy(instance)
        results["scale"][name]=dict(data=instance,lp=lp,mip=mip,greedy=heuristic)
        scale_rows.append(summary_row(name,instance,lp,mip,heuristic))
        export_solution(f"{name}_lp",instance,lp); export_solution(f"{name}_mip",instance,mip)
        print(name,mip["status"],"seconds",round(mip["seconds"],3),"gap",mip["mip_gap"],flush=True)
    write_csv(ROOT/"results"/"scenarios.csv",scenario_rows)
    write_csv(ROOT/"results"/"formulations.csv",formulation_rows)
    write_csv(ROOT/"results"/"scaling.csv",scale_rows)
    figures(scale_rows)
    report_tables(data,results,scenario_rows,formulation_rows,scale_rows)
    write_json(ROOT/"results"/"results.json",results)
    write_json(ROOT/"results"/"verification.json",dict(tolerance=TOL,
        scenarios={name:{key:item[key]["check"] for key in ("lp","mip","greedy")} for name,item in results["scenarios"].items()},
        formulations={name:{key:item[key]["check"] for key in ("lp","mip")} for name,item in results["formulations"].items()},
        scaling={name:{key:item[key]["check"] for key in ("lp","mip","greedy")} for name,item in results["scale"].items()},
        enumeration=enumeration))
    print("PASS: independent domain checks, 64 opening sets, equivalent MILPs, LP-bound ordering",flush=True)
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate",action="store_true",help="regenerate the documented data.json")
    args=parser.parse_args()
    path=ROOT/"data.json"
    if args.generate: generate_data(path)
    if not path.exists(): parser.error("data.json is missing; run once with --generate")
    run(load_data(path))
