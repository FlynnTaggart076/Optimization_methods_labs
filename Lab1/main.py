"""Production LP, HiGHS solution and independent NumPy certificates.

Run: python Lab1/main.py  (paths are relative to this file).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import highspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
TOL = 1e-7
STATUS_MEANING = {
    "Optimal": "Найден оптимум; допустимость и значение цели проверяются отдельно.",
    "Infeasible": "Ограничения несовместны; допустимого производственного плана нет.",
    "Unbounded": "Целевая функция не ограничена; требуется проверить ограничения модели.",
    "Time limit reached": "Лимит времени исчерпан; оптимальность не установлена.",
}


def generate_data() -> dict:
    """Fixed generation order, without selecting instances by their solutions."""
    n, q, year = 11, 1, 26
    seed = 10000 + 100 * q + n
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 7, size=(4, 5))
    a[2, 0] = 0
    a[3, 1] = 0
    profit = rng.integers(30, 71, size=5)
    capacity = np.array([180, 160, 200, 190]) + rng.integers(-15, 16, size=4)
    demand = rng.integers(20, 51, size=5)
    return {
        "student": "Малышев Артём Вячеславович", "group": "Б24-517",
        "N": n, "Q": q, "Y": year,
        "variant": 1 + ((17 * n + 7 * q + year) % 20), "seed": seed,
        "horizon": "месяц", "quantity_unit": "условная партия",
        "profit_unit": "тыс. руб./партию", "resource_unit": "станко-час",
        "products": ["Вал", "Втулка", "Фланец", "Кронштейн", "Корпус"],
        "machines": ["Токарный", "Фрезерный", "Сверлильный", "Шлифовальный"],
        "hours_per_batch": a.tolist(), "profit_per_batch": profit.tolist(),
        "capacity_hours": capacity.tolist(), "demand_batches": demand.tolist(),
        "generation": "default_rng(seed): A~integers(1,7,(4,5)); A[2,0]=A[3,1]=0; "
                      "c~integers(30,71,5); b=[180,160,200,190]+integers(-15,16,4); "
                      "d~integers(20,51,5). Верхние границы диапазонов RNG не включаются.",
    }


def load_data(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    a = np.asarray(data["hours_per_batch"], dtype=float)
    b = np.asarray(data["capacity_hours"], dtype=float)
    c = np.asarray(data["profit_per_batch"], dtype=float)
    d = np.asarray(data["demand_batches"], dtype=float)
    if a.shape != (4, 5) or b.shape != (4,) or c.shape != (5,) or d.shape != (5,):
        raise ValueError("Expected exactly four machines and five products.")
    if not all(np.isfinite(v).all() for v in (a, b, c, d)):
        raise ValueError("Data must be finite.")
    if min(a.min(), b.min(), c.min(), d.min()) < 0:
        raise ValueError("Negative input coefficient.")
    expected_variant = 1 + ((17 * data["N"] + 7 * data["Q"] + data["Y"]) % 20)
    expected_seed = 10000 + 100 * data["Q"] + data["N"]
    if (data["variant"], data["seed"]) != (expected_variant, expected_seed):
        raise ValueError("Variant or seed is inconsistent with student inputs.")
    return data


def build_model(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                upper: np.ndarray, maximize: bool = True) -> highspy.HighsLp:
    """Model interface: objective c*x, A*x<=b, 0<=x<=upper."""
    rows, cols = a.shape
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = cols, rows
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_ = np.zeros(cols)
    lp.col_upper_ = np.asarray(upper, dtype=float)
    lp.row_lower_ = np.full(rows, -highspy.kHighsInf)
    lp.row_upper_ = np.asarray(b, dtype=float)
    lp.sense_ = highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize
    row_indices, col_indices = np.nonzero(a)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.r_[0, np.cumsum(np.bincount(row_indices, minlength=rows))].astype(np.int32)
    lp.a_matrix_.index_ = col_indices.astype(np.int32)
    lp.a_matrix_.value_ = a[row_indices, col_indices].astype(float)
    return lp


def solve_model(lp: highspy.HighsLp, name: str) -> dict:
    """Run HiGHS; return plain data, never expose the solver to verification."""
    log_path = OUT / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # HiGHS appends to an existing log; recreate the file for a reproducible run.
    log_path.write_text("", encoding="utf-8")
    highs = highspy.Highs()
    settings = {"log_to_console": False, "log_file": str(log_path),
                "solver": "simplex", "simplex_strategy": 1, "presolve": "on",
                "threads": 1, "random_seed": 10111, "time_limit": 30.0,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9}
    for option, value in settings.items():
        if highs.setOptionValue(option, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Unsupported HiGHS option: {option}")
    if highs.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the model.")
    run_status = highs.run()
    status = highs.modelStatusToString(highs.getModelStatus())
    if run_status == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS error: {status}")
    info = highs.getInfo()
    result = {"name": name, "status": status,
              "interpretation": STATUS_MEANING.get(status, "Оптимальность не установлена."),
              "solver_version": highs.version(), "algorithm": "dual simplex",
              "presolve": "on", "iterations": int(info.simplex_iteration_count),
              "seconds": highs.getRunTime(), "log": str(log_path.relative_to(ROOT))}
    if status == "Optimal":
        sol = highs.getSolution()
        result.update(x=list(sol.col_value), objective=float(info.objective_function_value),
                      row_dual=list(sol.row_dual), reduced_cost=list(sol.col_dual))
    return result


def verify_solution(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                    upper: np.ndarray, x: np.ndarray, objective: float) -> dict:
    """Independent NumPy primal checks, using only arrays and scalars."""
    usage = a @ x
    residuals = {"resources": (b - usage).tolist(), "lower_bounds": x.tolist(),
                 "upper_bounds": [float(v) if np.isfinite(v) else None for v in upper - x]}
    violation = max(0.0, float((usage - b).max()), float((-x).max()),
                    float((x - upper).max()))
    recalculated = float(c @ x)
    objective_error = abs(recalculated - objective)
    return {"tolerance": TOL, "usage": usage.tolist(), "slacks": residuals,
            "recalculated_objective": recalculated, "max_violation": violation,
            "objective_error": objective_error,
            "passed": bool(violation <= TOL and objective_error <= TOL)}


def verify_duality(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
                   x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """Independent full dual feasibility, equality and complementary slackness."""
    slack = a.T @ y + z - c
    violation = max(0.0, float((-y).max()), float((-z).max()), float((-slack).max()))
    objective = float(b @ y + d @ z)
    gap = abs(objective - float(c @ x))
    products = np.r_[y * (b - a @ x), z * (d - x), x * slack]
    complementarity = float(np.abs(products).max())
    return {"y": y.tolist(), "z": z.tolist(), "dual_slack": slack.tolist(),
            "dual_objective": objective, "max_violation": violation,
            "absolute_duality_gap": gap, "max_complementarity_error": complementarity,
            "passed": bool(max(violation, gap, complementarity) <= TOL)}


def enumerate_vertices(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> dict:
    """Independent optimality check: all choices of five active constraints."""
    size = len(c)
    matrix = np.vstack([a, np.eye(size), -np.eye(size)])
    rhs = np.r_[b, d, np.zeros(size)]
    best = -np.inf
    count = 0
    for indices in itertools.combinations(range(len(rhs)), size):
        square = matrix[list(indices)]
        if np.linalg.matrix_rank(square) < size:
            continue
        vertex = np.linalg.solve(square, rhs[list(indices)])
        if np.max(matrix @ vertex - rhs) <= TOL:
            best = max(best, float(c @ vertex))
            count += 1
    return {"method": "NumPy enumeration of all 5-active-constraint systems",
            "systems": 2002, "feasible_bases": count, "objective": best}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def number(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def write_report(data: dict, runs: list[dict], checks: dict, dual: dict) -> None:
    """Write CSV, JSON, plot and numeric TeX tables from actual solutions."""
    a = np.array(data["hours_per_batch"], float)
    c = np.array(data["profit_per_batch"], float)
    b = np.array(data["capacity_hours"], float)
    d = np.array(data["demand_batches"], float)
    base = runs[0]
    solution_rows = [{"product": name, "profit_per_batch": c[j], "demand_batches": d[j],
                      "base_batches": base["x"][j], "deficit_batches": runs[1]["x"][j],
                      "stress_batches": runs[2]["x"][j]}
                     for j, name in enumerate(data["products"])]
    write_csv(OUT / "solution.csv", list(solution_rows[0]), solution_rows)
    fields = ["scenario", "status", "objective", "change", "shadow_prediction",
              "prediction_error", "iterations", "seconds"]
    scenario_rows = []
    for run in runs:
        scenario_rows.append({"scenario": run["name"], "status": run["status"],
                              "objective": run["objective"],
                              "change": run["objective"] - base["objective"],
                              "shadow_prediction": run["shadow_prediction"],
                              "prediction_error": run["objective"] - run["shadow_prediction"],
                              "iterations": run["iterations"], "seconds": run["seconds"]})
    write_csv(OUT / "scenarios.csv", fields, scenario_rows)
    write_csv(OUT / "dual_solution.csv", ["variable", "value"],
              [{"variable": f"y{i+1}" if i < 4 else f"v{i-3}", "value": v}
               for i, v in enumerate(dual["x"])])
    write_csv(OUT / "resources.csv", ["machine", "capacity", "usage", "slack", "shadow_price"],
              [{"machine": name, "capacity": b[i], "usage": checks["base"]["usage"][i],
                "slack": checks["base"]["slacks"]["resources"][i],
                "shadow_price": base["row_dual"][i]} for i, name in enumerate(data["machines"])])
    (OUT / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    all_results = {"python": platform.python_version(), "numpy": np.__version__,
                   "highspy": highspy.Highs().version(), "matplotlib": matplotlib.__version__,
                   "solver_settings": {"solver": "simplex", "simplex_strategy": 1,
                                       "presolve": "on", "threads": 1, "time_limit": 30,
                                       "random_seed": 10111, "solver_tolerance": 1e-9},
                   "scenarios": runs, "separate_dual_solve": dual}
    (OUT / "results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Показатель & П1 & П2 & П3 & П4 & П5\\", r"\midrule"]
    for i, name in enumerate(data["machines"]):
        lines.append(name + " & " + " & ".join(number(x) for x in a[i]) + r"\\")
    lines.extend([r"\midrule", "Прибыль & " + " & ".join(number(x) for x in c) + r"\\",
                  "Сбыт & " + " & ".join(number(x) for x in d) + r"\\",
                  r"\bottomrule", r"\end{tabular}"])
    (OUT / "data_table.tex").write_text("\n".join(lines), encoding="utf-8")
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Продукт & Базовый & Дефицитный & Стрессовый\\", r"\midrule"]
    for j, name in enumerate(data["products"]):
        lines.append(f"П{j+1}. {name} & " + " & ".join(number(run["x"][j]) for run in runs) + r"\\")
    lines.extend([r"\midrule", "Прибыль & " + " & ".join(number(run["objective"]) for run in runs) + r"\\",
                  r"\bottomrule", r"\end{tabular}"])
    (OUT / "solution_table.tex").write_text("\n".join(lines), encoding="utf-8")
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Станок & Ресурс & Загрузка & Остаток & Цена часа\\", r"\midrule"]
    for i, name in enumerate(data["machines"]):
        values = [b[i], checks["base"]["usage"][i], checks["base"]["slacks"]["resources"][i], base["row_dual"][i]]
        lines.append(name + " & " + " & ".join(number(v) for v in values) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "resource_table.tex").write_text("\n".join(lines), encoding="utf-8")
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Сценарий & $z$ & $\Delta z$ & Прогноз $z$ & Разность\\", r"\midrule"]
    labels = ["Базовый", "Дефицитный", "Стрессовый"]
    for label, row in zip(labels, scenario_rows):
        lines.append(label + " & " + " & ".join(number(row[k]) for k in ["objective", "change", "shadow_prediction", "prediction_error"]) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "scenario_table.tex").write_text("\n".join(lines), encoding="utf-8")
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Сценарий & Нарушение & Ошибка цели & Разрыв & Перебор\\", r"\midrule"]
    for label, run in zip(labels, runs):
        check = checks[run["name"]]
        values = [check["max_violation"], check["objective_error"],
                  check["duality"]["absolute_duality_gap"], check["vertex_check"]["objective"]]
        lines.append(label + " & " + " & ".join(f"{v:.1e}" if i<3 else number(v) for i,v in enumerate(values)) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "verification_table.tex").write_text("\n".join(lines), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    positions = np.arange(4)
    for offset, (run, label) in enumerate(zip(runs, labels)):
        capacity = np.array(run["capacity"])
        usage = a @ np.array(run["x"])
        ax.bar(positions + (offset-1)*0.24, usage/capacity*100, width=.24, label=label)
    ax.set_xticks(positions, ["Токарный", "Фрезерный", "Сверлильный", "Шлифовальный"])
    ax.set_ylabel("Загрузка, %")
    ax.set_ylim(0, 115)
    ax.axhline(100, color="black", linewidth=.7)
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "resource_load.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="Regenerate data.json with seed 10111.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data_path = ROOT / "data.json"
    if args.regenerate:
        data_path.write_text(json.dumps(generate_data(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    data = load_data(data_path)
    a, b, c, d = [np.asarray(data[key], dtype=float) for key in
                   ["hours_per_batch", "capacity_hours", "profit_per_batch", "demand_batches"]]
    b_deficit = b.copy(); b_deficit[0] *= .8
    d_stress = d.copy(); d_stress[4] *= .5
    scenarios = [("base", b, d), ("deficit", b_deficit, d), ("stress", b_deficit, d_stress)]
    runs, checks = [], {}
    for name, capacity, demand in scenarios:
        run = solve_model(build_model(a, capacity, c, demand), name)
        if run["status"] != "Optimal":
            raise RuntimeError(f"{name}: {run['status']}; {run['interpretation']}")
        x = np.array(run["x"])
        check = verify_solution(a, capacity, c, demand, x, run["objective"])
        y = np.array(run["row_dual"])
        z = np.maximum(np.array(run["reduced_cost"]), 0)
        check["duality"] = verify_duality(a, capacity, c, demand, x, y, z)
        check["vertex_check"] = enumerate_vertices(a, capacity, c, demand)
        check["vertex_check"]["passed"] = abs(check["vertex_check"]["objective"] - run["objective"]) <= TOL
        if not all([check["passed"], check["duality"]["passed"], check["vertex_check"]["passed"]]):
            raise AssertionError(f"Independent verification failed: {name}")
        run.update(capacity=capacity.tolist(), demand=demand.tolist())
        if not runs:
            prediction = run["objective"]
        else:
            prediction = runs[0]["objective"] + np.array(runs[0]["row_dual"]) @ (capacity - b)
            prediction += np.maximum(runs[0]["reduced_cost"], 0) @ (demand - d)
        run["shadow_prediction"] = float(prediction)
        runs.append(run); checks[name] = check
    # Full dual: min b*y+d*z, A.T*y+z>=c, y,z>=0.
    dual_a = -np.column_stack([a.T, np.eye(5)])
    dual_c = np.r_[b, d]
    dual = solve_model(build_model(dual_a, -c, dual_c, np.full(9, highspy.kHighsInf), False), "star_dual")
    if dual["status"] != "Optimal":
        raise RuntimeError("Separate dual solve failed.")
    dual_x = np.array(dual["x"])
    checks["separate_dual"] = verify_solution(dual_a, -c, dual_c,
                                              np.full(9, np.inf), dual_x, dual["objective"])
    checks["separate_dual"]["certificate"] = verify_duality(a, b, c, d, np.array(runs[0]["x"]), dual_x[:4], dual_x[4:])
    if not checks["separate_dual"]["passed"] or not checks["separate_dual"]["certificate"]["passed"]:
        raise AssertionError("Separate dual verification failed.")
    # Verify that the independent feasibility check detects corrupted plans.
    bad = np.array(runs[0]["x"]); bad[0] = -1
    if verify_solution(a, b, c, d, bad, c @ bad)["passed"]:
        raise AssertionError("Verifier accepted a negative production quantity.")
    checks["negative_control"] = {"invalid_plan_rejected": True}
    write_report(data, runs, checks, dual)
    print("V=1, seed=10111. All primal, dual and vertex checks passed.")
    for run in runs:
        print(f"{run['name']}: {run['status']}, profit={run['objective']:.6f}, x={run['x']}")


if __name__ == "__main__":
    main()
