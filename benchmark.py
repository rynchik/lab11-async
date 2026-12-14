"""Сравнение кольца и CG: один прогрев, пять измерений, проверка ответов."""

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import mpi4py
from mpi4py import MPI
from ring import exchange
from torus import Torus
from cg import conjugate_gradient_method

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
REPEATS = 5
MODES = ["blocking", "async", "persistent"]


def worker(task):
    comm = MPI.COMM_WORLD
    rows = []
    if task == "ring":
        for shape in [(10,), (128, 128)]:
            for work in [False, True]:
                for mode in MODES:
                    exchange(mode, shape, 20, work)
                    times = [
                        exchange(mode, shape, 200, work)["seconds"]
                        for _ in range(REPEATS)
                    ]
                    rows.append(
                        dict(
                            task=task,
                            mode=mode,
                            processes=comm.size,
                            shape=list(shape),
                            work=work,
                            rounds=200,
                            samples_s=times,
                            mean_s=float(np.mean(times)),
                            std_s=float(np.std(times, ddof=1)),
                        )
                    )
    else:
        A = (
            np.random.default_rng(42).normal(size=(4000, 300))
            if comm.rank == 0
            else None
        )
        truth = np.linspace(1.0, 2.0, 300)
        rhs = A @ truth if comm.rank == 0 else None
        reference = np.linalg.solve(A.T @ A, A.T @ rhs) if comm.rank == 0 else None
        for mode in MODES:
            grid = Torus(A, mode=mode)
            try:
                b = grid.broadcast(rhs, 4000)
                conjugate_gradient_method(grid, b)
                times, iterations, errors = [], [], []
                for _ in range(REPEATS):
                    r = conjugate_gradient_method(grid, b)
                    assert r.converged
                    times.append(r.kernel_seconds)
                    iterations.append(r.iterations)
                    if comm.rank == 0:
                        np.testing.assert_allclose(r.x, reference, rtol=1e-7, atol=1e-8)
                        errors.append(float(np.max(abs(r.x - reference))))
                if comm.rank == 0:
                    rows.append(
                        dict(
                            task=task,
                            mode=mode,
                            processes=comm.size,
                            shape=[4000, 300],
                            work=False,
                            rounds=0,
                            samples_s=times,
                            mean_s=float(np.mean(times)),
                            std_s=float(np.std(times, ddof=1)),
                            iterations=iterations,
                            max_error=max(errors),
                            relative_residual=r.history[-1] / r.history[0],
                        )
                    )
            finally:
                grid.free()
    if comm.rank == 0:
        print(json.dumps(rows))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "raw.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else dict(
            repeats=REPEATS,
            python=platform.python_version(),
            numpy=np.__version__,
            mpi4py=mpi4py.__version__,
            mpi=MPI.Get_library_version().strip(),
            platform=platform.platform(),
            logical_cpus=os.cpu_count(),
            thread_limits=1,
            mpi_pin=False,
            rows=[],
        )
    )
    env = os.environ.copy()
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[name] = "1"
    env.update(I_MPI_PIN="0", OMPI_MCA_rmaps_base_oversubscribe="1")
    for task, counts in [("ring", [1, 2, 4, 8, 16]), ("cg", [1, 4, 9, 16])]:
        for p in counts:
            if any(r["task"] == task and r["processes"] == p for r in data["rows"]):
                continue
            print(f"{task}, p={p}", flush=True)
            result = subprocess.run(
                [
                    os.environ.get("MPIEXEC", "mpiexec"),
                    "-n",
                    str(p),
                    sys.executable,
                    str(ROOT / "benchmark.py"),
                    "--worker",
                    task,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,
            )
            data["rows"].extend(json.loads(result.stdout.strip().splitlines()[-1]))
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    baseline = next(
        r["mean_s"]
        for r in data["rows"]
        if r["task"] == "cg" and r["mode"] == "blocking" and r["processes"] == 1
    )
    for row in data["rows"]:
        if row["task"] == "cg":
            row["speedup"] = baseline / row["mean_s"]
            row["efficiency"] = row["speedup"] / row["processes"]
        else:
            block = next(
                r["mean_s"]
                for r in data["rows"]
                if r["task"] == "ring"
                and r["mode"] == "blocking"
                and (r["processes"], r["shape"], r["work"])
                == (row["processes"], row["shape"], row["work"])
            )
            row["gain"] = block / row["mean_s"]
    with (REPORT / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "task",
            "mode",
            "processes",
            "shape",
            "work",
            "mean_s",
            "std_s",
            "speedup",
            "efficiency",
            "gain",
            "max_error",
        ]
        w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(data["rows"])
    plot(data["rows"])


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    labels = ["Sendrecv_replace", "Isend/Irecv", "Постоянные запросы"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for mode, label in zip(MODES, labels):
        chosen = [r for r in rows if r["task"] == "cg" and r["mode"] == mode]
        for ax, key in zip(axes, ["mean_s", "speedup", "efficiency"]):
            ax.plot(
                [r["processes"] for r in chosen],
                [r[key] for r in chosen],
                "o-",
                label=label,
            )
    for ax, y in zip(axes, ["Время CG, с", "Ускорение T1/Tp", "Эффективность S/p"]):
        ax.set(xlabel="Число процессов", ylabel=y, xticks=[1, 4, 9, 16])
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("CG: матрица 4000×300, среднее пяти запусков")
    fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    fig.savefig(REPORT / "cg.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (shape, work) in zip(
        axes.flat,
        [([10], False), ([10], True), ([128, 128], False), ([128, 128], True)],
    ):
        for mode, label in zip(MODES, labels):
            chosen = [
                r
                for r in rows
                if r["task"] == "ring"
                and r["mode"] == mode
                and r["shape"] == shape
                and r["work"] == work
            ]
            ax.plot(
                [r["processes"] for r in chosen],
                [r["mean_s"] / 200 * 1e6 for r in chosen],
                "o-",
                label=label,
            )
        ax.set(
            xlabel="Число процессов",
            ylabel="Время шага, мкс",
            title=f"Массив {'×'.join(map(str,shape))}, {'с вычислениями' if work else 'без вычислений'}",
            xticks=[1, 2, 4, 8, 16],
        )
        ax.grid(alpha=0.3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(REPORT / "ring.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
