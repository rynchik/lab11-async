"""Демонстрация кольца и CG с тремя режимами обменов."""

import argparse
import json
import numpy as np
from mpi4py import MPI
from ring import exchange
from torus import Torus
from cg import conjugate_gradient_method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["ring", "cg"])
    parser.add_argument(
        "--mode", choices=["blocking", "async", "persistent"], default="async"
    )
    parser.add_argument("--shape", type=int, nargs="+", default=[10])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--work", action="store_true")
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--cols", type=int, default=300)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if min(args.rows, args.cols) < 1:
        parser.error("Размеры должны быть положительными")
    try:
        if args.task == "ring":
            result = exchange(args.mode, tuple(args.shape), args.rounds, args.work)
            records = comm.gather(dict(rank=comm.rank, **result), root=0)
            if comm.rank == 0:
                print(json.dumps(records, ensure_ascii=False, indent=2))
        else:
            A = (
                np.random.default_rng(42).normal(size=(args.rows, args.cols))
                if comm.rank == 0
                else None
            )
            grid = Torus(A, mode=args.mode)
            try:
                truth = np.linspace(1, 2, args.cols)
                b = grid.broadcast(A @ truth if comm.rank == 0 else None, grid.M)
                result = conjugate_gradient_method(grid, b, tol=1e-10)
                if comm.rank == 0:
                    np.testing.assert_allclose(result.x, truth, rtol=1e-7, atol=1e-8)
                    if not result.converged:
                        raise ValueError(result.stop_reason)
                    print(
                        f"CG: итераций {result.iterations}, время {result.kernel_seconds:.6f} с, ошибка {np.max(abs(result.x-truth)):.3g}"
                    )
            finally:
                grid.free()
    except ValueError as exc:
        if comm.rank == 0:
            print(f"Ошибка: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
