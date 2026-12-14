"""МСГ нормальных уравнений с кольцевыми редукциями на торе."""

import numpy as np
from mpi4py import MPI

from common import Result


def conjugate_gradient_method(grid, b, alpha=0.0, tol=1e-10, atol=1e-12, maxiter=None):
    comm_cart = grid.cart
    neighbour_up, neighbour_down = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)
    grid.neighbours = (
        (neighbour_up, neighbour_down),
        (neighbour_left, neighbour_right),
    )
    alpha, tol, atol, maxiter = grid.world.bcast(
        (alpha, tol, atol, maxiter) if grid.world.rank == 0 else None, root=0
    )
    if not all(np.isfinite(v) and v >= 0 for v in (alpha, tol, atol)):
        raise ValueError("alpha, tol, atol должны быть конечными и неотрицательными")
    maxiter = 4 * grid.N if maxiter is None else maxiter
    if not isinstance(maxiter, (int, np.integer)) or maxiter <= 0:
        raise ValueError("maxiter должен быть положительным целым")
    x = np.zeros(grid.N)
    r = grid.atx(b)
    p = r.copy()
    rr = grid.dot(r, r)
    history = [float(np.sqrt(rr))]
    threshold = max(atol, tol * history[0])
    reason = "tolerance" if history[0] <= threshold else "maxiter"
    grid.exchange_seconds = 0.0
    grid.sent_bytes = grid.exchange_calls = 0
    comm_cart.Barrier()
    start = MPI.Wtime()
    if history[0] > threshold:
        for _ in range(maxiter):
            q = grid.atx(grid.ax(p)) + alpha * p
            denominator = grid.dot(p, q)
            if not np.isfinite(denominator) or denominator <= 0:
                reason = "nonpositive_curvature"
                break
            step = rr / denominator
            x += step * p
            r -= step * q
            rr_new = grid.dot(r, r)
            if not np.isfinite(rr_new):
                reason = "nonfinite_residual"
                break
            history.append(float(np.sqrt(rr_new)))
            if history[-1] <= threshold:
                reason = "tolerance"
                break
            p *= rr_new / rr
            p += r
            rr = rr_new
    elapsed = MPI.Wtime() - start
    # Снимок профиля до завершающего обмена времени.
    profile = (grid.exchange_seconds, grid.sent_bytes, grid.exchange_calls)
    seconds = float(grid.all_sum(np.array([elapsed]), maximum=True)[0])
    grid.exchange_seconds, grid.sent_bytes, grid.exchange_calls = profile
    return Result(
        x.copy() if grid.world.rank == 0 else None,
        len(history) - 1,
        reason == "tolerance",
        history,
        seconds,
        reason,
    )
