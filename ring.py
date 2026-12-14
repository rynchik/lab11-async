"""Кольцо: разовые и постоянные неблокирующие запросы."""

import numpy as np
from mpi4py import MPI


def exchange(mode="async", shape=(10,), rounds=10, work=False, comm=MPI.COMM_WORLD):
    if mode not in ["blocking", "async", "persistent"] or rounds < 1 or min(shape) < 1:
        raise ValueError("Некорректный режим, число обменов или размер массива")
    # На каждом шаге пакет идёт вправо, принимается пакет слева.
    send = np.full(shape, comm.rank, dtype=np.float64)
    recv = np.empty_like(send)
    left, right = (comm.rank - 1) % comm.size, (comm.rank + 1) % comm.size
    independent = np.linspace(0, 1, 100000) if work else None
    checksum = 0.0
    requests = None
    if mode == "persistent":
        requests = [
            comm.Recv_init(recv, source=left, tag=30),
            comm.Send_init(send, dest=right, tag=30),
        ]
    comm.Barrier()
    start = MPI.Wtime()
    try:
        for _ in range(rounds):
            if mode == "blocking":
                comm.Sendrecv_replace(
                    send, dest=right, source=left, sendtag=30, recvtag=30
                )
            elif mode == "async":
                requests = [
                    comm.Irecv(recv, source=left, tag=30),
                    comm.Isend(send, dest=right, tag=30),
                ]
            else:
                MPI.Prequest.Startall(requests)
            # Не читаем recv и не меняем send до завершения обмена.
            if work:
                checksum += float(independent @ independent)
            if mode != "blocking":
                MPI.Request.Waitall(requests)
                send[:] = recv
        elapsed = MPI.Wtime() - start
    finally:
        if mode == "persistent":
            for request in requests:
                request.Free()
    seconds = comm.allreduce(elapsed, op=MPI.MAX)
    np.testing.assert_array_equal(
        send, np.full(shape, (comm.rank - rounds) % comm.size)
    )
    if work:
        np.testing.assert_allclose(
            checksum, rounds * float(independent @ independent), rtol=1e-12
        )
    return dict(seconds=seconds, value=float(send.flat[0]), checksum=checksum)
