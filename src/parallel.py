"""Run many (method, seed, ...) jobs in parallel worker processes."""
import multiprocessing as mp
from .train import run


def _job(kw):
    return run(**kw)


def run_many(jobs, procs=8):
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        return pool.map(_job, jobs, chunksize=1)
