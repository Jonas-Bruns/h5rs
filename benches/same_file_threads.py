"""Measure concurrent 10 MiB tile reads from the same HDF5 file."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from threading import Barrier
from time import perf_counter

from viewer_s3 import endpoint, h5py, h5rs, np


DATASET = "shuffle_deflate"
TILE_ROWS = 1280


def run_trial(handles, starts, columns):
    workers = len(handles)
    ready = Barrier(workers + 1, timeout=30)

    def read_tiles(handle, rows):
        ready.wait()
        samples = []
        output_bytes = 0
        for row in rows:
            start = perf_counter()
            tile = handle[row:row + TILE_ROWS, :]
            samples.append((perf_counter() - start) * 1000)
            assert tile.shape == (TILE_ROWS, columns)
            output_bytes += tile.nbytes
        return samples, output_bytes

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(read_tiles, handle, starts[lane::workers])
            for lane, handle in enumerate(handles)
        ]
        before = perf_counter()
        ready.wait()
        results = [future.result() for future in futures]
        seconds = perf_counter() - before
    return seconds, [ms for samples, _ in results for ms in samples], sum(n for _, n in results)


def measure(path, url, server, args, shape, reference):
    rows, columns = shape
    scroll = [(231 + i * 48) % (rows - TILE_ROWS + 1) for i in range(args.tiles)]
    rng = random.Random(42)
    jumps = [rng.randrange(rows - TILE_ROWS + 1) for _ in range(args.tiles)]
    cases = [(count, mode) for count in args.threads for mode in ("shared", "separate")
             if count > 1 or mode == "shared"]
    random.Random(12).shuffle(cases)
    records = []
    for count, mode in cases:
        settings = {"metrics": True}
        if url:
            settings["max_s3_gets"] = args.gets
        pool = h5rs.ReadPool(args.rust_threads, max(args.threads), **settings)

        def open_dataset():
            if url:
                return h5rs.File.open_s3(url, pool, prefetch_header=True, preload_chunk_index=True)[DATASET]
            return h5rs.File(path, pool)[DATASET]

        start = perf_counter()
        handles = ([open_dataset() for _ in range(count)] if mode == "separate"
                   else [open_dataset()] * count)
        open_ms = (perf_counter() - start) * 1000
        for handle in handles:
            np.testing.assert_array_equal(handle[231:231 + TILE_ROWS, :], reference)
        for workload, starts in [("scroll", scroll), ("jumps", jumps)]:
            if server:
                server.reset()
            metrics_before = pool.read_metrics()
            trials = [run_trial(handles, starts, columns) for _ in range(args.repeats)]
            ranges, payload, decode_ns = (
                after - before for before, after in zip(metrics_before, pool.read_metrics())
            )
            elapsed = sum(seconds for seconds, _, _ in trials)
            samples = [ms for _, times, _ in trials for ms in times]
            output_bytes = sum(n for _, _, n in trials)
            record = {
                "backend": "s3_loopback" if url else "local",
                "python_threads": count, "handles": mode, "workload": workload,
                "open_ms": open_ms, "samples": len(samples),
                "median_trial_tiles_per_s": median(len(starts) / seconds for seconds, _, _ in trials),
                "mib_per_s": output_bytes / 2**20 / elapsed,
                "p50_ms": float(np.percentile(samples, 50)),
                "p95_ms": float(np.percentile(samples, 95)),
                "chunk_ranges": ranges, "chunk_range_bytes": payload,
                "filter_worker_ms": decode_ns / 1e6,
            }
            if server:
                record["peak_http_requests"] = server.stats["peak"]
            records.append(record)
            print(f"{record['backend']} {count} {mode} {workload}: "
                  f"{record['mib_per_s']:.0f} MiB/s, p95 {record['p95_ms']:.1f} ms", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="tiles.h5 from benches/make_fixture.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--rust-threads", type=int, default=8)
    parser.add_argument("--gets", type=int, default=32)
    parser.add_argument("--delay-ms", type=float, default=3)
    parser.add_argument("--backend", choices=("both", "local", "s3"), default="both")
    parser.add_argument("--tiles", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(*args.threads, args.rust_threads, args.gets, args.tiles, args.repeats) < 1:
        parser.error("thread, GET, tile and repeat counts must be positive")
    if args.delay_ms < 0 or args.tiles < max(args.threads):
        parser.error("delay must be nonnegative and each thread must read at least one tile")
    with h5py.File(args.fixture) as file:
        dataset = file[DATASET]
        shape = dataset.shape
        reference = dataset[231:231 + TILE_ROWS, :]
    if shape[0] < 231 + TILE_ROWS:
        parser.error("fixture has too few rows for the warmup and timed tiles")
    results = []
    sources = []
    if args.backend != "s3":
        sources.append(nullcontext((None, [None])))
    if args.backend != "local":
        sources.append(endpoint([args.fixture], args.delay_ms / 1000))
    for source in sources:
        with source as (server, [url]):
            results.extend(measure(args.fixture, url, server, args, shape, reference))
    metadata = dict(h5rs=version("h5rs"), python=platform.python_version(),
                    system=platform.system(), logical_cpus=os.cpu_count(), **vars(args))
    args.output.write_text(json.dumps({"settings": metadata, "results": results}, default=str, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
