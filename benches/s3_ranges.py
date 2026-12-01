"""Sweep range size, gap budget and GET concurrency for five-channel viewports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from viewer_s3 import CHANNELS, ROWS, TILE_ROWS, endpoint, h5py, h5rs, make_files, measure, np


def fixture_config():
    return [(part, name, tail) for part, name, _, _, tail in CHANNELS]


def measure_views(pool, handles, rows, tile_rows, frames, viewers, mode, server):
    def frame(workers, start):
        before = perf_counter()
        pending = [workers.submit(ds.__getitem__, (slice(start, start + tile_rows), *tail))
                   for ds, tail in handles]
        output_bytes = sum(future.result().nbytes for future in pending)
        return (perf_counter() - before) * 1000, output_bytes

    rng = random.Random(42)
    positions = rows - tile_rows + 1
    samples = []
    output_bytes = 0
    if server:
        server.reset()
    previous = pool.read_metrics() if hasattr(pool, "read_metrics") else None
    copy_before = pool.copy_metrics() if hasattr(pool, "copy_metrics") else None
    with (ThreadPoolExecutor(max_workers=viewers) as clients,
          ThreadPoolExecutor(max_workers=viewers * len(handles)) as workers):
        for index in range(frames):
            if mode == "scroll":
                starts = [(user * rows // 4 + index * max(1, tile_rows // 16)) % positions
                          for user in range(viewers)]
            else:
                starts = [rng.randrange(positions) for _ in range(viewers)]
            for ms, nbytes in clients.map(lambda start: frame(workers, start), starts):
                samples.append(ms)
                output_bytes += nbytes

    record = dict(samples=len(samples), p50_ms=float(np.median(samples)),
                  p95_ms=float(np.percentile(samples, 95)), output_bytes=output_bytes)
    if previous is not None:
        ranges, payload, decode_ns = (end - start for end, start in zip(pool.read_metrics(), previous))
        record.update(chunk_ranges=ranges, chunk_range_bytes=payload, filter_worker_ms=decode_ns / 1e6)
    if copy_before is not None:
        wait, copy = (end - start for end, start in zip(pool.copy_metrics(), copy_before))
        record.update(output_lock_wait_worker_ms=wait / 1e6, output_copy_worker_ms=copy / 1e6)
    if server:
        record.update(server.stats)
    return record


def sweep(urls, channels, rows, tile_rows, args, server):
    measurements = []
    for gets, mib, gap_kib in product(args.gets, args.range_mib, args.gap_kib):
        metrics = {"metrics": True} if hasattr(h5rs.ReadPool, "read_metrics") else {}
        pool = h5rs.ReadPool(args.rust_threads, max(args.viewers) * len(channels),
                             max_s3_gets=gets, **metrics)
        files = [h5rs.File.open_s3(url, pool, prefetch_header=True, preload_chunk_index=True,
                                   max_range_bytes=mib * 2**20, max_range_chunks=128,
                                   max_gap_bytes=gap_kib * 1024)
                 for url in urls]
        handles = [(files[part][name], tail) for part, name, tail in channels]
        for viewers, cache_mib, mode in product(args.viewers, args.cache_mib, ("scroll", "jumps")):
            active = [(ds.with_chunk_cache(cache_mib * 2**20), tail)
                      for ds, tail in handles] if cache_mib else handles
            measurements.append(dict(
                get_limit=gets, range_mib=mib, max_gap_kib=gap_kib, viewers=viewers, mode=mode,
                cache_mib_per_dataset=cache_mib, rust_threads=args.rust_threads,
                **measure_views(pool, active, rows, tile_rows, args.frames, viewers, mode, server),
            ))
    return measurements


def compare_tiles(path, frames):
    tile = (slice(128, 1408), slice(256, 4096))
    sparse = (slice(None, None, 1024), slice(None, None, -1024))
    results = {}
    with endpoint([path], 0.003) as (server, urls), h5py.File(path) as reference:
        pool = h5rs.ReadPool(8, 8, max_s3_gets=16)
        file = h5rs.File.open_s3(urls[0], pool, preload_chunk_index=True, max_range_chunks=8)
        ds = file["shuffle_deflate"]
        values = reference["shuffle_deflate"][:]
        for name, selection, read in [
            ("tile", tile, lambda: [ds[tile]]),
            ("overlap", tile, lambda: h5rs.read_many([(ds, tile), (ds, tile)])),
            ("sparse", sparse, lambda: [ds[sparse]]),
        ]:
            for array in read():
                np.testing.assert_array_equal(array, values[selection])
            results[name] = measure([read] * frames, server)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source_args = parser.add_mutually_exclusive_group()
    source_args.add_argument("--compare-tiles", type=Path, help="Local tiles.h5 from benches/make_fixture.py")
    source_args.add_argument("--config", type=Path, help="JSON with url_env, channels, rows, tile_rows")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--gets", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--range-mib", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--gap-kib", type=int, nargs="+", default=[0],
                        help="Maximum total unused KiB per grouped GET")
    parser.add_argument("--viewers", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--rust-threads", type=int, default=8)
    parser.add_argument("--cache-mib", type=int, nargs="+", default=[0], help="Decoded cache MiB per dataset")
    parser.add_argument("--delay-ms", type=float, default=3, help="Local fixture delay per GET")
    args = parser.parse_args()
    if min(args.frames, args.rust_threads, *args.gets, *args.range_mib, *args.viewers) < 1:
        parser.error("frame, thread, GET, range and viewer counts must be positive")
    if min(*args.cache_mib, *args.gap_kib) < 0 or args.delay_ms < 0:
        parser.error("cache budget, range gap and delay must be nonnegative")
    if args.compare_tiles:
        results = compare_tiles(args.compare_tiles, args.frames)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if args.config:
            cfg = json.loads(args.config.read_text(encoding="utf-8"))
            source = nullcontext((None, [os.environ[key] for key in cfg["url_env"]]))
            rows, tile_rows = cfg["rows"], cfg["tile_rows"]
            channels = [(part, name, tuple((slice(*axis) if axis else slice(None)) for axis in tail)) for part, name, tail in cfg["channels"]]
        else:
            source = endpoint(make_files(Path(tmp)), args.delay_ms / 1000)
            rows, tile_rows, channels = ROWS, TILE_ROWS, fixture_config()
        if not 0 < tile_rows <= rows:
            parser.error("frames and tile_rows must be positive and tile_rows <= rows")
        with source as (server, urls):
            results = sweep(urls, channels, rows, tile_rows, args, server)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
