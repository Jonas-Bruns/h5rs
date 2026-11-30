"""Sweep range size and GET concurrency for independent five-channel viewports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from viewer_s3 import CHANNELS, ROWS, TILE_ROWS, endpoint, h5py, h5rs, make_files, measure, np


def fixture_config():
    return [(part, name, tail) for part, name, _, _, tail in CHANNELS]


def sweep(urls, channels, rows, tile_rows, frames, get_limits, range_sizes, server):
    measurements = []
    for gets in get_limits:
        for mib in range_sizes:
            metrics = {"metrics": True} if hasattr(h5rs.ReadPool, "read_metrics") else {}
            pool = h5rs.ReadPool(8, 16, max_s3_gets=gets, **metrics)
            files = [h5rs.File.open_s3(url, pool, prefetch_header=True, preload_chunk_index=True,
                                       max_range_bytes=mib * 2**20, max_range_chunks=128)
                     for url in urls]
            handles = [(files[part][name], tail) for part, name, tail in channels]
            for viewers in (1, 3):
                with ThreadPoolExecutor(max_workers=viewers) as clients, ThreadPoolExecutor(max_workers=viewers * len(handles)) as workers:
                    def frame(start):
                        before = perf_counter()
                        pending = [workers.submit(ds.__getitem__, (slice(start, start + tile_rows), *tail))
                                   for ds, tail in handles]
                        nbytes = sum(future.result().nbytes for future in pending)
                        return (perf_counter() - before) * 1000, nbytes

                    for mode in ("scroll", "jumps"):
                        rng = random.Random(42)
                        samples = []
                        transferred = 0
                        if server:
                            server.reset()
                        previous = pool.read_metrics() if metrics else None
                        for n in range(frames):
                            starts = [((user * rows // 4 + n * max(1, tile_rows // 16)) % (rows - tile_rows + 1))
                                      if mode == "scroll" else rng.randrange(rows - tile_rows + 1)
                                      for user in range(viewers)]
                            for ms, nbytes in clients.map(frame, starts):
                                samples.append(ms)
                                transferred += nbytes
                        record = dict(get_limit=gets, range_mib=mib, viewers=viewers, mode=mode,
                                      samples=len(samples), p50_ms=float(np.median(samples)),
                                      p95_ms=float(np.percentile(samples, 95)), output_bytes=transferred)
                        if previous is not None:
                            ranges, payload, decode_ns = (end - start for end, start in zip(pool.read_metrics(), previous))
                            record.update(chunk_ranges=ranges, chunk_range_bytes=payload, filter_worker_ms=decode_ns / 1e6)
                        if server:
                            record.update(server.stats)
                        measurements.append(record)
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
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("frames must be positive")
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
            source = endpoint(make_files(Path(tmp)), 0.003)
            rows, tile_rows, channels = ROWS, TILE_ROWS, fixture_config()
        if not 0 < tile_rows <= rows:
            parser.error("frames and tile_rows must be positive and tile_rows <= rows")
        with source as (server, urls):
            results = sweep(urls, channels, rows, tile_rows, args.frames, args.gets, args.range_mib, server)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
