"""Exercise the installed Python wheel with local and S3-style reads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import numpy as np


def check_reads(h5rs, file, array_2d, array_3d, *, use_index=False):
    first = file["channel_2d"]
    second = (
        file.dataset_with_s3_index("channel_3d") if use_index else file["channel_3d"]
    )
    assert first.shape == array_2d.shape
    assert first.chunks == (8, 8)
    assert second.dtype == array_3d.dtype
    distance = file["distance"]
    assert distance.chunks is None
    np.testing.assert_array_equal(distance[34:3:-4], np.arange(48)[34:3:-4])
    assert distance.read(slice(0, 12), dtype="float32").dtype == np.dtype("float32")
    with ThreadPoolExecutor(max_workers=2) as executor:
        tile_2d = executor.submit(first.__getitem__, (slice(5, 27), slice(3, 26)))
        tile_3d = executor.submit(
            second.__getitem__, (slice(6, 30), slice(1, 7), slice(2, 11))
        )
        np.testing.assert_array_equal(tile_2d.result(), array_2d[5:27, 3:26])
        np.testing.assert_array_equal(tile_3d.result(), array_3d[6:30, 1:7, 2:11])
    cached = first.with_chunk_cache(8 * 8 * 4 * 4)
    batch = h5rs.read_many([(cached, (slice(0, 12), slice(4, 19))), (distance, slice(2, 21, 3)),
                            (cached, (slice(3, 17), slice(4, 19)))])
    np.testing.assert_array_equal(batch[0], array_2d[0:12, 4:19])
    np.testing.assert_array_equal(batch[1], np.arange(48)[2:21:3])
    np.testing.assert_array_equal(batch[2], array_2d[3:17, 4:19])
    stepped = (slice(45, 1, -17), slice(1, 31, 13))
    reverse_3d = (slice(None, None, -19), slice(None, None, -5), slice(None))
    selections = [(first, stepped), (second, reverse_3d), (first, stepped),
                  (file["channel_2d"], stepped), (first, (slice(2, 2), slice(None)))]
    for actual, expected in zip(h5rs.read_many(selections),
                                [array_2d[stepped], array_3d[reverse_3d], array_2d[stepped],
                                 array_2d[stepped], array_2d[2:2]], strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(first.read(stepped, dtype="float32"), array_2d[stepped].astype("f4"))
    pairs = cached.read_minmax((slice(0, 12), slice(4, 19)), block=3)
    bins = array_2d[0:12, 4:19].reshape(4, 3, 15)
    np.testing.assert_array_equal(pairs, np.stack((bins.min(axis=1), bins.max(axis=1)), axis=-1))
    series = distance.read_mean(slice(5, 15), block=4)
    np.testing.assert_array_equal(series, [6.5, 10.5, 13.5])
    selection = (slice(6, 17), slice(2, 8), slice(4, 11))
    values = array_3d[selection]
    mean = second.read_mean(selection, block=3, axis=2)
    np.testing.assert_allclose(
        mean, np.stack([values[..., start:start + 3].mean(axis=2) for start in (0, 3, 6)], axis=-1)
    )
    assert distance.read_mean(slice(0, 0), block=2).shape == (0,)
    np.testing.assert_array_equal(file["nan"].read_mean(slice(None), block=2), [np.nan, 6.0, 9.0])


def input_arrays():
    array_2d = np.arange(48 * 32, dtype=np.int32).reshape(48, 32)
    array_3d = np.arange(48 * 8 * 12, dtype=np.float32).reshape(48, 8, 12)
    return array_2d, array_3d


def write_fixture(path, array_2d, array_3d):
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", userblock_size=128 * 1024) as file:
        file.create_dataset(
            "channel_2d", data=array_2d, chunks=(8, 8), compression="gzip", shuffle=True,
            fletcher32=True,
        )
        file.create_dataset("channel_3d", data=array_3d, chunks=(8, 4, 6))
        file.create_dataset("distance", data=np.arange(48, dtype=">i8"))
        file.create_dataset("nan", data=np.array([1, np.nan, 5, 7, 9], dtype=">f4"), chunks=(2,))


def check_handle_close_releases_gil(h5rs, root, port, fixture):
    with ThreadPoolExecutor(max_workers=2) as executor:
        for kind in ("file", "dataset"):
            handle = h5rs.File(fixture)
            if kind == "dataset":
                handle = handle["distance"]
            marker = root / f"gil-close-{kind}"
            closing = Event()

            def finish_metadata_response():
                assert closing.wait(5)
                # Let the main thread enter the contended native close first.
                time.sleep(0.1)
                marker.with_suffix(".release").touch()

            opening = executor.submit(
                h5rs.File.open_s3, f"http://127.0.0.1:{port}/{marker.name}",
                request_timeout=3,
            )
            deadline = time.monotonic() + 5
            while not marker.exists():
                assert time.monotonic() < deadline, "remote metadata GET did not start"
                time.sleep(0.01)
            release = executor.submit(finish_metadata_response)
            closing.set()
            del handle
            release.result(timeout=5)
            remote = opening.result(timeout=5)
            assert remote["distance"].shape == (48,)


def check_s3_wait_keeps_decode_worker_free(h5rs, root, port, fixture, expected):
    pool = h5rs.ReadPool(1, 2, max_s3_gets=2)
    local = h5rs.File(fixture, pool)["channel_2d"]
    selection = (slice(0, 8), slice(0, 8))
    np.testing.assert_array_equal(local[selection], expected[selection])
    with ThreadPoolExecutor(max_workers=1) as executor:
        for mode in ("single", "batch"):
            marker = root / f"rayon-idle-{mode}"
            ds = h5rs.File.open_s3(
                f"http://127.0.0.1:{port}/{marker.name}", pool,
                preload_chunk_index=True, max_range_chunks=1, request_timeout=5,
            )["channel_2d"]
            if mode == "single":
                pending = executor.submit(ds.__getitem__, selection)
            else:
                pending = executor.submit(h5rs.read_many, [(ds, selection), (ds, selection)])
            deadline = time.monotonic() + 5
            while not marker.exists():
                assert time.monotonic() < deadline, "remote chunk GET did not start"
                time.sleep(0.01)
            try:
                np.testing.assert_array_equal(local[selection], expected[selection])
                assert not pending.done(), "S3 stalled the only decode worker"
            finally:
                marker.with_suffix(".release").touch()
            result = pending.result(timeout=5)
            if mode == "batch":
                for tile in result:
                    np.testing.assert_array_equal(tile, expected[selection])
            else:
                np.testing.assert_array_equal(result, expected[selection])


def main(existing_fixture=None):
    import h5rs

    array_2d, array_3d = input_arrays()
    pool = h5rs.ReadPool(threads=2, concurrent_requests=2)
    # On Windows a failing assertion can keep HDF5 handles alive in the traceback.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        fixture = root / "reference.h5"
        if existing_fixture is None:
            write_fixture(fixture, array_2d, array_3d)
        else:
            shutil.copyfile(existing_fixture, fixture)
        check_reads(h5rs, h5rs.File(fixture, pool), array_2d, array_3d)

        server_script = Path(__file__).with_name("range_server.py")
        with subprocess.Popen([sys.executable, str(server_script), str(root)]) as server:
            try:
                port_file = root / "port"
                deadline = time.monotonic() + 10
                port = ""
                while not port:
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Range server failed to start")
                    if port_file.exists():
                        port = port_file.read_text(encoding="utf-8").strip()
                    if not port:
                        time.sleep(0.025)
                url = f"http://127.0.0.1:{port}/reference.h5"
                check_reads(h5rs, h5rs.File.open_s3(url, pool, max_gap_bytes=1024), array_2d, array_3d, use_index=True)
                async_pool = h5rs.ReadPool(threads=2, concurrent_requests=2, max_s3_gets=8)
                check_reads(h5rs, h5rs.File.open_s3(url, async_pool), array_2d, array_3d, use_index=True)
                measured = h5rs.ReadPool(2, 2, max_s3_gets=8, metrics=True)
                remote = h5rs.File.open_s3(url, measured, preload_chunk_index=True, max_range_chunks=1)
                ds = remote["channel_2d"]
                selections = (slice(1, 48, 24), slice(1, 32, 16))
                start = measured.read_metrics()
                values = h5rs.read_many([(ds, selections), (remote["channel_2d"], selections)])
                for result in values:
                    np.testing.assert_array_equal(result, array_2d[selections])
                end = measured.read_metrics()
                assert end[0] - start[0] == 4  # Four sampled chunks, shared by both reads.
                assert end[1] > start[1] and end[2] > start[2]
                # Adjacent physical chunks from distinct datasets fit a single span.
                remote = h5rs.File.open_s3(url, measured, preload_chunk_index=True, max_gap_bytes=65536)
                a, b = remote["channel_2d"], remote["channel_3d"]
                start = measured.read_metrics()[0]
                results = h5rs.read_many([(a, (slice(0, 1),) * 2), (b, (slice(0, 1),) * 3)])
                np.testing.assert_array_equal(results[0], array_2d[:1, :1])
                np.testing.assert_array_equal(results[1], array_3d[:1, :1, :1])
                assert measured.read_metrics()[0] - start == 1
                check_handle_close_releases_gil(h5rs, root, port, fixture)
                check_s3_wait_keeps_decode_worker_free(h5rs, root, port, fixture, array_2d)
            finally:
                server.terminate()
    print("Installed h5rs passed local and S3-style reads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write-fixture", type=Path)
    actions.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.write_fixture:
        write_fixture(args.write_fixture, *input_arrays())
    else:
        main(args.fixture)
