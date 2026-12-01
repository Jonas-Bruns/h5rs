# h5rs

`h5rs` reads rectangular regions of numeric HDF5 datasets in immutable local
files and S3 objects. The bundled HDF5 C library handles metadata and chunk
locations. Rust reads stored chunks and contiguous spans by offset. It reverses
chunk filters and copies the intersecting rows into the output.

[Python quick start](#python) · [S3 viewer configuration](#viewer-apis) ·
[S3 tuning benchmark](#tune-s3-range-reads)

## Rust API

```rust
use h5rs::H5File;

fn main() -> Result<(), h5rs::Error> {
    let file = H5File::open("data.h5")?;
    let dataset = file.dataset("/measurements/channel_1")?;
    let tile = dataset.read_region(&[100..356, 200..456])?;
    assert_eq!(tile.shape, [256, 256]);
    println!("{:?}, {} bytes", tile.dtype, tile.bytes.len());
    Ok(())
}
```

`Dataset::metadata` returns the shape, chunk shape, numeric type, byte order,
filter pipeline and fill value. `read_region` returns packed bytes in row-major
order with the original byte order. For example, an `I16` element with
`ByteOrder::Big` can be decoded with `i16::from_be_bytes`. Use
`read_region_into` to reuse an exact-length output buffer. On a read error this
buffer can contain partial results.

## Concurrency

Both file and dataset handles can be cloned and shared across Rust threads.
The default pool spans all files and uses up to eight workers based on CPU
availability. Use `ReadPool::new(threads, concurrent_requests)` with
`H5File::open_with_pool` or `H5File::open_s3_with_pool` to share a custom
pool across files. A one-thread pool gives a sequential chunk baseline.

Chunk reads and decoding can overlap within a selection and across concurrent
selections. Unix uses positioned reads and Windows uses overlapped offset
reads. Metadata calls use a process-wide lock to support the bundled HDF5
library. A cold S3 metadata read may hold that lock while waiting for the
network.

On the first nonempty local read, h5rs attempts to build an in-memory index
of the dataset's allocated chunk addresses. Later reads can resolve those
addresses without acquiring the HDF5 lock. Local indexes are limited to
65,536 entries per dataset handle. Local and S3 indexes share a 64 MiB
process-wide budget. Local reads use HDF5 coordinate lookups if index
construction exceeds these limits. For S3, prebuilding the in-memory index
is opt-in.

For unfiltered local datasets, the reader combines up to four exactly
adjacent chunks into one read of at most 512 KiB. On S3 it can group up to
16 chunks and 2 MiB per request, including compressed chunks. Larger
individual chunks use separate reads. Independent spans can still be
read in parallel. By default, grouped ranges include zero gap bytes.

Use `open_async`, `dataset_async` and `read_region_async` from any Rust async
runtime. The futures wait asynchronously for pool admission and results.
Local reads and synchronous HTTP reads use the read pool. Async S3 chunk
reads reserve a slot while waiting for I/O and submit received ranges to the
decode workers. Dropping a future stops waiting, and a running operation can
keep its admission slot until it finishes.

`H5File::open_with_limits` controls per-call memory limits. The defaults are
512 MiB of output and 64 MiB each for a stored or decoded chunk. Requests
plan batches by worker count and storage backend. They reserve at most
twice the chunk limit plus one byte for chunk buffers. Pool admission
bounds the number of simultaneous requests. Results retained by callers
and codec or transport state are outside these limits.

## S3

Enable the `s3` Cargo feature and pass a public object URL or a presigned
S3 HTTPS GET URL.

```rust
async fn tile(url: &str) -> Result<h5rs::Region, h5rs::Error> {
    let file = h5rs::H5File::open_s3_async(url).await?;
    let dataset = file.dataset_async("/measurements/channel_1").await?;
    dataset.read_region_async(&[100..356, 200..456]).await
}
```

Presign a GET whose signed headers allow `Range` and `If-Match` to vary.
The reader pins the initial strong ETag and object size, sends conditional
range requests and validates the returned byte ranges. A metadata-only HDF5
file driver caches up to 1 MiB of range pages per open object. Files sharing
an S3 client can reuse HTTP connections to the same endpoint. A versioned presigned URL
can select a specific S3 object version. URL signing and credential
discovery are handled by the caller.

The S3 integration test uses a local HTTP server and verifies overlapping
range GETs, byte-for-byte data, object-change detection and malformed
responses. Live AWS throughput and latency have not been measured.

### Optional S3 chunk address indexes in RAM

Prebuild an index directly from the read-only S3 object. This enumerates
allocated chunks in one HDF5 traversal and stores the addresses in memory.
Reuse the resulting dataset handle across requests.

```python
import h5rs

file = h5rs.File.open_s3(url)
dataset = file.dataset_with_s3_index("channel_0")
tile = dataset[10_000:14_864, :]
```

Rust callers use `H5File::dataset_with_s3_index`. The initial build can
fetch metadata from multiple S3 pages, so prebuild at service startup
for datasets you expect to read repeatedly. The index lives with the
dataset handle and uses the process-wide 64 MiB address-index budget.
Ordinary dataset access, such as `file["channel_0"]`, resolves addresses
on demand for one-off reads or datasets over the memory budget. The
S3 reader keeps checking the object's ETag on data reads.

## Compatibility

| Feature | Baseline support |
| --- | --- |
| File access | Read-only local files via native VOL and sec2, plus S3 HTTPS range reads with the `s3` feature. Local files and paths must remain stable while open. |
| Layout | Numeric 1D, 2D and 3D datasets. Chunked with default chunk options, contiguous in the HDF5 file, and compact. |
| Selections | One half-open range per axis. Strided reads accept positive or negative steps. Empty selections preserve their shape. |
| Types | Signed and unsigned 8-, 16-, 32- and 64-bit integers, plus IEEE float32 and float64, with little- and big-endian encodings. |
| Filters | Shuffle, Deflate (HDF5 gzip), and Fletcher32. Shuffle can precede Deflate, and Fletcher32 can be combined with either or both. Decoding honors each chunk's filter mask and checks Fletcher32 trailers. |
| Missing chunks | Default and user-defined fill values with allocation or if-set fill timing. |
| Unsupported layouts and types | Virtual datasets, external dataset storage, compound types, strings and variable-length types. External links are rejected. |

The baseline has been verified on Windows x64 with MSVC. CI is configured for
Linux, macOS and Windows. Build with stable Rust, CMake and a native C toolchain.
HDF5 is linked statically, so an installed HDF5 runtime is unnecessary.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
```

To include the h5py integration test, install the reference dependencies in a
Python environment on `PATH`, or set `H5RS_TEST_PYTHON` to its Python
executable.

```sh
python -m pip install "h5py>=3.16,<4"
cargo test --locked -- --include-ignored
cargo test --locked --all-features -- --include-ignored
```

The test generates small fixtures and compares output shape, datatype,
byte order and every byte against h5py across 98 selections. It also checks
concurrent requests, corrupt chunks, truncated files and unsupported features.

## Python

Install the published wheel from PyPI.

```sh
python -m pip install h5rs
```

The release builds wheels for CPython 3.10–3.15 on Windows x64, Linux x64
(glibc 2.28 or newer) and macOS Apple Silicon. Building from source requires
Rust, CMake and a native C toolchain. For a development build, activate a
virtual environment and run the following from the repository root.

```sh
python -m pip install "maturin>=1.16,<2"
maturin develop --release --locked
```

```python
import h5rs

pool = h5rs.ReadPool(threads=8, concurrent_requests=8)
file = h5rs.File("distance_000.h5", pool)
tile = file["channel_0"][100:612, 0:512]
```

The Python reader accepts one slice per axis and returns a NumPy
view backed by the Rust output allocation. It releases the GIL while
opening files, obtaining dataset metadata, reading and decoding regions,
and releasing file or dataset handles. HDF5 metadata access is serialized
within the process. The local read-only HDF5 driver can take a shared file lock.
To open a remote object, use `h5rs.File.open_s3(url, pool)` with a public
or presigned HTTPS GET URL for your S3-compatible endpoint. Use the same
dataset and slice API.

On Linux x86-64 compute nodes, the PyPI wheel automatically uses SSE2 to
undo HDF5 Shuffle for 2-, 4- and 8-byte elements. Its zlib-rs backend selects
supported CPU features at runtime for GZIP decoding. SIMD applies after the
chunks arrive from disk or S3. Check the Python platform from the same
environment used by the job.

```sh
python -c "import sysconfig; print(sysconfig.get_platform())"
```

### S3 client settings and errors (since 0.2.1)

Reuse an S3 client across files that share a TLS and timeout configuration.
Python timeout values are in seconds. The request timeout applies to each
GET attempt, including its response body.

```python
client = h5rs.S3Client(ca_bundle="/etc/certs/minio-ca.pem",
                      connect_timeout=5.0, request_timeout=20.0)
pool = h5rs.ReadPool(threads=8, concurrent_requests=8, max_s3_gets=32)
files = h5rs.open_s3_many(urls, pool, client=client)
file = h5rs.File.open_s3(url, pool, client=client, refresh_url=sign_get)
```

The explicit PEM bundle takes precedence over `SSL_CERT_FILE`, then
`AWS_CA_BUNDLE`. A selected bundle supplies the trusted roots. The built-in
WebPKI roots are used when all three are unset. Configure CA and timeouts
directly on `File.open_s3` for a single file. Use a shared client for
repeated opens with custom settings. Default opens share a client for the
current environment trust settings. Synchronous and asynchronous HTTP
each maintain their own connection pool, and each object retains its
own ETag and URL-refresh settings.

Remote failures are exposed as `h5rs.S3Error`, an `OSError` subclass.
`kind` identifies errors such as `dns`, `tls`, `connect`, `timeout`,
and `http`. `status_code` carries the unexpected HTTP status, if
available. `reason` describes the cause without including signed URLs.

### Viewer APIs

This configuration matches a benchmark starting point for five independent
channel reads per viewer and three simultaneous viewers. Reuse the pool and
the open dataset handles across requests.

```python
import h5rs

pool = h5rs.ReadPool(threads=4, concurrent_requests=15, max_s3_gets=32)
file = h5rs.File.open_s3(
    url,
    pool,
    prefetch_header=True,
    preload_chunk_index=True,
    max_range_chunks=128,
    max_range_bytes=2 * 1024**2,
    max_gap_bytes=64 * 1024,
)
distance = file["distance"][1000:1500]
channel = file["channel_0"]
tile, overview = h5rs.read_many([
    (channel, (slice(1000, 1500), slice(0, 512))),
    (channel, (slice(1500, 2000, 4), slice(0, 512))),
])
envelope = channel.read_minmax((slice(1000, 1500), slice(0, 512)), block=8)
```

Pass `refresh_url=sign_get` when `sign_get` can supply a fresh URL for the
same object path. The callback can run
on a worker thread. Keep it independent of h5rs. When a GET receives HTTP 401
or 403, reads sharing the handle reuse a refreshed URL and retry once. The
object size and ETag remain pinned. Credential discovery and URL signing
stay with the caller. Both path-style and virtual-hosted HTTPS URLs work
when the endpoint supports conditional byte ranges.

`max_s3_gets` enables the async HTTP transport for chunks (the
`s3-async-io` Cargo feature). The limit is shared by files using the same
pool. Tokio performs the GETs, and Rayon decodes each completed range.
Batch coordination runs on the synchronous caller or, for async Rust reads
and Python `read_many`, in Tokio's blocking pool.
HDF5 metadata reads and contiguous spans use the synchronous transport.
Python calls wait for their results with the GIL released during native
work. In an asynchronous web route, dispatch the synchronous call through
the web framework's thread pool. On a cluster, size `threads` using the CPUs
allocated to the job and the number of Python processes sharing those CPUs.

Use `open_s3_many` when opening several URLs together. Chunk index preloading
occurs when each dataset is opened and falls back to on-demand lookup if the
RAM budget is reached. Header prefetch and index preloading are independent.

The decoded cache is opt-in and bounded per dataset handle. Clones of a
cached handle share its entries. For repeated scrolling, try
`channel = channel.with_chunk_cache(32 * 1024**2)` and reuse that handle.
Five separate caches at that size can hold up to 160 MiB of decoded buffers.
Range grouping limits `max_range_chunks`, `max_range_bytes` and
`max_gap_bytes` allow extra bytes to be traded for fewer requests.
`max_gap_bytes` counts all unused bytes between chunks in one grouped GET
and defaults to zero.

Chunked step and reverse slices enumerate only chunks containing selected samples
and write into the packed result. Contiguous and compact strided reads use the
bounding region. Grouped S3 reads decode completed ranges as they arrive.
Within `read_many`, chunked selections using the same open remote file can
share range GETs. Overlapping selections using the same dataset path also
share decoding within each bounded planning window. Results retain input order.
Min/max uses all values in the bounding region and appends an axis of length two for
the minimum and maximum of each bin, including the final partial bin.
`dataset.read(selection, dtype="float32")` requests a float32 result.

Since 0.2.1, `dataset.read_mean(selection, block=64, axis=0)` streams source windows
for mean bins. The staging buffer is at most 8 MiB, plus the usual chunk
scratch space and reduced arrays. Means use float64 accumulation and output,
propagate NaNs and include the final partial bin. Bins are anchored at the
start of the requested slice. For a continuous pyramid across files, align
selections to the same logical bin boundaries or combine partial sums using
their sample counts in the caller.

Use the transport and mean benchmark to measure TLS handshakes and
incremental peak memory with a local HTTPS fixture. It requires OpenSSL
to generate a temporary test CA.

```sh
python benches/s3_mean.py target/s3-mean.json
```

Run the S3 viewer benchmark from a development environment. It uses two
synthetic HDF5 files, five channels, a local HTTP Range server and a
configurable delay on each response. The trace measures independent
optimizations and three concurrent viewers sharing handles.

```sh
python benches/viewer_s3.py target/viewer-s3.json --frames 12 --delay-ms 3
```

The GitHub and PyPI release procedure is in `RELEASE.md` in the repository.

### Tune S3 range reads

`python benches/s3_ranges.py results.json --frames 20` measures per-viewer p50
and p95 time until all five independent reads finish. The sweep covers 1, 2
and 4 MiB ranges and 8, 16 and 32 concurrent GETs with one or three viewers.
The benchmark records completed chunk ranges, payload bytes and cumulative filter
worker time via `ReadPool(..., metrics=True)` and `pool.read_metrics()`.
`pool.copy_metrics()` reports cumulative output-lock wait and copy times.
Worker time sums concurrent work. Use `--cache-mib 0 16 32` to compare decoded
cache budgets per dataset, starting each workload with an empty cache. The
local fixture also counts server-side GETs. For a real endpoint,
pass `--config workload.json` and supply the object URLs in environment variables.
To compare gap budgets at a fixed range size and request limit, run
`python benches/s3_ranges.py gaps.json --range-mib 2 --gets 32 --gap-kib 0 16 64 128 --viewers 3`.
The gap budget limits the total unused bytes included in each grouped GET.

With the development build, a local test with three viewers, five channels
per view and a 10 ms delay per GET produced these results for random jumps.
Each configuration used a 2 MiB range limit, 32 GET slots, four Rust workers
and no decoded cache. GET counts and payload sizes cover 72 views each.

| Gap budget | p95 time to all five channels | GETs | Payload |
| ---: | ---: | ---: | ---: |
| 0 KiB | 167 ms | 10,283 | 1.77 GiB |
| 16 KiB | 160 ms | 9,784 | 1.77 GiB |
| 64 KiB | 102 ms | 4,063 | 1.97 GiB |
| 128 KiB | 100 ms | 2,376 | 2.03 GiB |

Use the sweep on your own endpoint to account for its latency, available
bandwidth and the physical chunk layout of your files.

For example, the following configuration describes the generated fixture layout.
Replace the dataset names, bounds and distance length for your files. Each pair
in a channel tail specifies a half-open sensor slice. An empty list selects the
entire axis. The first axis is the distance axis.

```json
{
  "url_env": ["INSPECTION_A_URL", "INSPECTION_B_URL"],
  "rows": 16384, "tile_rows": 1024,
  "channels": [
    [0, "a", [[0, 2560]]], [0, "b", [[0, 2560]]],
    [0, "c", [[], [0, 40]]], [0, "d", [[], [0, 40]]],
    [1, "e", [[], [0, 40]]]
  ]
}
```

## Python benchmark for the 50 GB distance axis

The generator writes 50 approximately 1 GB shards by default. Each holds
four fully allocated uncompressed 2D datasets of shape `(122112, 1024)`
with `uint16` samples and `(256, 256)` chunks. The distance axis is the
first dimension. Each file stores its starting distance and 0.25 m spacing.
The separate `index.h5` lists filenames, half-open global row and distance
intervals and the physical file sizes.

```sh
python -m pip install "h5py>=3.16,<4"
python benches/distance_50gb/generate.py target/distance-50gb
python benches/distance_50gb/benchmark.py target/distance-50gb/index.h5 target/distance-50gb/results.json
```

The script loads `index.h5` once with h5py before timing. Both backends use
the same in-memory distance lookup and concatenate NumPy arrays for
cross-file requests. The benchmark verifies 99 selections
including all 49 file boundaries, times 4,096 random 512 × 512 tiles
per configuration and scans the full logical payload with each library.
File and dataset open times are recorded separately. OS cache state is
uncontrolled.

To compare scan concurrency and simulate a viewer on the same corpus:

```sh
python benches/distance_50gb/viewer.py target/distance-50gb/index.h5 target/distance-50gb/results-viewer.json
```

Each library runs with 1, 4 and 8 Python threads. The h5rs worker pool has
eight Rust workers in every configuration. Every full scan reads all four
channels in each file with 4,096-row requests. The threaded runs submit
requests in scan order with at most two outstanding requests per Python
thread.

A viewport contains eight 512 × 512 tiles, with two tiles per channel.
The scroll simulation runs five left-to-right traces at 60 Hz and prefetches
up to three future views. The visible range moves by 256 rows per frame,
so consecutive viewports overlap. Scroll latency measures how long a
viewport's data is late relative to the scheduled frame. Jump latency
measures the time until all eight tiles are ready after each of 256
random jumps. The simulation measures the data path through NumPy.

To simulate two visible datasets with one full-width request per dataset:

```sh
python benches/distance_50gb/viewer.py target/distance-50gb/index.h5 target/distance-50gb/results-viewer-datasets-2.json --datasets 2 --request-columns 1024 --python-threads 1 2 --viewer-only --warm-jumps
```

With one Python thread the two requests run in sequence. With two threads
both can be in flight together. For jump measurements, `--warm-jumps`
replays the same trace once per configuration before timing.

To measure tiles of approximately 10 MB with 1, 2 and 8 simultaneous
Python callers:

```sh
python benches/distance_50gb/large_tiles.py target/distance-50gb/index.h5 target/distance-50gb/results-10mb.json
```

The default tile contains 4,864 × 1,024 `uint16` values. Each configuration
replays the same 512 selections once before timing two further replays.
Use `--backend h5py` for the reference reader.

## Local tile benchmark

```sh
python benches/make_fixture.py tiles.h5
cargo bench --locked --bench read_tiles -- tiles.h5
cargo bench --locked --features simd-deflate --bench read_tiles -- tiles.h5
```

The benchmark outputs one JSON record per combination of decoder, compression
pipeline, tile size and worker count. It measures warmed local reads by one
client on synthetic 4096 × 4096 numerical datasets with 256 × 256 chunks.
The default Rust Deflate backend is miniz_oxide. The `simd-deflate` feature
selects zlib-rs with runtime CPU feature detection. Python wheels enable this
feature. On x86-64, Shuffle decoding interleaves 2-, 4- and 8-byte elements
with SSE2. Other architectures and partial vector groups use scalar code.

One Windows x64 run on an AMD Ryzen 7 9800X3D used 256 warmed requests per
combination, Rust 1.95.0, bundled HDF5 2.2.0 and gzip level 4. These were the
results for 512 × 512 tiles crossing nine Shuffle + Deflate chunks.

| Backend | Workers | Tiles/s | p95 |
| --- | ---: | ---: | ---: |
| miniz_oxide | 1 | 741 | 1.55 ms |
| miniz_oxide | 8 | 1,928 | 0.76 ms |
| zlib-rs | 1 | 1,037 | 1.32 ms |
| zlib-rs | 8 | 2,351 | 0.65 ms |

The comparison covers the full read path and changes the Deflate backend.
It does not isolate the speedup due to SIMD instructions.
