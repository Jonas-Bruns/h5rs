use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use async_lock::Semaphore;
use futures_channel::oneshot;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::Error;

/// A worker pool and admission limit shared by one or more HDF5 files.
#[derive(Clone)]
pub struct ReadPool(Arc<Inner>);

struct Inner {
    workers: ThreadPool,
    metrics: OnceLock<Counters>,
    permits: Arc<Semaphore>,
    #[cfg(feature = "s3-async-io")]
    transport: Option<Arc<crate::s3_async::Transport>>,
}

#[derive(Default)]
struct Counters {
    ranges: AtomicU64,
    bytes: AtomicU64,
    decode_ns: AtomicU64,
    copy_wait_ns: AtomicU64,
    copy_ns: AtomicU64,
}

impl ReadPool {
    /// Allow at most `concurrent_requests` requests to allocate scratch and
    /// produce results at once, using at most `threads` worker threads.
    pub fn new(threads: usize, concurrent_requests: usize) -> Result<Self, Error> {
        if threads == 0 || threads > rayon::max_num_threads() || concurrent_requests == 0 {
            return Err(Error::InvalidConcurrency);
        }
        let workers = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("h5rs-{index}"))
            .build()?;
        Ok(Self(Arc::new(Inner {
            workers,
            metrics: OnceLock::new(),
            permits: Arc::new(Semaphore::new(concurrent_requests)),
            #[cfg(feature = "s3-async-io")]
            transport: None,
        })))
    }

    /// Limit simultaneous asynchronous data GETs across all S3 handles using
    /// this pool. HDF5 metadata continues to use synchronous I/O.
    #[cfg(feature = "s3-async-io")]
    pub fn with_s3_io(
        threads: usize,
        concurrent_requests: usize,
        max_s3_gets: usize,
    ) -> Result<Self, Error> {
        let mut pool = Self::new(threads, concurrent_requests)?;
        Arc::get_mut(&mut pool.0)
            .expect("new pool has one owner")
            .transport = Some(crate::s3_async::Transport::new(max_s3_gets)?);
        Ok(pool)
    }

    #[cfg(feature = "s3-async-io")]
    pub(crate) fn s3_transport(&self) -> Option<&Arc<crate::s3_async::Transport>> {
        self.0.transport.as_ref()
    }

    pub(crate) fn shared() -> Result<Self, Error> {
        static POOL: OnceLock<ReadPool> = OnceLock::new();
        static INIT: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        if let Some(pool) = POOL.get() {
            return Ok(pool.clone());
        }
        let _guard = INIT.lock();
        if let Some(pool) = POOL.get() {
            return Ok(pool.clone());
        }
        let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(8));
        let pool = Self::new(threads, threads)?;
        let _ = POOL.set(pool.clone());
        Ok(pool)
    }

    /// Enable aggregate measurements across all handles sharing this pool.
    pub fn enable_metrics(&self) {
        self.0.metrics.get_or_init(Counters::default);
    }

    /// Completed remote chunk ranges, payload bytes and cumulative filter nanoseconds.
    pub fn metrics(&self) -> (u64, u64, u64) {
        self.0.metrics.get().map_or((0, 0, 0), |m| {
            (
                m.ranges.load(Ordering::Relaxed),
                m.bytes.load(Ordering::Relaxed),
                m.decode_ns.load(Ordering::Relaxed),
            )
        })
    }

    /// Cumulative nanoseconds waiting for grouped output locks and copying into them.
    pub fn copy_metrics(&self) -> (u64, u64) {
        self.0.metrics.get().map_or((0, 0), |m| {
            (
                m.copy_wait_ns.load(Ordering::Relaxed),
                m.copy_ns.load(Ordering::Relaxed),
            )
        })
    }

    pub(crate) fn copy_with_lock<T>(
        &self,
        output: &parking_lot::Mutex<T>,
        copy: impl FnOnce(&mut T),
    ) {
        let Some(m) = self.0.metrics.get() else {
            copy(&mut output.lock());
            return;
        };
        let before_lock = Instant::now();
        let mut output = output.lock();
        let acquired = Instant::now();
        copy(&mut output);
        drop(output);
        let done = Instant::now();
        m.copy_wait_ns.fetch_add(
            (acquired - before_lock).as_nanos() as u64,
            Ordering::Relaxed,
        );
        m.copy_ns
            .fetch_add((done - acquired).as_nanos() as u64, Ordering::Relaxed);
    }

    #[cfg(feature = "s3")]
    pub(crate) fn record_range(&self, len: usize) {
        if let Some(m) = self.0.metrics.get() {
            m.ranges.fetch_add(1, Ordering::Relaxed);
            m.bytes.fetch_add(len as u64, Ordering::Relaxed);
        }
    }

    pub(crate) fn timed_decode<T>(&self, decode: impl FnOnce() -> T) -> T {
        let Some(m) = self.0.metrics.get() else {
            return decode();
        };
        let start = Instant::now();
        let data = decode();
        m.decode_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        data
    }

    pub(crate) fn threads(&self) -> usize {
        self.0.workers.current_num_threads()
    }

    pub(crate) fn run<T: Send>(
        &self,
        remote_io: bool,
        read: impl FnOnce() -> Result<T, Error> + Send,
    ) -> Result<T, Error> {
        let _permit = self.0.permits.acquire_blocking();
        if remote_io {
            read()
        } else {
            self.compute(read)
        }
    }

    pub(crate) fn compute<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        self.0.workers.install(work)
    }

    #[cfg(feature = "s3-async-io")]
    pub(crate) fn workers(&self) -> &ThreadPool {
        &self.0.workers
    }

    pub(crate) async fn submit<T: Send + 'static>(
        &self,
        read: impl FnOnce() -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        self.submit_read(false, read).await
    }

    pub(crate) async fn submit_read<T: Send + 'static>(
        &self,
        remote_io: bool,
        read: impl FnOnce() -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        let permit = self.0.permits.acquire_arc().await;
        let (send, receive) = oneshot::channel();
        // Keep the slot with the worker until completion, then with any result
        // still queued for the caller. Dropping the future releases a queued
        // result, while already-running work keeps its slot.
        let job = move || {
            if !send.is_canceled() {
                // Rayon aborts on unhandled panics in detached jobs. The waiter
                // receives WorkerTerminated if an unexpected panic unwinds here.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(read));
                let _ = send.send((result.unwrap_or(Err(Error::WorkerTerminated)), permit));
            }
        };
        #[cfg(not(feature = "s3-async-io"))]
        debug_assert!(!remote_io);
        #[cfg(feature = "s3-async-io")]
        if let Some(transport) = self.s3_transport().filter(|_| remote_io) {
            transport.spawn_coordinator(job);
        } else {
            self.0.workers.spawn(job);
        }
        #[cfg(not(feature = "s3-async-io"))]
        self.0.workers.spawn(job);
        let (result, _permit) = receive.await.map_err(|_| Error::WorkerTerminated)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::sync::mpsc;
    use std::task::{Context, Poll, Waker};

    use super::*;

    #[test]
    fn async_wait_yields_and_canceled_work_holds_its_permit_until_done() {
        let pool = ReadPool::new(1, 1).unwrap();
        let (started, running) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let mut first = Box::pin(pool.submit(move || {
            started.send(()).unwrap();
            blocked.recv().unwrap();
            Ok(())
        }));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(first.as_mut().poll(&mut context), Poll::Pending));
        running
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        drop(first);

        let mut second = Box::pin(pool.submit(|| Ok(42)));
        assert!(matches!(second.as_mut().poll(&mut context), Poll::Pending));
        release.send(()).unwrap();
        assert_eq!(pollster::block_on(second).unwrap(), 42);
    }
}
