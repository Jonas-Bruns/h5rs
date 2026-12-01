use super::*;
use std::collections::HashMap;

type Request = (Dataset, Vec<Range<u64>>, Vec<isize>);

/// Read in input order. Chunked selections on the same open remote file share
/// a bounded range plan. Other requests use their normal independent read path.
pub async fn read_many(requests: Vec<Request>) -> Result<Vec<Region>, Error> {
    let count = requests.len();
    let mut groups = Vec::<Vec<(usize, Dataset, Selection, Vec<isize>)>>::new();
    let mut by_file = HashMap::new();
    for (index, (ds, ranges, steps)) in requests.into_iter().enumerate() {
        let sel = ds.strided_selection(&ranges, &steps)?;
        #[cfg(feature = "s3")]
        let shared = matches!(ds.file.0.raw, RawFile::Remote(_))
            && matches!(ds.handle.storage, metadata::Storage::Chunked);
        #[cfg(not(feature = "s3"))]
        let shared = false;
        let key = Arc::as_ptr(&ds.file.0) as usize;
        let group = if shared {
            let (g, bytes) = by_file.entry(key).or_insert((groups.len(), 0usize));
            if sel.output.len > ds.file.0.limits.max_output_bytes - *bytes
                || groups.get(*g).is_some_and(|group| group.len() >= 64)
            {
                *g = groups.len();
                *bytes = 0;
            }
            *bytes += sel.output.len;
            *g
        } else {
            groups.len()
        };
        if group == groups.len() {
            groups.push(Vec::new());
        }
        groups[group].push((index, ds, sel, steps));
    }
    let pending = groups.into_iter().map(|mut group| async move {
        let pool = group[0].1.file.0.pool.clone();
        let remote_io = group[0].1.uses_async_chunk_io();
        pool.submit_read(remote_io, move || {
            if group.len() == 1 {
                let (i, ds, sel, steps) = group.pop().unwrap();
                return Ok(vec![(i, ds.read_steps(sel, &steps)?)]);
            }
            #[cfg(feature = "s3")]
            {
                read_group(group)
            }
            #[cfg(not(feature = "s3"))]
            {
                unreachable!("local groups are independent")
            }
        })
        .await
    });
    let mut results: Vec<_> = (0..count).map(|_| None).collect();
    for group in futures_util::future::join_all(pending).await {
        for (i, region) in group? {
            results[i] = Some(region);
        }
    }
    Ok(results.into_iter().map(Option::unwrap).collect())
}

#[cfg(feature = "s3")]
struct Output {
    ds: Dataset,
    selection: Selection,
    bytes: parking_lot::Mutex<Vec<u8>>,
    index: usize,
}

#[cfg(feature = "s3")]
impl Output {
    fn copy(&self, origin: [u64; 3], data: Option<&[u8]>) {
        self.ds.file.0.pool.copy_with_lock(&self.bytes, |bytes| {
            self.selection.copy_chunk(
                origin,
                region::padded(&self.ds.metadata.chunks, 1),
                self.ds.chunk,
                data,
                &self.ds.metadata.fill_value,
                bytes,
            );
        });
    }
}

#[cfg(feature = "s3")]
fn read_group(
    group: Vec<(usize, Dataset, Selection, Vec<isize>)>,
) -> Result<Vec<(usize, Region)>, Error> {
    let mut outputs = Vec::new();
    for (index, ds, selection, _) in group {
        let bytes = parking_lot::Mutex::new(error::zeroed(selection.output.len)?);
        outputs.push(Output {
            index,
            ds,
            selection,
            bytes,
        });
    }
    let file = &outputs[0].ds.file.0;
    let RawFile::Remote(object) = &file.raw else {
        unreachable!()
    };
    let limits = SpanLimits {
        chunks: object.options.max_range_chunks,
        bytes: object.options.max_range_bytes,
        gaps: object
            .options
            .max_gap_bytes
            .min(object.options.max_range_bytes),
    };
    let budget = file
        .limits
        .max_chunk_bytes
        .saturating_mul(2)
        .saturating_add(1);
    let mut jobs = Vec::new();
    // Resolve equal paths within this immutable file once before visiting chunks.
    let mut identities = HashMap::new();
    let ids: Vec<_> = outputs
        .iter()
        .enumerate()
        .map(|(i, out)| *identities.entry(out.ds.name.as_ref()).or_insert(i))
        .collect();
    let mut targets = HashMap::<(usize, [u64; 3]), Vec<usize>>::new();
    let mut used = 0usize;
    for (i, out) in outputs
        .iter()
        .enumerate()
        .filter(|(_, o)| o.selection.output.len > 0)
    {
        let ds = &out.ds;
        let key = ids[i];
        let chunk_shape = region::padded(&ds.metadata.chunks, 1);
        for origin in out.selection.chunk_origins(chunk_shape) {
            if let Some(data) = ds.cache.as_ref().and_then(|cache| cache.lock().get(origin)) {
                out.copy(origin, Some(&data));
                continue;
            }
            if let Some(list) = targets.get_mut(&(key, origin)) {
                list.push(i);
                continue;
            }
            let loc = match ds.handle.prepared_index() {
                Some(index) => index.location(origin),
                None => ds
                    .handle
                    .chunk_location(&origin[3 - ds.metadata.shape.len()..])?,
            };
            let Some(location) = loc else {
                out.copy(origin, None);
                continue;
            };
            let size = file
                .raw
                .validate_chunk(&location, file.limits.max_chunk_bytes)?;
            let reserve = size
                .saturating_add(ds.chunk.len.saturating_add(4).saturating_mul(2))
                .saturating_add(limits.gaps);
            if !jobs.is_empty() && (jobs.len() >= 65536 || reserve > budget.saturating_sub(used)) {
                flush(&outputs, &mut jobs, &targets, &ids, limits)?;
                jobs.clear();
                targets.clear();
                used = 0;
            }
            targets.insert((key, origin), vec![i]);
            jobs.push((
                i,
                ChunkJob {
                    origin,
                    location: Some(location),
                    size,
                },
            ));
            used = used.saturating_add(reserve);
        }
    }
    flush(&outputs, &mut jobs, &targets, &ids, limits)?;
    Ok(outputs
        .into_iter()
        .map(|o| {
            (
                o.index,
                Region {
                    shape: o.selection.shape,
                    dtype: o.ds.metadata.dtype,
                    bytes: o.bytes.into_inner(),
                },
            )
        })
        .collect())
}

#[cfg(feature = "s3")]
fn flush(
    outputs: &[Output],
    planned: &mut [(usize, ChunkJob)],
    targets: &HashMap<(usize, [u64; 3]), Vec<usize>>,
    ids: &[usize],
    limits: SpanLimits,
) -> Result<(), Error> {
    planned.sort_unstable_by_key(|(_, job)| job.location.unwrap().offset);
    let jobs: Vec<_> = planned.iter().map(|(_, j)| *j).collect();
    let spans = read_spans(&jobs, limits);
    outputs[0].ds.visit_spans(&spans, |span, bytes| {
        span.jobs.par_iter().enumerate().try_for_each(|(n, job)| {
            let ds = &outputs[planned[span.first + n].0].ds;
            let data = ds.decode_chunk(job, Cow::Borrowed(span.chunk_bytes(job, &bytes)))?;
            let consumers = &targets[&(ids[planned[span.first + n].0], job.origin)];
            for &i in consumers {
                outputs[i].copy(job.origin, Some(&data));
            }
            let mut caches = consumers
                .iter()
                .filter_map(|&i| outputs[i].ds.cache.as_ref())
                .peekable();
            if caches.peek().is_some() {
                let shared = Arc::new(data.into_owned());
                for cache in caches {
                    cache.lock().insert(job.origin, shared.clone());
                }
            }
            Ok(())
        })
    })
}
