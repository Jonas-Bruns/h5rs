use std::ops::Range;

use rayon::prelude::*;

use crate::Error;

/// Row-major byte strides with virtual leading axes of length one.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    row: usize,
    plane: usize,
    pub len: usize,
}

impl Layout {
    pub(crate) fn new(shape: &[u64], item_size: usize, kind: &'static str) -> Result<Self, Error> {
        if shape.contains(&0) {
            return Ok(Self {
                row: 0,
                plane: 0,
                len: 0,
            });
        }
        let [z, y, x] = padded(shape, 1);
        let multiply = |size: usize, count| {
            usize::try_from(count)
                .ok()
                .and_then(|count| size.checked_mul(count))
                .ok_or(Error::Overflow(kind))
        };
        let row = multiply(item_size, x)?;
        let plane = multiply(row, y)?;
        let len = multiply(plane, z)?;
        Ok(Self { row, plane, len })
    }

    fn offset(self, depth: usize, row: usize, column_bytes: usize) -> usize {
        depth * self.plane + row * self.row + column_bytes
    }
}

pub(crate) struct Selection {
    pub start: [u64; 3],
    pub end: [u64; 3],
    pub shape: Vec<u64>,
    pub output: Layout,
    steps: [isize; 3],
}

impl Selection {
    pub(crate) fn read_contiguous(
        &self,
        source: Layout,
        shape: [u64; 3],
        item_size: usize,
        output: &mut [u8],
        read: impl Fn(usize, &mut [u8]) -> Result<(), Error> + Sync,
    ) -> Result<(), Error> {
        let [z, y, x] = self.start.map(|value| value as usize);
        let column = x * item_size;
        let rows = (self.end[1] - self.start[1]) as usize;
        if self.output.plane == source.plane {
            return read(source.offset(z, 0, 0), output);
        }
        if self.output.row == shape[2] as usize * item_size {
            return output
                .par_chunks_mut(self.output.plane)
                .enumerate()
                .try_for_each(|(plane, bytes)| read(source.offset(z + plane, y, 0), bytes));
        }
        output
            .par_chunks_mut(self.output.row)
            .enumerate()
            .try_for_each(|(row, bytes)| {
                read(source.offset(z + row / rows, y + row % rows, column), bytes)
            })
    }

    pub(crate) fn chunk_origins(&self, chunks: [u64; 3]) -> impl Iterator<Item = [u64; 3]> + '_ {
        let axis_origins = move |axis: usize| {
            let width = chunks[axis];
            let step = self.steps[axis].unsigned_abs() as u64;
            let first = self.first(axis);
            let end = self.end[axis];
            let mut next = first;
            std::iter::from_fn(move || {
                if next >= end {
                    return None;
                }
                let origin = next / width * width;
                let boundary = origin.saturating_add(width);
                next = first.saturating_add((boundary - first).div_ceil(step).saturating_mul(step));
                Some(origin)
            })
        };
        axis_origins(0).flat_map(move |z| {
            axis_origins(1).flat_map(move |y| axis_origins(2).map(move |x| [z, y, x]))
        })
    }

    fn first(&self, axis: usize) -> u64 {
        let start = self.start[axis];
        if self.steps[axis] >= 0 || self.end[axis] == start {
            return start;
        }
        start + (self.end[axis] - start - 1) % self.steps[axis].unsigned_abs() as u64
    }

    pub(crate) fn new(
        ranges: &[Range<u64>],
        extents: &[u64],
        item_size: usize,
    ) -> Result<Self, Error> {
        Self::strided(ranges, extents, item_size, &[1; 3][..extents.len()])
    }

    pub(crate) fn strided(
        ranges: &[Range<u64>],
        extents: &[u64],
        item_size: usize,
        strides: &[isize],
    ) -> Result<Self, Error> {
        if ranges.len() != extents.len() {
            return Err(Error::SelectionRank {
                expected: extents.len(),
                actual: ranges.len(),
            });
        }
        if ranges.len() != strides.len() || strides.contains(&0) {
            return Err(Error::InvalidTransform);
        }
        let mut start = [0; 3];
        let mut end = [1; 3];
        let mut shape = Vec::with_capacity(extents.len());
        for (axis, (range, &extent)) in ranges.iter().zip(extents).enumerate() {
            if range.start > range.end || range.end > extent {
                return Err(Error::SelectionBounds {
                    axis,
                    start: range.start,
                    end: range.end,
                    extent,
                });
            }
            let normalized = 3 - extents.len() + axis;
            start[normalized] = range.start;
            end[normalized] = range.end;
            shape.push((range.end - range.start).div_ceil(strides[axis].unsigned_abs() as u64));
        }
        let output = Layout::new(&shape, item_size, "output")?;
        let mut steps = [1; 3];
        steps[3 - strides.len()..].copy_from_slice(strides);
        Ok(Self {
            steps,
            start,
            end,
            shape,
            output,
        })
    }

    pub(crate) fn copy_chunk(
        &self,
        origin: [u64; 3],
        chunk_shape: [u64; 3],
        chunk_layout: Layout,
        data: Option<&[u8]>,
        fill: &[u8],
        output: &mut [u8],
    ) {
        let begin = std::array::from_fn::<_, 3, _>(|axis| origin[axis].max(self.start[axis]));
        let end = std::array::from_fn::<_, 3, _>(|axis| {
            origin[axis]
                .saturating_add(chunk_shape[axis])
                .min(self.end[axis])
        });
        if self.steps != [1; 3] {
            let indices = |axis: usize| {
                let step = self.steps[axis].unsigned_abs() as u64;
                let first = self.first(axis);
                let lo = begin[axis].saturating_sub(first).div_ceil(step);
                let hi = end[axis].saturating_sub(first).div_ceil(step);
                (lo..hi).map(move |i| {
                    let coord = first + i * step;
                    let dest = if self.steps[axis] > 0 {
                        i
                    } else {
                        (self.end[axis] - 1 - coord) / step
                    };
                    ((coord - origin[axis]) as usize, dest as usize)
                })
            };
            for (sz, dz) in indices(0) {
                for (sy, dy) in indices(1) {
                    if self.steps[2] == 1 {
                        let width = (end[2] - begin[2]) as usize * fill.len();
                        let src = chunk_layout.offset(
                            sz,
                            sy,
                            (begin[2] - origin[2]) as usize * fill.len(),
                        );
                        let dst = self.output.offset(
                            dz,
                            dy,
                            (begin[2] - self.start[2]) as usize * fill.len(),
                        );
                        if let Some(data) = data {
                            output[dst..dst + width].copy_from_slice(&data[src..src + width]);
                        } else {
                            for elem in output[dst..dst + width].chunks_exact_mut(fill.len()) {
                                elem.copy_from_slice(fill);
                            }
                        }
                    } else {
                        for (sx, dx) in indices(2) {
                            let src = chunk_layout.offset(sz, sy, sx * fill.len());
                            let dst = self.output.offset(dz, dy, dx * fill.len());
                            output[dst..dst + fill.len()]
                                .copy_from_slice(data.map_or(fill, |d| &d[src..src + fill.len()]));
                        }
                    }
                }
            }
            return;
        }
        // Both layouts have been checked for overflow. Differences within an
        // intersection fit their corresponding layout strides.
        let width = (end[2] - begin[2]) as usize * fill.len();
        let dst_column = (begin[2] - self.start[2]) as usize * fill.len();
        let src_column = (begin[2] - origin[2]) as usize * fill.len();
        for z in begin[0]..end[0] {
            for y in begin[1]..end[1] {
                let dst = self.output.offset(
                    (z - self.start[0]) as usize,
                    (y - self.start[1]) as usize,
                    dst_column,
                );
                let row = &mut output[dst..dst + width];
                if let Some(data) = data {
                    let src = chunk_layout.offset(
                        (z - origin[0]) as usize,
                        (y - origin[1]) as usize,
                        src_column,
                    );
                    row.copy_from_slice(&data[src..src + width]);
                } else {
                    for element in row.chunks_exact_mut(fill.len()) {
                        element.copy_from_slice(fill);
                    }
                }
            }
        }
    }
}

pub(crate) fn padded(shape: &[u64], leading: u64) -> [u64; 3] {
    let mut normalized = [leading; 3];
    normalized[3 - shape.len()..].copy_from_slice(shape);
    normalized
}

pub(crate) fn windows(
    range: Range<u64>,
    length: u64,
    alignment: u64,
) -> impl Iterator<Item = Range<u64>> {
    let mut start = range.start;
    std::iter::from_fn(move || {
        if start == range.end {
            return None;
        }
        let mut end = start.saturating_add(length).min(range.end);
        if end < range.end && length >= alignment {
            end -= end % alignment;
        }
        let window = start..end;
        start = end;
        Some(window)
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_reverse_uses_packed_shape_and_skips_empty_chunks() {
        let selection = Selection::strided(&[1..32, 0..21], &[32, 21], 2, &[-12, 10]).unwrap();
        assert_eq!(selection.shape, [3, 3]);
        assert_eq!(
            selection.chunk_origins([1, 4, 8]).collect::<Vec<_>>(),
            vec![
                [0, 4, 0],
                [0, 4, 8],
                [0, 4, 16],
                [0, 16, 0],
                [0, 16, 8],
                [0, 16, 16],
                [0, 28, 0],
                [0, 28, 8],
                [0, 28, 16]
            ]
        );
        let mut output = vec![0; 18];
        let layout = Layout::new(&[4, 8], 2, "chunk").unwrap();
        for origin in selection.chunk_origins([1, 4, 8]) {
            let raw: Vec<_> = (0..4)
                .flat_map(|y| {
                    (0..8).flat_map(move |x| {
                        (((y + origin[1]) * 32 + x + origin[2]) as u16).to_le_bytes()
                    })
                })
                .collect();
            selection.copy_chunk(origin, [1, 4, 8], layout, Some(&raw), &[0, 0], &mut output);
        }
        let expected: Vec<_> = [31, 19, 7]
            .into_iter()
            .flat_map(|y| {
                [0, 10, 20]
                    .into_iter()
                    .flat_map(move |x| ((y * 32 + x) as u16).to_le_bytes())
            })
            .collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn checks_size_overflow_and_preserves_empty_shape() {
        let ranges = [0..u64::MAX, 0..2];
        let extents = [u64::MAX, 2];
        assert!(matches!(
            Selection::new(&ranges, &extents, 8),
            Err(Error::Overflow("output"))
        ));
        let selection = Selection::new(&[0..u64::MAX, 2..2], &extents, 8).unwrap();
        assert_eq!(selection.shape, [u64::MAX, 0]);
        assert_eq!(selection.output.len, 0);
    }
}
