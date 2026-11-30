use crate::{error::zeroed, Error};

pub(crate) fn restore(data: &[u8], item_size: usize) -> Result<Vec<u8>, Error> {
    let mut output = zeroed(data.len())?;
    let elements = data.len() / item_size;
    let restored = match item_size {
        #[cfg(target_arch = "x86_64")]
        // SSE2 is part of the x86-64 baseline. The helper only touches complete
        // groups of 16 elements in the source planes and destination.
        2 => unsafe { x86::restore::<2>(data, &mut output, elements) },
        #[cfg(target_arch = "x86_64")]
        4 => unsafe { x86::restore::<4>(data, &mut output, elements) },
        #[cfg(target_arch = "x86_64")]
        8 => unsafe { x86::restore::<8>(data, &mut output, elements) },
        _ => 0,
    };
    for (byte, plane) in data[..elements * item_size]
        .chunks(elements.max(1))
        .enumerate()
    {
        for (index, &value) in plane.iter().enumerate().skip(restored) {
            output[index * item_size + byte] = value;
        }
    }
    output[elements * item_size..].copy_from_slice(&data[elements * item_size..]);
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
        _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi8,
    };

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn restore<const WIDTH: usize>(
        source: &[u8],
        output: &mut [u8],
        elements: usize,
    ) -> usize {
        let complete = elements / 16 * 16;
        for start in (0..complete).step_by(16) {
            // SAFETY: Each load is within its byte plane. Each unaligned
            // store is within this group's WIDTH * 16 destination bytes.
            unsafe {
                let mut lanes: [__m128i; WIDTH] = std::array::from_fn(|byte| {
                    _mm_loadu_si128(source.as_ptr().add(byte * elements + start).cast())
                });
                let mut group = 1;
                while group < WIDTH {
                    let old = lanes;
                    for base in (0..WIDTH).step_by(2 * group) {
                        for part in 0..group {
                            let left = old[base + part];
                            let right = old[base + group + part];
                            let (lo, hi) = match group {
                                1 => (
                                    _mm_unpacklo_epi8(left, right),
                                    _mm_unpackhi_epi8(left, right),
                                ),
                                2 => (
                                    _mm_unpacklo_epi16(left, right),
                                    _mm_unpackhi_epi16(left, right),
                                ),
                                _ => (
                                    _mm_unpacklo_epi32(left, right),
                                    _mm_unpackhi_epi32(left, right),
                                ),
                            };
                            lanes[base + 2 * part] = lo;
                            lanes[base + 2 * part + 1] = hi;
                        }
                    }
                    group *= 2;
                }
                for (index, lane) in lanes.into_iter().enumerate() {
                    _mm_storeu_si128(
                        output.as_mut_ptr().add(start * WIDTH + index * 16).cast(),
                        lane,
                    );
                }
            }
        }
        complete
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn restores_full_vectors_partial_vectors_and_trailing_bytes() {
        for width in [2, 4, 8] {
            for count in [1, 15, 16, 17, 32, 35, 256] {
                let mut expected: Vec<_> = (0..count * width)
                    .map(|index| (index * 137 + index / 11) as u8)
                    .collect();
                let mut planes: Vec<_> = (0..width)
                    .flat_map(|byte| {
                        expected
                            .iter()
                            .copied()
                            .skip(byte)
                            .step_by(width)
                            .take(count)
                    })
                    .collect();
                expected.push(99);
                planes.push(99);
                assert_eq!(super::restore(&planes, width).unwrap(), expected);
            }
        }
    }
}
