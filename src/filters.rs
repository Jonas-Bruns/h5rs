use std::borrow::Cow;

use flate2::{Decompress, FlushDecompress, Status};

use crate::{error::zeroed, Error, Filter};

pub(crate) const FLETCHER32_BYTES: usize = 4;

pub(crate) fn decode<'a>(
    mut data: Cow<'a, [u8]>,
    mask: u32,
    filters: &[Filter],
    decoded_size: usize,
    item_size: usize,
) -> Result<Cow<'a, [u8]>, Error> {
    let mut stage_size = if filters
        .iter()
        .enumerate()
        .any(|(index, filter)| *filter == Filter::Fletcher32 && mask & (1 << index) == 0)
    {
        decoded_size
            .checked_add(FLETCHER32_BYTES)
            .ok_or(Error::Overflow("Fletcher32 buffer"))?
    } else {
        decoded_size
    };
    for (index, filter) in filters.iter().enumerate().rev() {
        if mask & (1 << index) != 0 {
            continue;
        }
        data = match filter {
            Filter::Fletcher32 => {
                stage_size = decoded_size;
                verify_fletcher32(data)?
            }
            Filter::Deflate { .. } => Cow::Owned(inflate(&data, stage_size)?),
            Filter::Shuffle if item_size > 1 => {
                check_size(&data, stage_size)?;
                Cow::Owned(crate::unshuffle::restore(&data, item_size)?)
            }
            Filter::Shuffle => data,
        };
    }
    check_size(&data, decoded_size)?;
    Ok(data)
}

fn verify_fletcher32(data: Cow<'_, [u8]>) -> Result<Cow<'_, [u8]>, Error> {
    let length = data
        .len()
        .checked_sub(FLETCHER32_BYTES)
        .filter(|length| *length > 0)
        .ok_or(Error::InvalidChunk("missing Fletcher32 data or checksum"))?;
    let trailer = &data[length..];
    let [a, b, c, d] = fletcher32(&data[..length]).to_le_bytes();
    // HDF5 also accepts checksums from releases before 1.6.3, which swapped
    // the bytes within each 16-bit sum on little-endian hosts.
    if trailer != [a, b, c, d] && trailer != [b, a, d, c] {
        return Err(Error::InvalidChunk("Fletcher32 checksum mismatch"));
    }
    Ok(match data {
        Cow::Borrowed(bytes) => Cow::Borrowed(&bytes[..length]),
        Cow::Owned(mut bytes) => {
            bytes.truncate(length);
            Cow::Owned(bytes)
        }
    })
}

fn fletcher32(bytes: &[u8]) -> u32 {
    let (mut sum, mut accumulated) = (0_u32, 0_u32);
    let fold = |value| (value & 0xffff) + (value >> 16);
    // Fold at most every 360 big-endian words to keep both sums in u32.
    for block in bytes.chunks(720) {
        let mut words = block.chunks_exact(2);
        for word in &mut words {
            sum += u32::from(u16::from_be_bytes([word[0], word[1]]));
            accumulated += sum;
        }
        sum = fold(sum);
        accumulated = fold(accumulated);
        if let [last] = words.remainder() {
            sum += u32::from(*last) << 8;
            accumulated += sum;
            sum = fold(sum);
            accumulated = fold(accumulated);
        }
    }
    (fold(accumulated) << 16) | fold(sum)
}

fn check_size(data: &[u8], decoded_size: usize) -> Result<(), Error> {
    if data.len() != decoded_size {
        return Err(Error::InvalidChunk("unexpected decoded size"));
    }
    Ok(())
}

fn inflate(data: &[u8], decoded_size: usize) -> Result<Vec<u8>, Error> {
    // One extra byte lets the inflater reach the trailer and detects excess output.
    let capacity = decoded_size
        .checked_add(1)
        .ok_or(Error::Overflow("inflate buffer"))?;
    let mut output = zeroed(capacity)?;
    let mut decoder = Decompress::new(true);
    let status = decoder.decompress(data, &mut output, FlushDecompress::Finish)?;
    if status != Status::StreamEnd
        || decoder.total_out() != decoded_size as u64
        || decoder.total_in() != data.len() as u64
    {
        return Err(Error::InvalidChunk("unexpected deflate stream length"));
    }
    output.truncate(decoded_size);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::{write::ZlibEncoder, Compression};

    use super::*;

    #[test]
    fn validates_fletcher32_trailer_and_filter_mask() {
        let payload = [1, 2, 3];
        for chunk in [[1, 2, 3, 2, 4, 4, 5], [1, 2, 3, 4, 2, 5, 4]] {
            assert_eq!(
                decode(Cow::Borrowed(&chunk), 0, &[Filter::Fletcher32], 3, 1)
                    .unwrap()
                    .as_ref(),
                payload
            );
        }
        assert_eq!(
            decode(Cow::Borrowed(&payload), 1, &[Filter::Fletcher32], 3, 1)
                .unwrap()
                .as_ref(),
            payload
        );
        for length in 0..=4 {
            assert!(verify_fletcher32(Cow::Borrowed(&[0; 4][..length])).is_err());
        }
    }

    #[test]
    fn validates_zlib_length_and_trailer() {
        let source = [7; 64];
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&source).unwrap();
        let mut data = encoder.finish().unwrap();
        assert_eq!(inflate(&data, source.len()).unwrap(), source);
        assert!(inflate(&data, source.len() + 1).is_err());
        assert!(inflate(&data, source.len() - 1).is_err());
        assert!(inflate(&data[..data.len() - 1], source.len()).is_err());
        data.push(0);
        assert!(inflate(&data, source.len()).is_err());
    }
}
