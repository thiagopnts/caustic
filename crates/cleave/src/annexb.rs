//! Splitting an Annex B byte stream into NAL units.
//!
//! H.264 and H.265 elementary streams in MPEG-TS delimit NAL units with start
//! codes: `00 00 01`, optionally preceded by more zeros. Start-code scanning
//! uses `memchr`'s SIMD substring search, so it stays cheap over large
//! streams.
//!
//! A NAL unit never ends in a zero byte: when its RBSP would, the encoder
//! appends `03` (H.264 §7.4.1, H.265 §7.4.2). So zeros before a start code
//! always belong to the byte stream (`zero_byte`, `trailing_zero_8bits`), and
//! both [`nal_units`] and [`Splitter`] trim them.

use bytes::{Bytes, BytesMut};
use memchr::memmem;

/// The Annex B start-code prefix, `static` so the finder can borrow it.
static START_CODE: [u8; 3] = [0, 0, 1];

/// The longest NAL unit a [`Splitter`] assembles across pieces: 64 MiB.
const MAX_JOINED: usize = 64 << 20;

/// The NAL units of an Annex B byte stream.
///
/// Each item is the bytes after a start code: the NAL header included, the
/// start code and the zeros around it excluded. Bytes before the first start
/// code are skipped.
pub fn nal_units(data: &[u8]) -> NalUnits<'_> {
    NalUnits {
        data,
        pos: 0,
        finder: memmem::Finder::new(&START_CODE),
    }
}

/// Iterator over the NAL units of an Annex B byte stream; see [`nal_units`].
#[derive(Debug, Clone)]
pub struct NalUnits<'a> {
    data: &'a [u8],
    pos: usize,
    finder: memmem::Finder<'static>,
}

impl<'a> Iterator for NalUnits<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            let start = self.pos + self.finder.find(&self.data[self.pos..])? + 3;
            let end = self
                .finder
                .find(&self.data[start..])
                .map_or(self.data.len(), |offset| start + offset);
            self.pos = end;
            let nal = trim_zeros(&self.data[start..end]);
            if !nal.is_empty() {
                return Some(nal);
            }
        }
    }
}

/// Splits an Annex B byte stream that arrives in pieces, such as PES
/// payloads or reads from a file, into NAL units.
///
/// NAL units are zero-copy slices of the pieces. Only a NAL unit that spans
/// pieces is copied, once, into a buffer of its own; one that outgrows 64 MiB
/// that way is dropped as malformed. The last NAL unit of a piece is held
/// until the next piece shows where it ends, unless the caller says the piece
/// ends at a NAL unit boundary.
#[derive(Debug)]
pub struct Splitter {
    held: Held,
    finder: memmem::Finder<'static>,
}

/// What a [`Splitter`] carries from one piece to the next.
#[derive(Debug, Default)]
enum Held {
    /// Nothing: the next NAL unit begins after the next start code.
    #[default]
    Nothing,
    /// Zeros ending a piece outside any NAL unit, which a start code may
    /// continue.
    Zeros(usize),
    /// A start code ended the piece, so a NAL unit begins with the next.
    Opened,
    /// The last NAL unit of the previous piece, not yet known to be whole.
    Shared(Bytes),
    /// A NAL unit spanning pieces, being assembled.
    Joined(BytesMut),
}

impl Default for Splitter {
    fn default() -> Self {
        Self {
            held: Held::Nothing,
            finder: memmem::Finder::new(&START_CODE),
        }
    }
}

impl Splitter {
    /// A splitter at the start of a stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Splits `piece`, passing each NAL unit it completes to `emit` along
    /// with whether the unit began in an earlier piece. With `last`, the
    /// piece ends at a NAL unit boundary and its last unit is emitted too.
    ///
    /// Returns whether a NAL unit began in `piece`, emitted or held.
    pub fn push(
        &mut self,
        piece: Bytes,
        last: bool,
        mut emit: impl FnMut(Bytes, bool),
    ) -> bool {
        if piece.is_empty() {
            if let Some(unit) = last.then(|| self.finish()).flatten() {
                emit(unit, true);
            }
            return false;
        }
        let mut zeros = 0;
        let start = match std::mem::take(&mut self.held) {
            Held::Nothing => self.first_unit(&piece),
            Held::Zeros(held) => {
                zeros = held;
                start_code_end(held, &piece).or_else(|| self.first_unit(&piece))
            }
            Held::Opened => Some(0),
            Held::Shared(unit) => match start_code_end(trailing_zeros(&unit), &piece) {
                Some(next) => {
                    emit_trimmed(unit, true, &mut emit);
                    Some(next)
                }
                None => self.extend(BytesMut::from(&unit[..]), &piece, last, &mut emit),
            },
            Held::Joined(unit) => match start_code_end(trailing_zeros(&unit), &piece) {
                Some(next) => {
                    emit_trimmed(unit.freeze(), true, &mut emit);
                    Some(next)
                }
                None => self.extend(unit, &piece, last, &mut emit),
            },
        };
        let Some(start) = start else {
            if matches!(self.held, Held::Nothing) {
                // Zeros carry over: a start code may continue them.
                let trailing = trailing_zeros(&piece);
                zeros = if trailing == piece.len() {
                    zeros + trailing
                } else {
                    trailing
                };
                self.held = Held::Zeros(zeros.min(2));
            }
            return false;
        };
        self.split(piece, start, last, &mut emit);
        true
    }

    /// The NAL unit held at the end of the stream, if any.
    pub fn finish(&mut self) -> Option<Bytes> {
        let unit = match std::mem::take(&mut self.held) {
            Held::Shared(unit) => unit,
            Held::Joined(unit) => unit.freeze(),
            _ => return None,
        };
        let len = trim_zeros(&unit).len();
        (len > 0).then(|| unit.slice(..len))
    }

    /// Where the first NAL unit of `piece` begins, after its first start code.
    fn first_unit(&self, piece: &[u8]) -> Option<usize> {
        self.finder.find(piece).map(|at| at + START_CODE.len())
    }

    /// Continues the held NAL unit into `piece`, up to the first start code.
    /// Returns where the next NAL unit begins, if one does.
    fn extend(
        &mut self,
        mut unit: BytesMut,
        piece: &Bytes,
        last: bool,
        emit: &mut impl FnMut(Bytes, bool),
    ) -> Option<usize> {
        let found = self.finder.find(piece);
        let end = found.unwrap_or(piece.len());
        if unit.len() + end > MAX_JOINED {
            log::warn!("dropping a NAL unit longer than {MAX_JOINED} bytes");
        } else {
            unit.extend_from_slice(&piece[..end]);
            if found.is_some() || last {
                emit_trimmed(unit.freeze(), true, emit);
            } else {
                self.held = Held::Joined(unit);
            }
        }
        found.map(|at| at + START_CODE.len())
    }

    /// Emits the NAL units of `piece` from `start`, the first byte of one,
    /// and holds the last unless `last`.
    fn split(
        &mut self,
        piece: Bytes,
        mut start: usize,
        last: bool,
        emit: &mut impl FnMut(Bytes, bool),
    ) {
        while let Some(offset) = self.finder.find(&piece[start..]) {
            let end = start + offset;
            emit_trimmed(piece.slice(start..end), false, emit);
            start = end + START_CODE.len();
        }
        if last {
            emit_trimmed(piece.slice(start..), false, emit);
        } else if start == piece.len() {
            self.held = Held::Opened;
        } else {
            self.held = Held::Shared(piece.slice(start..));
        }
    }
}

/// Where a start code ends in `piece`, when one begins in the `zeros` held
/// before it or at its start: the offset of the next NAL unit.
fn start_code_end(zeros: usize, piece: &[u8]) -> Option<usize> {
    let leading = piece.iter().position(|&byte| byte != 0)?;
    (piece[leading] == 1 && zeros + leading >= 2).then_some(leading + 1)
}

/// The zeros ending `data`, counted up to the two a start code needs.
fn trailing_zeros(data: &[u8]) -> usize {
    data.iter()
        .rev()
        .take(2)
        .take_while(|&&byte| byte == 0)
        .count()
}

fn trim_zeros(data: &[u8]) -> &[u8] {
    let len = data
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |last| last + 1);
    &data[..len]
}

fn emit_trimmed(unit: Bytes, carried: bool, emit: &mut impl FnMut(Bytes, bool)) {
    let len = trim_zeros(&unit).len();
    if len > 0 {
        emit(unit.slice(..len), carried);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three NAL units behind three- and four-byte start codes, one with an
    /// escaped zero run and one with trailing zeros, after leading garbage.
    const STREAM: &[u8] = &[
        0xAB, 0, 0, 0, 1, 0x67, 0x42, 0x00, 0x00, 0x03, 0x01,
        0x1E, // [67 42 00 00 03 01 1E]
        0, 0, 1, 0x68, 0xCE, 0x3C, 0, 0, // [68 CE 3C], then trailing_zero_8bits
        0, 0, 0, 1, 0x65, 0x88, 0x80, // [65 88 80]
    ];

    fn whole() -> Vec<Vec<u8>> {
        nal_units(STREAM).map(<[u8]>::to_vec).collect()
    }

    /// Feeds `pieces` through a splitter, recording each unit and whether
    /// it was carried.
    fn split(pieces: &[&[u8]]) -> Vec<(Vec<u8>, bool)> {
        let mut splitter = Splitter::new();
        let mut units = Vec::new();
        for piece in pieces {
            splitter.push(Bytes::copy_from_slice(piece), false, |unit, carried| {
                units.push((unit.to_vec(), carried))
            });
        }
        units.extend(splitter.finish().map(|unit| (unit.to_vec(), true)));
        units
    }

    #[test]
    fn whole_streams_split_at_start_codes() {
        assert_eq!(
            whole(),
            [
                &[0x67, 0x42, 0x00, 0x00, 0x03, 0x01, 0x1E][..],
                &[0x68, 0xCE, 0x3C],
                &[0x65, 0x88, 0x80],
            ]
        );
        assert_eq!(nal_units(&[0x01, 0x02]).count(), 0);
        assert_eq!(
            nal_units(&[0, 0, 1, 0, 0, 1]).count(),
            0,
            "empty units are skipped"
        );
    }

    #[test]
    fn every_split_point_yields_the_same_units() {
        let want = whole();
        for at in 0..=STREAM.len() {
            let (head, tail) = STREAM.split_at(at);
            let units: Vec<_> = split(&[head, tail])
                .into_iter()
                .map(|(unit, _)| unit)
                .collect();
            assert_eq!(units, want, "split at {at}");
        }
        let bytes: Vec<&[u8]> = STREAM.chunks(1).collect();
        let units: Vec<_> = split(&bytes).into_iter().map(|(unit, _)| unit).collect();
        assert_eq!(units, want, "one byte at a time");
    }

    #[test]
    fn whole_pieces_copy_nothing_and_carry_only_the_held_unit() {
        // The second piece starts at a start code, and ends at a unit boundary.
        let (first, second) = STREAM.split_at(19);
        let mut splitter = Splitter::new();
        let mut carried = Vec::new();
        splitter.push(Bytes::copy_from_slice(first), false, |_, c| carried.push(c));
        splitter.push(Bytes::copy_from_slice(second), true, |_, c| carried.push(c));
        assert_eq!(carried, [false, true, false]);

        let piece = Bytes::copy_from_slice(STREAM);
        let mut splitter = Splitter::new();
        let mut shared = true;
        let began = splitter.push(piece.clone(), true, |unit, _| {
            shared &= piece.as_ptr_range().contains(&unit.as_ptr());
        });
        assert!(began && shared, "units are slices of the piece");
        assert_eq!(splitter.finish(), None, "a last piece leaves nothing held");
    }

    #[test]
    fn continuation_pieces_begin_no_unit() {
        let mut splitter = Splitter::new();
        assert!(splitter.push(
            Bytes::from_static(&[0, 0, 1, 0x65, 0x88]),
            false,
            |_, _| {}
        ));
        assert!(!splitter.push(Bytes::from_static(&[0x84, 0x21]), false, |_, _| {}));
        assert_eq!(
            splitter.finish().as_deref(),
            Some(&[0x65, 0x88, 0x84, 0x21][..])
        );
    }
}
