//! Transport streams in the waveguide runtime.
//!
//! [`Paced`] releases an input's transport stream at the pace of its
//! program clock, so a recording plays out as the live source it came from:
//!
//! ```no_run
//! use bdtss::waveguide::Paced;
//! use waveguide::{FileInput, Input};
//!
//! # async fn play() -> std::io::Result<()> {
//! let mut recording = Paced::new(FileInput::new("cam1.ts"));
//! while let Some(chunk) = recording.read().await? {
//!     // Each chunk comes once its PCR falls due.
//! #   drop(chunk);
//! }
//! # Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::io;
use std::time::Duration;

use bytes::Bytes;
use tokio::time::Instant;
use waveguide::Input;

use crate::{PacketSize, SYNC_BYTE, TS_PACKET_SIZE};

/// Ticks of the 27 MHz system clock in a second.
const TICKS_PER_SECOND: u64 = 27_000_000;
/// The PCR's range: a 33-bit base of 300 ticks each.
const WRAP: u64 = (1 << 33) * 300;
/// How far a PCR may follow the last and still continue its timeline. The
/// standard allows 100 ms between PCRs.
const MAX_STEP: u64 = TICKS_PER_SECOND;
/// How far a stream may fall behind its clock before the clock is taken up
/// again from where the stream is.
const MAX_LATE: Duration = Duration::from_secs(1);
/// How many PCRs another PID brings, with none on the paced PID in between,
/// before the pace follows it instead.
const SWITCH: u8 = 10;

/// An input whose transport stream is released at the pace of its program
/// clock, as its sender sent it: a recording played out live, say.
///
/// Each PCR falls due as long after the first as the clock between them
/// says, and the bytes from one PCR up to the next wait for it. The bytes
/// before the first PCR go at once. The pace follows the first PID that
/// carries PCRs, and another once that one stops carrying them.
///
/// - A PCR flagged as a discontinuity, or more than a second off the last,
///   starts a new timeline where the last one left off.
/// - A stream that falls more than a second behind its clock, behind a slow
///   lossless output say, takes the clock up again from there rather than
///   rushing to catch up.
/// - A stream without PCRs goes as fast as it is read.
///
/// The clock is Tokio's, so on Tokio's paused clock a test plays a stream
/// out at once, in the same order.
#[derive(Debug)]
pub struct Paced<I> {
    input: I,
    packet_size: PacketSize,
    /// What the input gave and has not been released yet: pieces that each
    /// wait for the PCR that starts them, if any.
    pieces: VecDeque<(Bytes, Option<Mark>)>,
    /// The start of a packet that the last chunk cut short.
    partial: Vec<u8>,
    clock: Option<Clock>,
    /// The PID whose PCRs set the pace.
    pid: Option<u16>,
    /// The other PIDs that brought PCRs since the paced one last did, and
    /// how many.
    others: Vec<(u16, u8)>,
}

impl<I: Input> Paced<I> {
    /// `input`, paced, in 188-byte packets.
    pub fn new(input: I) -> Self {
        Self {
            input,
            packet_size: PacketSize::default(),
            pieces: VecDeque::new(),
            partial: Vec::new(),
            clock: None,
            pid: None,
            others: Vec::new(),
        }
    }

    /// Reads packets of `packet_size` instead, such as 192-byte M2TS
    /// packets.
    pub fn packet_size(mut self, packet_size: PacketSize) -> Self {
        self.packet_size = packet_size;
        self
    }

    /// The input it paces.
    pub fn get_ref(&self) -> &I {
        &self.input
    }

    /// Cuts `chunk` before each PCR on the paced PID, and queues the
    /// pieces.
    fn split(&mut self, chunk: Bytes) {
        if chunk.is_empty() {
            return;
        }
        let stride = self.packet_size.stride();
        let mut marks = Vec::new();
        let mut at = 0;
        if !self.partial.is_empty() {
            let missing = stride - self.partial.len();
            if chunk.len() < missing {
                self.partial.extend_from_slice(&chunk);
                self.pieces.push_back((chunk, None));
                return;
            }
            self.partial.extend_from_slice(&chunk[..missing]);
            let packet = std::mem::take(&mut self.partial);
            // Its start has gone already, so its PCR holds back the rest.
            if let Some(mark) = self.mark(&packet) {
                marks.push((0, mark));
            }
            at = missing;
        }
        let sync = self.packet_size.sync_offset();
        while at < chunk.len() {
            if chunk.len() - at < stride {
                self.partial.extend_from_slice(&chunk[at..]);
                break;
            }
            // Garbage: find the packets again a byte at a time.
            if chunk[at + sync] != SYNC_BYTE {
                at += 1;
                continue;
            }
            if let Some(mark) = self.mark(&chunk[at..at + stride]) {
                marks.push((at, mark));
            }
            at += stride;
        }

        let mut start = 0;
        let mut waiting = None;
        for (at, mark) in marks {
            if at > start {
                self.pieces.push_back((chunk.slice(start..at), waiting));
            }
            (start, waiting) = (at, Some(mark));
        }
        if start < chunk.len() {
            self.pieces.push_back((chunk.slice(start..), waiting));
        }
    }

    /// The PCR that `packet` carries, if the pace follows its PID.
    fn mark(&mut self, packet: &[u8]) -> Option<Mark> {
        let sync = self.packet_size.sync_offset();
        let packet = packet.get(sync..sync + TS_PACKET_SIZE)?;
        let (pid, mark) = read_pcr(packet)?;
        match self.pid {
            Some(paced) if paced == pid => {
                self.others.clear();
                Some(mark)
            }
            Some(paced) => {
                let count = match self.others.iter_mut().find(|(other, _)| *other == pid)
                {
                    Some((_, count)) => {
                        *count += 1;
                        *count
                    }
                    None => {
                        self.others.push((pid, 1));
                        1
                    }
                };
                if count < SWITCH {
                    return None;
                }
                log::debug!("PID {paced} stopped carrying PCRs; pacing by PID {pid}");
                self.others.clear();
                self.pid = Some(pid);
                Some(mark)
            }
            None => {
                self.pid = Some(pid);
                Some(mark)
            }
        }
    }
}

impl<I: Input> Input for Paced<I> {
    async fn read(&mut self) -> io::Result<Option<Bytes>> {
        while self.pieces.is_empty() {
            let Some(chunk) = self.input.read().await? else {
                return Ok(None);
            };
            self.split(chunk);
        }
        // Nothing changes until the wait is over, so a read dropped while
        // it waits loses nothing.
        if let Some(&(_, Some(mark))) = self.pieces.front() {
            let next = Clock::reach(self.clock, mark, Instant::now());
            tokio::time::sleep_until(next.due()).await;
            self.clock = Some(next);
        }
        Ok(self.pieces.pop_front().map(|(piece, _)| piece))
    }

    async fn close(self) {
        self.input.close().await;
    }
}

/// A PCR, and whether it is flagged as a discontinuity.
#[derive(Clone, Copy, Debug)]
struct Mark {
    /// In ticks of the 27 MHz clock, below [`WRAP`].
    pcr: u64,
    discontinuity: bool,
}

/// When the PCRs fall due.
#[derive(Clone, Copy, Debug)]
struct Clock {
    /// When the timeline's first PCR fell due.
    anchor: Instant,
    /// The ticks from the timeline's first PCR to the last.
    elapsed: u64,
    /// The last PCR.
    pcr: u64,
}

impl Clock {
    /// When the last PCR fell due.
    fn due(&self) -> Instant {
        self.anchor + ticks(self.elapsed)
    }

    /// The clock once it reaches `mark`, at `now`.
    fn reach(clock: Option<Self>, mark: Mark, now: Instant) -> Self {
        let restart = |anchor| Self {
            anchor,
            elapsed: 0,
            pcr: mark.pcr,
        };
        let Some(clock) = clock else {
            return restart(now);
        };
        let step = (mark.pcr + WRAP - clock.pcr) % WRAP;
        if mark.discontinuity || step > MAX_STEP {
            log::debug!("a new PCR timeline");
            return restart(clock.due());
        }
        let next = Self {
            elapsed: clock.elapsed + step,
            pcr: mark.pcr,
            ..clock
        };
        if now > next.due() + MAX_LATE {
            log::debug!("the stream fell behind its PCRs; taking them up from here");
            return restart(now);
        }
        next
    }
}

/// `ticks` of the 27 MHz clock.
fn ticks(ticks: u64) -> Duration {
    let nanos = u128::from(ticks) * 1_000 / 27;
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// The PID of a 188-byte transport packet and the PCR it carries, if it
/// carries one and is not flagged as corrupt.
fn read_pcr(packet: &[u8]) -> Option<(u16, Mark)> {
    let corrupt = packet[0] != SYNC_BYTE || packet[1] & 0x80 != 0;
    // An adaptation field long enough for its flags and a PCR, which they
    // say it has.
    if corrupt || packet[3] & 0x20 == 0 || packet[4] < 7 || packet[5] & 0x10 == 0 {
        return None;
    }
    let pid = (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]);
    let bytes = &packet[6..12];
    let base = (u64::from(bytes[0]) << 25)
        | (u64::from(bytes[1]) << 17)
        | (u64::from(bytes[2]) << 9)
        | (u64::from(bytes[3]) << 1)
        | u64::from(bytes[4] >> 7);
    let extension = (u64::from(bytes[4] & 0x01) << 8) | u64::from(bytes[5]);
    let mark = Mark {
        pcr: (base * 300 + extension) % WRAP,
        discontinuity: packet[5] & 0x80 != 0,
    };
    Some((pid, mark))
}
