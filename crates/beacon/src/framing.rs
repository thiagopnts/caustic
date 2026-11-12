//! SCTE-35 cues as lumen frames: retimed along with the timeline, and their
//! splices placed on it.
//!
//! A `Frame<Scte35>` carries one `splice_info_section`, presented when the
//! cue arrives. Its splice times refer to the source's PTS clock, so a
//! [`Rebase`](lumen::timeline::Rebase) that shifts the timeline takes
//! [`retime`] as its SCTE-35 hook, and every cue keeps pointing at the
//! frames it pointed at:
//!
//! ```
//! use beacon::{SpliceCommand, SpliceInfoSection, SpliceTime};
//! use bytes::Bytes;
//! use lumen::codec::{AnyFrame, Scte35};
//! use lumen::frame::Frame;
//! use lumen::stage::Stage;
//! use lumen::time::{Timescale, Timestamp};
//! use lumen::timeline::{Rebase, RebaseConfig};
//! use lumen::track::{TrackEvent, TrackId};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut rebase = Rebase::new(RebaseConfig::default()).retime::<Scte35>(beacon::framing::retime);
//!
//! // Ten hours into the source clock, a cue for a splice 4 s later.
//! let arrival = 10 * 3_600 * 90_000;
//! let section = SpliceInfoSection {
//!     command: SpliceCommand::TimeSignal(SpliceTime::at(arrival + 4 * 90_000)),
//!     ..Default::default()
//! };
//! let cue = Frame::<Scte35>::new(
//!     Timestamp::new(arrival as i64, Timescale::MPEG),
//!     Bytes::from(section.encode()?),
//! );
//! let mut out = Vec::new();
//! rebase.push(TrackEvent::frame(TrackId(0x1F0), cue), &mut out);
//! let Some(TrackEvent::Frame(_, AnyFrame::Scte35(cue))) = out.pop() else {
//!     panic!("expected the cue");
//! };
//!
//! // The timeline starts at 1 s, and the splice still follows 4 s later.
//! let section = SpliceInfoSection::decode(&cue.payload)?;
//! assert_eq!(cue.pts, Timestamp::new(90_000, Timescale::MPEG));
//! assert_eq!(
//!     beacon::framing::splice_time(&section, cue.pts),
//!     Some(Timestamp::new(5 * 90_000, Timescale::MPEG))
//! );
//! # Ok(())
//! # }
//! ```

use lumen::codec::Scte35;
use lumen::frame::{Frame, FrameFlags};
use lumen::time::{Timescale, Timestamp};

use crate::SpliceInfoSection;
use crate::section::PTS_MODULUS;

/// Moves a cue's splice times by `shift`, as its frame moved: the SCTE-35
/// hook for [`Rebase::retime`](lumen::timeline::Rebase::retime).
///
/// Adds `shift`, rounded to the 90 kHz clock, to the section's
/// `pts_adjustment`, modulo 2³³, and rewrites its CRC; see
/// [`retime`](crate::retime). A section that does not check out is left as
/// it is, and its frame is flagged [`FrameFlags::CORRUPT`].
pub fn retime(cue: &mut Frame<Scte35>, shift: Timestamp) {
    let ticks = shift.rescale(Timescale::MPEG).ticks();
    if ticks.rem_euclid(PTS_MODULUS as i64) == 0 {
        return;
    }
    let mut section = cue.payload.to_vec();
    match crate::retime(&mut section, ticks) {
        Ok(()) => cue.payload = section.into(),
        Err(error) => {
            log::warn!("SCTE-35 cue left on its source clock: {error}");
            cue.flags |= FrameFlags::CORRUPT;
        }
    }
}

/// When the cue in `section`, presented at `pts`, splices, on the same
/// timeline: its [`splice_time`](SpliceInfoSection::splice_time), unwrapped
/// to the 2³³ period nearest `pts`.
///
/// Splices follow their cues by seconds or minutes, while the 33-bit clock
/// wraps every 26.5 hours, so the nearest period is the cue's own. `None`
/// for commands without a splice time.
pub fn splice_time(section: &SpliceInfoSection, pts: Timestamp) -> Option<Timestamp> {
    let modulus = PTS_MODULUS as i64;
    let time = section.splice_time()? as i64;
    let near = pts.rescale(Timescale::MPEG).ticks();
    let splice = near - near.rem_euclid(modulus) + time;
    let splice = if splice - near > modulus / 2 {
        splice.saturating_sub(modulus)
    } else if near - splice > modulus / 2 {
        splice.saturating_add(modulus)
    } else {
        splice
    };
    Some(Timestamp::new(splice, Timescale::MPEG))
}
