//! Broadcasts out as hang broadcasts.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use hang::catalog::{AudioConfig, PRIORITY, VideoConfig};
use lumen::codec::{Aac, Av1, Codec, CodecParams, H264, H265, Opaque, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::time::{Timescale, Timestamp};
use lumen::track::{TrackId, TrackInfo};
use moq_mux::container::legacy::Wire;
use moq_mux::container::{Kind, ts};
use radiant::{BroadcastReader, CatalogEntry, End, Lag, TrackChange, TrackReader};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio::time::Sleep;

use crate::Error;
use crate::rendition::{Carriage, audio_config, mpegts_track, video_config};

/// A hang catalog with moq-mux's `mpegts` section.
type Catalog = moq_mux::catalog::Producer<ts::Ext>;

/// How long the first catalog waits for the broadcast's first tracks to be
/// configured, from the first one's declaration: a long GOP's worth, so a
/// track that never is cannot keep the others off MoQ.
const FIRST_TRACKS: Duration = Duration::from_secs(10);

/// Publishes `broadcast` on `producer` as a hang broadcast, until it ends.
///
/// Its tracks become the renditions of a hang catalog, each on a moq track
/// named after its order and codec, such as `0.avc1` and `1.aac`, whose
/// frames are hang's Legacy container and whose groups are the broadcast's.
/// H.264 and H.265 frames go out length-prefixed, with their configuration
/// record as the rendition's description. A track whose id is a PID, as a
/// TS source's are, gets an entry in moq-mux's `mpegts` section with that
/// PID and its language; SCTE-35 and other TS streams carried verbatim are
/// listed only there, one section or PES per group.
///
/// A declared track joins the catalog once its configuration is known, and
/// a track that leaves the broadcast leaves the catalog. When the broadcast
/// ends, the catalog finishes with every track it still had. The first catalog
/// goes out once the broadcast's first tracks are all configured, or ten
/// seconds after the first was declared, so it lists them together, as
/// moq-mux's own TS import does: its TS export lays a program out from the
/// first catalog it reads and refuses tracks that join later. A video
/// frame's reorder delay raises the rendition's `jitter`, and a frame
/// flagged `DISCONTINUITY` marks one on its track. The tracks are read
/// live, from their newest groups.
pub async fn publish(
    broadcast: BroadcastReader,
    mut producer: moq_net::broadcast::Producer,
) -> Result<(), Error> {
    let config = moq_mux::catalog::Config::default()
        .with_catalog(hang::Catalog::<ts::Ext>::default());
    let catalog = moq_mux::catalog::Producer::new(&mut producer, config)?;
    let (listed_in, mut listed) = mpsc::unbounded_channel();
    let mut publisher = Tracks {
        producer,
        first: Some(catalog.reserve()),
        unlisted: HashSet::new(),
        listed: listed_in,
        catalog,
        broadcast: broadcast.clone(),
        names: HashMap::new(),
        next: 0,
        carriers: JoinSet::new(),
    };
    let mut deadline: Option<Pin<Box<Sleep>>> = None;
    let mut changes = broadcast.tracks();
    // The renditions of the tracks that ended with the broadcast.
    let mut ended = Vec::new();
    loop {
        tokio::select! {
            // A track the source declares with others comes in before
            // any's rendition is listed, so the first catalog waits for it.
            biased;
            change = changes.next() => match change {
                Some(TrackChange::Added(entry)) => {
                    publisher.add(entry);
                    if publisher.first.is_some() && deadline.is_none() {
                        deadline = Some(Box::pin(tokio::time::sleep(FIRST_TRACKS)));
                    }
                }
                Some(TrackChange::Updated(entry)) => publisher.update(&entry.info),
                Some(TrackChange::Removed(id)) => publisher.remove(id),
                Some(_) => {}
                None => break,
            },
            Some(name) = listed.recv() => publisher.listed(&name),
            () = expiry(&mut deadline), if publisher.first.is_some() => {
                log::info!(
                    "listing the broadcast on MoQ without {:?}, still unconfigured",
                    publisher.unlisted
                );
                publisher.open();
            }
            Some(carried) = publisher.carriers.join_next(), if !publisher.carriers.is_empty() => {
                ended.extend(report(carried));
            }
        }
    }
    while let Some(carried) = publisher.carriers.join_next().await {
        ended.extend(report(carried));
    }
    // Readers see the catalog end, rather than drop, and the broadcast with
    // it. A finished catalog keeps its renditions, so they see every track
    // to the end.
    publisher.open();
    let finished = publisher.catalog.finish();
    drop(ended);
    publisher.producer.close();
    Ok(finished?)
}

/// Once `deadline` passes; never without one.
async fn expiry(deadline: &mut Option<Pin<Box<Sleep>>>) {
    match deadline {
        Some(deadline) => deadline.await,
        None => std::future::pending().await,
    }
}

/// What a carrier left: the rendition of a track that ended with the
/// broadcast.
fn report(
    carried: Result<Result<Option<Out>, Error>, tokio::task::JoinError>,
) -> Option<Out> {
    match carried {
        Ok(Ok(ended)) => return ended,
        Ok(Err(error)) => log::warn!("a MoQ track ended early: {error}"),
        Err(error) if error.is_panic() => log::error!("a MoQ track panicked"),
        Err(_) => {}
    }
    None
}

/// The tracks of one published broadcast.
struct Tracks {
    producer: moq_net::broadcast::Producer,
    /// Withholds the first catalog until the broadcast's first tracks are
    /// listed.
    first: Option<moq_mux::catalog::Reserved<ts::Ext>>,
    /// The renditions the first catalog waits for.
    unlisted: HashSet<String>,
    /// Where carriers tell that their rendition is listed.
    listed: mpsc::UnboundedSender<String>,
    catalog: Catalog,
    broadcast: BroadcastReader,
    /// Each track's MoQ name.
    names: HashMap<TrackId, String>,
    /// The order of the next track, for its name.
    next: u64,
    carriers: JoinSet<Result<Option<Out>, Error>>,
}

impl Tracks {
    fn add(&mut self, entry: CatalogEntry) {
        let Some(carriage) = Carriage::of(&entry.info) else {
            log::info!(
                "MoQ cannot carry track {} ({}); leaving it out",
                entry.info.id,
                entry.info.params.name()
            );
            return;
        };
        let name = format!("{}.{}", self.next, carriage.suffix());
        self.next += 1;
        // The entry goes first, so the rendition is never listed without
        // it; the carrier removes it after the rendition.
        if let Some(track) = mpegts_track(&entry.info, &carriage) {
            self.section(|mpegts| {
                mpegts.tracks.insert(name.clone(), track);
            });
        } else if let Carriage::Verbatim(_) = carriage {
            log::warn!(
                "track {} has no PID to carry it verbatim under",
                entry.info.id
            );
            return;
        }
        if let Err(error) = self.start(&entry, &carriage, &name) {
            log::warn!("cannot publish track {} as {name}: {error}", entry.info.id);
            self.section(|mpegts| {
                mpegts.tracks.remove(&name);
            });
            return;
        }
        if self.first.is_some() && !matches!(carriage, Carriage::Verbatim(_)) {
            self.unlisted.insert(name.clone());
        }
        self.names.insert(entry.info.id, name);
        self.open_once_listed();
    }

    /// Opens the track's MoQ track and its rendition, and starts carrying it.
    fn start(
        &mut self,
        entry: &CatalogEntry,
        carriage: &Carriage,
        name: &str,
    ) -> Result<(), Error> {
        let priority = match carriage {
            Carriage::Video(_) => PRIORITY.video,
            Carriage::Audio(_) => PRIORITY.audio,
            Carriage::Verbatim(_) => PRIORITY.text,
        };
        let track = self
            .producer
            .create_track(name, hang::container::track_info(priority))?;
        let out = match carriage {
            Carriage::Video(_) => Out::Video(self.catalog.video(
                track,
                Wire(Kind::Video),
                video_config(&entry.info.params),
            )?),
            Carriage::Audio(_) => Out::Audio(self.catalog.audio(
                track,
                Wire(Kind::Audio),
                audio_config(&entry.info.params),
            )?),
            Carriage::Verbatim(_) => {
                Out::Data(moq_mux::container::Producer::new(track, Wire(Kind::Data)))
            }
        };
        let id = entry.info.id;
        let reader = &self.broadcast;
        let out = Carrier {
            listed: (self.first.is_some() && !matches!(out, Out::Data(_)))
                .then(|| self.listed.clone()),
            out,
            catalog: self.catalog.clone(),
            name: name.to_string(),
        };
        match &entry.info.params {
            CodecParams::H264(_) => self.carry::<H264>(reader.track(id, Lag::Live)?, out),
            CodecParams::H265(_) => self.carry::<H265>(reader.track(id, Lag::Live)?, out),
            CodecParams::Av1(_) => self.carry::<Av1>(reader.track(id, Lag::Live)?, out),
            CodecParams::Aac(_) => self.carry::<Aac>(reader.track(id, Lag::Live)?, out),
            CodecParams::Scte35(_) => {
                self.carry::<Scte35>(reader.track(id, Lag::Live)?, out)
            }
            _ => self.carry::<Opaque>(reader.track(id, Lag::Live)?, out),
        }
        Ok(())
    }

    fn carry<C: Carried>(&mut self, reader: TrackReader<C>, carrier: Carrier) {
        self.carriers.spawn(carrier.run(reader));
    }

    /// A language that changed in place goes to the track's `mpegts` entry.
    fn update(&mut self, info: &TrackInfo) {
        let (Some(name), Some(carriage)) = (self.names.get(&info.id), Carriage::of(info))
        else {
            return;
        };
        let (name, track) = (name.clone(), mpegts_track(info, &carriage));
        self.section(|mpegts| match track {
            Some(track) => {
                mpegts.tracks.insert(name, track);
            }
            None => {
                mpegts.tracks.remove(&name);
            }
        });
    }

    /// A track that leaves: its carrier ends with it, and retires its
    /// rendition and `mpegts` entry.
    fn remove(&mut self, id: TrackId) {
        if let Some(name) = self.names.remove(&id) {
            self.unlisted.remove(&name);
            self.open_once_listed();
        }
    }

    /// A rendition its carrier listed.
    fn listed(&mut self, name: &str) {
        self.unlisted.remove(name);
        self.open_once_listed();
    }

    /// Lets the first catalog out once every rendition it waits for is
    /// listed.
    fn open_once_listed(&mut self) {
        if self.unlisted.is_empty() && !self.names.is_empty() {
            self.open();
        }
    }

    fn open(&mut self) {
        self.first = None;
        self.unlisted.clear();
    }

    fn section(&mut self, change: impl FnOnce(&mut ts::Mpegts)) {
        if let Err(error) = self
            .catalog
            .mutate(|catalog| change(&mut catalog.ext.mpegts))
        {
            log::warn!("cannot update the MoQ catalog: {error}");
        }
    }
}

/// Where a track's frames go.
enum Out {
    Video(moq_mux::container::Producer<Wire, VideoConfig>),
    Audio(moq_mux::container::Producer<Wire, AudioConfig>),
    Data(moq_mux::container::Producer<Wire>),
}

impl Out {
    fn write(&mut self, frame: moq_mux::container::Frame) -> moq_mux::Result<()> {
        match self {
            Self::Video(out) => out.write(frame),
            Self::Audio(out) => out.write(frame),
            // A verbatim stream's frames each make a group, as moq-mux's TS
            // import makes them.
            Self::Data(out) => {
                out.write(moq_mux::container::Frame {
                    keyframe: true,
                    ..frame
                })?;
                out.cut(None)
            }
        }
    }

    /// Publishes the rendition a configuration describes; whether there is
    /// one.
    fn configure(&mut self, params: &CodecParams) -> moq_mux::Result<bool> {
        match self {
            Self::Video(out) => video_config(params).map(|config| out.set(config)),
            Self::Audio(out) => audio_config(params).map(|config| out.set(config)),
            Self::Data(_) => None,
        }
        .transpose()
        .map(|set| set.is_some())
    }

    fn reorder(&mut self, delay: moq_net::Timestamp) {
        if let Self::Video(out) = self {
            out.reorder(delay);
        }
    }

    fn discontinuity(&mut self) -> moq_mux::Result<()> {
        match self {
            Self::Video(out) => out.discontinuity(),
            Self::Audio(out) => out.discontinuity(),
            Self::Data(out) => out.discontinuity(),
        }
    }

    fn finish(&mut self) -> moq_mux::Result<()> {
        match self {
            Self::Video(out) => out.finish(),
            Self::Audio(out) => out.finish(),
            Self::Data(out) => out.finish(),
        }
    }
}

/// A codec whose frames MoQ carries.
trait Carried: Codec {
    /// The frame's payload on the wire.
    fn wire(frame: &Frame<Self>) -> Bytes;
}

impl Carried for H264 {
    fn wire(frame: &Frame<Self>) -> Bytes {
        frame.payload.length_prefixed().clone()
    }
}

impl Carried for H265 {
    fn wire(frame: &Frame<Self>) -> Bytes {
        frame.payload.length_prefixed().clone()
    }
}

macro_rules! carried_as_bytes {
    ($($codec:ty),+) => {
        $(impl Carried for $codec {
            fn wire(frame: &Frame<Self>) -> Bytes {
                frame.payload.clone()
            }
        })+
    };
}

carried_as_bytes!(Av1, Aac, Scte35, Opaque);

/// A track on its way out.
struct Carrier {
    out: Out,
    catalog: Catalog,
    /// Its MoQ name, which its `mpegts` entry is listed under.
    name: String,
    /// Where to tell once its rendition is listed, while the first catalog
    /// waits for it.
    listed: Option<mpsc::UnboundedSender<String>>,
}

impl Carrier {
    /// Carries the track until it ends, then finishes its MoQ track. A track
    /// that leaves the broadcast retires its rendition, then its `mpegts`
    /// entry. One that ends with the broadcast keeps both, and hands its
    /// rendition back to go once the catalog has finished.
    async fn run<C: Carried>(
        mut self,
        mut reader: TrackReader<C>,
    ) -> Result<Option<Out>, Error> {
        let carried = self.carry(&mut reader).await;
        let Self {
            out,
            mut catalog,
            name,
            ..
        } = self;
        if carried.is_ok() && reader.end() == Some(End::Closed) {
            return Ok(Some(out));
        }
        // The rendition goes first, so it is never listed without its entry.
        drop(out);
        let removed = catalog.mutate(|catalog| {
            catalog.ext.mpegts.tracks.remove(&name);
        });
        carried?;
        removed?;
        Ok(None)
    }

    /// Carries a track's frames until it ends, then finishes its MoQ track.
    async fn carry<C: Carried>(
        &mut self,
        reader: &mut TrackReader<C>,
    ) -> Result<(), Error> {
        if let Some(config) = reader.config() {
            self.configure(&C::params(Some(config.clone())))?;
        }
        // A discontinuity closes the MoQ group: the next sync point opens one.
        let mut broken = false;
        while let Some(delivery) = reader.next().await {
            let frame = &delivery.frame;
            if let Some(config) = &frame.config {
                self.configure(&C::params(Some((**config).clone())))?;
            }
            let Some(timestamp) = moq_time(frame.pts) else {
                log::debug!("dropping a frame of track {} before zero", reader.info().id);
                continue;
            };
            if let Some(dts) = frame.dts
                && let Some(delay) =
                    moq_time(Timestamp::new(frame.pts.since(dts), frame.pts.scale()))
            {
                self.out.reorder(delay);
            }
            if frame.flags.contains(FrameFlags::DISCONTINUITY) {
                self.out.discontinuity()?;
                broken = true;
            }
            // The broadcast's groups are the MoQ track's, but for the one a
            // discontinuity breaks.
            let keyframe =
                delivery.index == 0 || (broken && frame.flags.contains(FrameFlags::KEY));
            broken &= !keyframe;
            let written = self.out.write(moq_mux::container::Frame {
                timestamp,
                duration: None,
                payload: C::wire(frame),
                keyframe,
            });
            match written {
                Ok(()) => {}
                Err(
                    moq_mux::Error::MissingKeyframe(_)
                    | moq_mux::Error::TimestampRewind(_),
                ) => {
                    log::debug!(
                        "dropping a frame of track {} that MoQ refuses",
                        reader.info().id
                    );
                }
                Err(error) => return Err(error.into()),
            }
        }
        self.out.finish()?;
        Ok(())
    }

    /// Publishes the rendition a configuration describes, and tells once it
    /// is listed.
    fn configure(&mut self, params: &CodecParams) -> moq_mux::Result<()> {
        if self.out.configure(params)?
            && let Some(listed) = self.listed.take()
        {
            // The broadcast's end drops the receiver: nothing waits then.
            let _ = listed.send(self.name.clone());
        }
        Ok(())
    }
}

/// A timestamp in microseconds, as the Legacy container carries it; `None`
/// before zero.
fn moq_time(at: Timestamp) -> Option<moq_net::Timestamp> {
    let micros = u64::try_from(at.rescale(Timescale::MICROS).ticks()).ok()?;
    moq_net::Timestamp::new(micros, moq_net::Timescale::MICRO).ok()
}
