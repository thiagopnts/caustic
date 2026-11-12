//! Fake listeners, dialers, and inputs that tests feed by hand, so sessions
//! run deterministically on their reactors.

#![allow(dead_code)]

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use bdtss::framing::TsDemux;
use bytes::Bytes;
use lumen::codec::Codec;
use radiant::{Hub, Publisher, TrackReader};
use tokio::sync::mpsc;
use waveguide::{Dialer, Incoming, Input, Listener, SessionInfo};

/// The bundled clip: an SDT, PAT, and PMT in its first three packets, then
/// H.264, AAC, and an SCTE-35 cue.
pub fn clip() -> Bytes {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
    Bytes::from(std::fs::read(path).expect("read the clip"))
}

/// The bytes of the clip's tables, which declare its tracks.
pub const TABLES: usize = 3 * 188;

/// The chain every test session uses: a TS demux that continues what its
/// broadcast lists.
pub fn chain(publisher: &Publisher) -> TsDemux {
    TsDemux::new().continuing(publisher.tracks())
}

/// `data` in SRT-sized chunks, each a slice of it.
pub fn chunks(data: Bytes) -> impl Iterator<Item = Bytes> {
    (0..data.len())
        .step_by(1316)
        .map(move |start| data.slice(start..(start + 1316).min(data.len())))
}

/// The input a test feeds; it records whether the runtime closed it.
pub struct Feed {
    chunks: mpsc::UnboundedReceiver<io::Result<Bytes>>,
    closed: Arc<AtomicBool>,
}

/// The test's end of a [`Feed`]. Dropping it ends the input.
pub struct Sender {
    chunks: mpsc::UnboundedSender<io::Result<Bytes>>,
    closed: Arc<AtomicBool>,
}

pub fn feed() -> (Sender, Feed) {
    let (chunks, receiver) = mpsc::unbounded_channel();
    let closed = Arc::new(AtomicBool::new(false));
    (
        Sender {
            chunks,
            closed: closed.clone(),
        },
        Feed {
            chunks: receiver,
            closed,
        },
    )
}

impl Sender {
    pub fn send(&self, chunk: Bytes) {
        let _ = self.chunks.send(Ok(chunk));
    }

    pub fn send_all(&self, data: Bytes) {
        for chunk in chunks(data) {
            self.send(chunk);
        }
    }

    pub fn fail(&self, error: io::Error) {
        let _ = self.chunks.send(Err(error));
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

impl Input for Feed {
    async fn read(&mut self) -> io::Result<Option<Bytes>> {
        self.chunks.recv().await.transpose()
    }

    async fn close(self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

/// A listener whose sessions the test opens through its [`Callers`].
pub struct FakeListener {
    sessions: mpsc::UnboundedReceiver<io::Result<Incoming<Feed>>>,
}

pub struct Callers {
    sessions: mpsc::UnboundedSender<io::Result<Incoming<Feed>>>,
}

pub fn listener() -> (Callers, FakeListener) {
    let (sessions, receiver) = mpsc::unbounded_channel();
    (Callers { sessions }, FakeListener { sessions: receiver })
}

impl Callers {
    /// Opens a session asking for `stream_id`.
    pub fn call(&self, stream_id: &str) -> Sender {
        let (sender, input) = feed();
        let info = SessionInfo {
            stream_id: stream_id.to_string(),
            peer: None,
        };
        let _ = self.sessions.send(Ok(Incoming { info, input }));
        sender
    }

    /// Makes the listener fail, as a socket that closes under it.
    pub fn fail(&self, error: io::Error) {
        let _ = self.sessions.send(Err(error));
    }
}

impl Listener for FakeListener {
    type Input = Feed;

    async fn accept(&mut self) -> io::Result<Incoming<Feed>> {
        match self.sessions.recv().await {
            Some(result) => result,
            // No more callers: wait, as a quiet listener does.
            None => std::future::pending().await,
        }
    }
}

/// A dialer that fails its first `failures` dials, then hands out the
/// feeds the test queues.
pub struct FakeDialer {
    dials: Arc<AtomicUsize>,
    failures: usize,
    feeds: mpsc::UnboundedReceiver<Feed>,
}

pub fn dialer(
    failures: usize,
) -> (Arc<AtomicUsize>, mpsc::UnboundedSender<Feed>, FakeDialer) {
    let dials = Arc::new(AtomicUsize::new(0));
    let (queue, feeds) = mpsc::unbounded_channel();
    (
        dials.clone(),
        queue,
        FakeDialer {
            dials,
            failures,
            feeds,
        },
    )
}

impl Dialer for FakeDialer {
    type Input = Feed;

    async fn dial(&mut self) -> io::Result<Feed> {
        let dial = self.dials.fetch_add(1, Ordering::SeqCst);
        if dial < self.failures {
            return Err(io::Error::new(io::ErrorKind::ConnectionRefused, "refused"));
        }
        match self.feeds.recv().await {
            Some(feed) => Ok(feed),
            None => std::future::pending().await,
        }
    }
}

/// Waits until `condition` holds, for up to five seconds.
pub async fn until(what: &str, condition: impl Fn() -> bool) {
    for _ in 0..5_000 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    panic!("timed out waiting for {what}");
}

/// The tracks broadcast `name` lists, if it is live.
pub fn tracks(hub: &Hub, name: &str) -> usize {
    hub.get(name)
        .map_or(0, |broadcast| broadcast.catalog().borrow().tracks.len())
}

/// The frames a reader gets until its track ends, as `(dts, flags)`,
/// within five seconds.
pub async fn drain<C: Codec>(
    reader: &mut TrackReader<C>,
) -> Vec<(i64, lumen::frame::FrameFlags)> {
    let mut frames = Vec::new();
    let all = async {
        while let Some(delivery) = reader.next().await {
            frames.push((delivery.frame.dts().ticks(), delivery.frame.flags));
        }
    };
    tokio::time::timeout(Duration::from_secs(5), all)
        .await
        .expect("the track to end");
    frames
}

/// Up to `count` frames from a reader, waiting at most five seconds for
/// each.
pub async fn ready<C: Codec>(
    reader: &mut TrackReader<C>,
    count: usize,
) -> Vec<(i64, lumen::frame::FrameFlags)> {
    let mut frames = Vec::new();
    while frames.len() < count {
        let Ok(Some(delivery)) =
            tokio::time::timeout(Duration::from_secs(5), reader.next()).await
        else {
            break;
        };
        frames.push((delivery.frame.dts().ticks(), delivery.frame.flags));
    }
    frames
}
