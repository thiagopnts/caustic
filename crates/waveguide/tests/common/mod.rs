//! Fake listeners, dialers, and inputs that tests feed by hand, so sessions
//! run deterministically on their reactors.

#![allow(dead_code)]

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use std::sync::Mutex;

use bdtss::framing::TsDemux;
use bytes::Bytes;
use lumen::codec::Codec;
use radiant::{Hub, Publisher, TrackReader};
use tokio::sync::mpsc;
use waveguide::{Dialer, Incoming, Input, Listener, Output, SessionInfo};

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

    /// Ends the input, keeping a way to tell when the runtime has closed
    /// it.
    pub fn end(self) -> Ended {
        Ended(self.closed)
    }
}

/// An input that was ended; see [`Sender::end`].
pub struct Ended(Arc<AtomicBool>);

impl Ended {
    pub fn is_closed(&self) -> bool {
        self.0.load(Ordering::SeqCst)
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

/// Where an output's chunks go; it records what it got, and can fail.
pub struct Sink {
    received: Received,
    /// Fail writes once this many bytes are in.
    fail_after: Option<usize>,
}

/// The test's end of a [`Sink`].
#[derive(Clone, Default)]
pub struct Received {
    data: Arc<Mutex<Vec<u8>>>,
    closed: Arc<AtomicBool>,
}

impl Received {
    pub fn bytes(&self) -> Bytes {
        Bytes::from(self.data.lock().unwrap().clone())
    }

    pub fn len(&self) -> usize {
        self.data.lock().unwrap().len()
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

/// A sink, and what it receives; it fails once `fail_after` bytes are in.
pub fn sink(fail_after: Option<usize>) -> (Received, Sink) {
    let received = Received::default();
    (
        received.clone(),
        Sink {
            received,
            fail_after,
        },
    )
}

impl Output for Sink {
    async fn write(&mut self, chunk: Bytes) -> io::Result<()> {
        let mut data = self.received.data.lock().unwrap();
        if self.fail_after.is_some_and(|limit| data.len() >= limit) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the peer left"));
        }
        data.extend_from_slice(&chunk);
        Ok(())
    }

    async fn close(self) -> io::Result<()> {
        self.received.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

/// A listener whose sessions the test opens through its [`Callers`].
pub struct FakeListener<S> {
    sessions: mpsc::UnboundedReceiver<io::Result<Incoming<S>>>,
}

pub struct Callers<S> {
    sessions: mpsc::UnboundedSender<io::Result<Incoming<S>>>,
}

fn fake_listener<S>() -> (Callers<S>, FakeListener<S>) {
    let (sessions, receiver) = mpsc::unbounded_channel();
    (Callers { sessions }, FakeListener { sessions: receiver })
}

/// A listener of publishers.
pub fn listener() -> (Callers<Feed>, FakeListener<Feed>) {
    fake_listener()
}

/// A listener of subscribers.
pub fn server() -> (Callers<Sink>, FakeListener<Sink>) {
    fake_listener()
}

fn info(stream_id: &str) -> SessionInfo {
    SessionInfo {
        stream_id: stream_id.to_string(),
        peer: None,
    }
}

impl Callers<Feed> {
    /// Opens a session publishing `stream_id`.
    pub fn call(&self, stream_id: &str) -> Sender {
        let (sender, input) = feed();
        let incoming = Incoming {
            info: info(stream_id),
            session: input,
        };
        let _ = self.sessions.send(Ok(incoming));
        sender
    }
}

impl Callers<Sink> {
    /// Opens a session asking for `stream_id`.
    pub fn subscribe(&self, stream_id: &str) -> Received {
        let (received, sink) = sink(None);
        let incoming = Incoming {
            info: info(stream_id),
            session: sink,
        };
        let _ = self.sessions.send(Ok(incoming));
        received
    }
}

impl<S> Callers<S> {
    /// Makes the listener fail, as a socket that closes under it.
    pub fn fail(&self, error: io::Error) {
        let _ = self.sessions.send(Err(error));
    }
}

impl<S: Send + 'static> Listener for FakeListener<S> {
    type Session = S;

    async fn accept(&mut self) -> io::Result<Incoming<S>> {
        match self.sessions.recv().await {
            Some(result) => result,
            // No more callers: wait, as a quiet listener does.
            None => std::future::pending().await,
        }
    }
}

/// A dialer that fails its first `failures` dials, then hands out the
/// sessions the test queues.
pub struct FakeDialer<S> {
    dials: Arc<AtomicUsize>,
    failures: usize,
    sessions: mpsc::UnboundedReceiver<S>,
}

fn fake_dialer<S>(
    failures: usize,
) -> (Arc<AtomicUsize>, mpsc::UnboundedSender<S>, FakeDialer<S>) {
    let dials = Arc::new(AtomicUsize::new(0));
    let (queue, sessions) = mpsc::unbounded_channel();
    (
        dials.clone(),
        queue,
        FakeDialer {
            dials,
            failures,
            sessions,
        },
    )
}

/// A dialer of inputs.
pub fn dialer(
    failures: usize,
) -> (
    Arc<AtomicUsize>,
    mpsc::UnboundedSender<Feed>,
    FakeDialer<Feed>,
) {
    fake_dialer(failures)
}

/// A dialer of outputs.
pub fn pusher(
    failures: usize,
) -> (
    Arc<AtomicUsize>,
    mpsc::UnboundedSender<Sink>,
    FakeDialer<Sink>,
) {
    fake_dialer(failures)
}

impl<S: Send + 'static> Dialer for FakeDialer<S> {
    type Session = S;

    async fn dial(&mut self) -> io::Result<S> {
        let dial = self.dials.fetch_add(1, Ordering::SeqCst);
        if dial < self.failures {
            return Err(io::Error::new(io::ErrorKind::ConnectionRefused, "refused"));
        }
        match self.sessions.recv().await {
            Some(session) => Ok(session),
            None => std::future::pending().await,
        }
    }
}

/// The track events a transport stream demuxes to.
pub fn demux(ts: Bytes) -> Vec<lumen::track::TrackEvent> {
    use lumen::stage::Stage;
    let mut demux = TsDemux::new();
    let mut events = Vec::new();
    demux.push(ts, &mut events);
    demux.flush(&mut events);
    events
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
