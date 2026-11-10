use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{Mutex as AsyncMutex, Notify};
use tokio::task::JoinHandle;

use crate::conn::{ConnState, Error, ExtendedStats, SockOpt, SockOptValue, Stats};
use crate::msgctrl::{MsgCtrl, MsgCtrlRead};
use crate::native::Socket;
use crate::reactor::Registration;
use crate::{Config, NativeError};

struct Shared {
    socket: Socket,
    readiness: Registration,
    reading: AsyncMutex<usize>,
    writing: AsyncMutex<()>,
    closed: AtomicBool,
    close_complete: AtomicBool,
    close_finished: Notify,
    stats_task: Mutex<Option<JoinHandle<()>>>,
    max_read_size: usize,
    file_messages: bool,
    byte_stream: bool,
}

struct CloseCompletion(Arc<Shared>);

impl Drop for CloseCompletion {
    fn drop(&mut self) {
        if let Some(task) = self.0.stats_task.lock().unwrap().take() {
            task.abort();
        }
        self.0.readiness.close();
        self.0.socket.close();
        self.0.close_complete.store(true, Ordering::Release);
        self.0.close_finished.notify_waiters();
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(task) = self.stats_task.get_mut().unwrap().take() {
            task.abort();
        }
        self.readiness.close();
        self.socket.close();
    }
}

/// An asynchronous connection with cancellation-safe reads, backed by native SRT.
pub struct Conn {
    shared: Arc<Shared>,
    stream_id: String,
    peer_addr: Option<SocketAddr>,
}

impl Conn {
    pub(crate) fn from_socket(
        socket: Socket,
        readiness: Registration,
        config: &Config,
    ) -> Result<Self, NativeError> {
        let stream_id = socket.stream_id()?;
        let peer_addr = Some(socket.peer_addr()?);
        let max_read_size = (config.recv_buf_size as usize)
            .saturating_mul(config.mss as usize)
            .max(2048);
        Ok(Self {
            shared: Arc::new(Shared {
                socket,
                readiness,
                reading: AsyncMutex::new(2048),
                writing: AsyncMutex::new(()),
                closed: AtomicBool::new(false),
                close_complete: AtomicBool::new(false),
                close_finished: Notify::new(),
                stats_task: Mutex::new(None),
                max_read_size,
                file_messages: config.congestion
                    == Some(crate::config::CongestionType::File)
                    && config.message_api_enabled(),
                byte_stream: !config.message_api_enabled(),
            }),
            stream_id,
            peer_addr,
        })
    }

    /// The stream identifier advertised by the caller.
    pub fn stream_id(&self) -> &str {
        &self.stream_id
    }

    /// The remote socket address.
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_addr
    }

    /// Reads cumulative native statistics, or `None` after closure.
    pub async fn stats(&self) -> Option<Stats> {
        self.shared.socket.stats(false).ok()
    }

    /// Sends application data, waiting for send-buffer capacity when needed.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.shared.socket.id(), bytes = data.len())))]
    pub async fn write(&self, data: &[u8]) -> Result<usize, Error> {
        self.write_msg_ctrl(data, MsgCtrl::live()).await
    }

    /// Sends data with a source timestamp, time-to-live, and ordering metadata.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.shared.socket.id(), bytes = data.len())))]
    pub async fn write_msg_ctrl(&self, data: &[u8], mc: MsgCtrl) -> Result<usize, Error> {
        if (self.shared.file_messages || self.shared.byte_stream)
            && mc.src_time.is_some_and(|time| time.0 as u32 != 0)
        {
            return Err(Error::UnsupportedOperation(
                "source timestamps in native file mode",
            ));
        }
        if self.shared.byte_stream && !mc.msg_ttl.is_zero() {
            return Err(Error::UnsupportedOperation(
                "message time-to-live in native byte streams",
            ));
        }
        let _writing = self.shared.writing.lock().await;
        let mut written = 0;
        loop {
            if self.shared.closed.load(Ordering::Acquire) {
                return Err(Error::ConnectionBroken("connection closed"));
            }
            match self.shared.socket.send(&data[written..], &mc) {
                Ok(count) => {
                    written += count;
                    if !self.shared.byte_stream || written == data.len() {
                        return Ok(written);
                    }
                    if count == 0 {
                        return Err(Error::ConnectionBroken(
                            "native send made no progress",
                        ));
                    }
                }
                Err(error) if would_block(&error) => {
                    if !self.shared.readiness.writable().await {
                        return Err(Error::ConnectionBroken("connection closed"));
                    }
                }
                Err(error) => return Err(connection_error(error)),
            }
        }
    }

    /// Receives a message, or `None` once the connection has ended.
    pub async fn read(&self) -> Option<Vec<u8>> {
        self.read_msg_ctrl().await.map(|(data, _)| data)
    }

    /// Receives a message and its native delivery metadata.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.shared.socket.id())))]
    pub async fn read_msg_ctrl(&self) -> Option<(Vec<u8>, MsgCtrlRead)> {
        let mut capacity = self.shared.reading.lock().await;
        self.read_locked(&mut capacity).await
    }

    async fn read_locked(&self, capacity: &mut usize) -> Option<(Vec<u8>, MsgCtrlRead)> {
        loop {
            match self.receive(capacity) {
                Ok(Some(message)) => return Some(message),
                Ok(None) => {
                    if !self.shared.readiness.readable().await {
                        return self.receive(capacity).ok().flatten();
                    }
                }
                Err(error) => {
                    log::debug!("native receive ended: {error}");
                    return None;
                }
            }
        }
    }

    fn receive(
        &self,
        capacity: &mut usize,
    ) -> Result<Option<(Vec<u8>, MsgCtrlRead)>, NativeError> {
        if self.shared.file_messages {
            return match self.shared.socket.recv_file_message() {
                Ok(message) => Ok(Some(message)),
                Err(error) if would_block(&error) => Ok(None),
                Err(error) => Err(error),
            };
        }
        loop {
            let mut data = vec![0; *capacity];
            match self.shared.socket.recv(&mut data) {
                Ok((0, _)) => {
                    return Err(NativeError {
                        operation: "receive",
                        code: 2001,
                        message: "peer closed the connection".into(),
                    });
                }
                Ok((count, mut control)) => {
                    if self.shared.byte_stream {
                        control.pkt_seq = 0;
                        control.msg_no = 0;
                    }
                    data.truncate(count);
                    return Ok(Some((data, control)));
                }
                Err(error) if would_block(&error) => return Ok(None),
                Err(error)
                    if error.code == 5012 && *capacity < self.shared.max_read_size =>
                {
                    *capacity = capacity.saturating_mul(2).min(self.shared.max_read_size);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Waits for one message, then appends immediately available messages up to `max`.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.shared.socket.id(), max_messages = max)))]
    pub async fn read_batch(&self, out: &mut Vec<Vec<u8>>, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        let mut capacity = self.shared.reading.lock().await;
        let before = out.len();
        if let Some((data, _)) = self.read_locked(&mut capacity).await {
            out.push(data);
        } else {
            return 0;
        }
        while out.len() - before < max {
            match self.receive(&mut capacity) {
                Ok(Some((data, _))) => out.push(data),
                _ => break,
            }
        }
        out.len() - before
    }

    /// Drains outstanding sends up to the configured linger duration, then closes.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.shared.socket.id())))]
    pub async fn close(&self) {
        if !self.shared.closed.swap(true, Ordering::AcqRel) {
            let completion = CloseCompletion(self.shared.clone());
            tokio::spawn(async move {
                let completion = completion;
                let shared = &completion.0;
                shared.readiness.close();
                let _writing = shared.writing.lock().await;
                if let Some(task) = shared.stats_task.lock().unwrap().take() {
                    task.abort();
                }
                let linger = match shared.socket.get_option(SockOpt::Linger) {
                    Ok(SockOptValue::Duration(duration)) => duration,
                    _ => Duration::ZERO,
                };
                let deadline = tokio::time::Instant::now() + linger;
                while matches!(shared.socket.pending_send(), Ok(pending) if pending > 0) {
                    if tokio::time::Instant::now() >= deadline {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            });
        }
        let finished = self.shared.close_finished.notified();
        tokio::pin!(finished);
        finished.as_mut().enable();
        if !self.shared.close_complete.load(Ordering::Acquire) {
            finished.await;
        }
    }

    /// Reports the unsupported native peer-error operation through `log`.
    /// Use [`try_send_peer_error`](Self::try_send_peer_error) to handle it explicitly.
    pub async fn send_peer_error(&self, code: u32) {
        if let Err(error) = self.try_send_peer_error(code).await {
            log::warn!("{error}");
        }
    }

    /// Returns an explicit error: public libsrt cannot send arbitrary peer-error codes.
    pub async fn try_send_peer_error(&self, _code: u32) -> Result<(), Error> {
        Err(Error::UnsupportedOperation(
            "sending arbitrary peer-error codes",
        ))
    }

    /// Reads a typed runtime socket option.
    pub async fn get_option(&self, opt: SockOpt) -> Result<SockOptValue, Error> {
        if opt == SockOpt::StreamId {
            return Ok(SockOptValue::Str(self.stream_id.clone()));
        }
        self.shared.socket.get_option(opt).map_err(connection_error)
    }

    /// Updates a writable socket option without making native I/O blocking.
    pub async fn set_option(&self, opt: SockOpt, val: SockOptValue) -> Result<(), Error> {
        if opt.is_readonly() {
            return Err(Error::ReadOnlyOption);
        }
        self.shared
            .socket
            .set_option(opt, val)
            .map_err(connection_error)
    }

    /// Returns the current connection state.
    pub async fn state(&self) -> ConnState {
        if self.shared.close_complete.load(Ordering::Acquire) {
            ConnState::Closed
        } else if self.shared.closed.load(Ordering::Acquire) {
            ConnState::Closing
        } else {
            self.shared.socket.state()
        }
    }

    /// Returns native read, write, and error readiness flags.
    pub async fn events(&self) -> u32 {
        self.shared.socket.events()
    }

    /// Reads interval statistics and resets the interval counters.
    pub async fn stats_interval(&self) -> Option<Stats> {
        self.shared.socket.stats(true).ok()
    }

    /// Reads native statistics with averaged buffer measurements.
    pub async fn extended_stats(&self, clear: bool) -> Option<ExtendedStats> {
        self.shared.socket.extended_stats(clear).ok()
    }

    /// Registers or clears a periodic statistics callback; a zero interval is one second.
    pub async fn on_stats(
        &self,
        interval: Option<Duration>,
        callback: Option<Box<dyn FnMut(Stats) + Send>>,
    ) {
        let mut task = self.shared.stats_task.lock().unwrap();
        if let Some(previous) = task.take() {
            previous.abort();
        }
        if let (Some(interval), Some(mut callback)) = (interval, callback) {
            let interval = if interval.is_zero() {
                Duration::from_secs(1)
            } else {
                interval
            };
            let weak = Arc::downgrade(&self.shared);
            *task = Some(tokio::spawn(async move {
                let mut timer = tokio::time::interval_at(
                    tokio::time::Instant::now() + interval,
                    interval,
                );
                timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    timer.tick().await;
                    let Some(shared) = weak.upgrade() else { break };
                    if shared.closed.load(Ordering::Acquire) {
                        break;
                    }
                    match shared.socket.stats(true) {
                        Ok(stats) => callback(stats),
                        Err(_) => break,
                    }
                }
            }));
        }
    }
}

pub(super) fn would_block(error: &NativeError) -> bool {
    matches!(error.code, 6001 | 6002)
}

fn connection_error(error: NativeError) -> Error {
    match error.code {
        6001 | 6002 => Error::WouldBlock,
        6003 => Error::Timeout,
        2001 | 2002 | 5004 => Error::ConnectionBroken("native connection closed"),
        5003 => Error::InvalidOptionValue,
        _ => Error::Backend(error),
    }
}
