use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{self, MaybeUninit, size_of};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::os::fd::AsRawFd;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use crate::config::{CongestionType, MAX_LINGER};
use crate::conn::{ConnState, ExtendedStats, KmState, SockOpt, SockOptValue, Stats};
use crate::io::ConnRequest;
use crate::msgctrl::{MsgCtrl, MsgCtrlRead};
use crate::{Config, NativeError};

type Result<T> = std::result::Result<T, NativeError>;
type AcceptCallback = Arc<dyn Fn(ConnRequest) -> Option<u32> + Send + Sync>;

const INVALID_SOCKET: i32 = -1;
const INVALID_PARAMETER: i32 = 5003;
const UNSUPPORTED: i32 = 5000;

#[derive(Clone, Copy, Debug)]
#[repr(i32)]
#[non_exhaustive]
enum OptionId {
    Mss = 0,
    SendSync = 1,
    ReceiveSync = 2,
    InitialSequence = 3,
    FlowWindow = 4,
    SendBuffer = 5,
    ReceiveBuffer = 6,
    UdpSendBuffer = 8,
    UdpReceiveBuffer = 9,
    Rendezvous = 12,
    MaxBandwidth = 16,
    Events = 18,
    SendData = 19,
    ReceiveData = 20,
    Sender = 21,
    Tsbpd = 22,
    InputBandwidth = 24,
    OverheadBandwidth = 25,
    Passphrase = 26,
    KeyLength = 27,
    KeyState = 28,
    IpTtl = 29,
    IpTos = 30,
    TooLateDrop = 31,
    SendDropDelay = 32,
    NakReport = 33,
    Version = 34,
    PeerVersion = 35,
    ConnectTimeout = 36,
    DriftTracer = 37,
    MinInputBandwidth = 38,
    SendKeyState = 40,
    ReceiveKeyState = 41,
    LossMaxTtl = 42,
    ReceiveLatency = 43,
    PeerLatency = 44,
    MinVersion = 45,
    StreamId = 46,
    Congestion = 47,
    MessageApi = 48,
    PayloadSize = 49,
    TransferType = 50,
    KeyRefreshRate = 51,
    KeyPreannounce = 52,
    EnforcedEncryption = 53,
    Ipv6Only = 54,
    PeerIdleTimeout = 55,
    BindToDevice = 56,
    PacketFilter = 60,
    RetransmitAlgorithm = 61,
}

pub(crate) struct Socket {
    handle: RwLock<Option<i32>>,
    options: Mutex<Options>,
    message_buffer: Mutex<Vec<u8>>,
    stats_carry: Mutex<StatsCarry>,
    callback: Mutex<Option<usize>>,
}

#[derive(Default)]
struct StatsCarry {
    recv_retrans: u64,
    recv_belated: u64,
}

struct Options {
    config: Config,
    snd_timeout: Duration,
    rcv_timeout: Duration,
}

impl Socket {
    pub(crate) fn new(config: &Config) -> Result<Self> {
        initialize()?;
        if config.group_connect {
            return Err(unsupported("configure group acceptance"));
        }
        if config.stream_id.contains('\0') {
            return Err(invalid(
                "configure stream identifier",
                "native stream identifiers cannot contain NUL bytes",
            ));
        }
        if config.crypto_mode == 2 && !config.tsbpd_enabled() {
            return Err(unsupported("configure AES-GCM without TSBPD"));
        }
        let handle = unsafe { srt_create_socket() };
        if handle == INVALID_SOCKET {
            return Err(last_error("create socket"));
        }
        let socket = Self::from_handle(handle, config.clone());
        socket.configure(config)?;
        Ok(socket)
    }

    fn from_handle(handle: i32, config: Config) -> Self {
        Self {
            handle: RwLock::new(Some(handle)),
            options: Mutex::new(Options {
                config,
                snd_timeout: Duration::ZERO,
                rcv_timeout: Duration::ZERO,
            }),
            stats_carry: Mutex::default(),
            message_buffer: Mutex::default(),
            callback: Mutex::new(None),
        }
    }

    pub(crate) fn id(&self) -> i32 {
        self.handle.read().unwrap().unwrap_or(INVALID_SOCKET)
    }

    fn with_handle<T>(
        &self,
        operation: &'static str,
        f: impl FnOnce(i32) -> Result<T>,
    ) -> Result<T> {
        let guard = self.handle.read().unwrap();
        let handle = guard.ok_or_else(|| NativeError {
            operation,
            code: 5004,
            message: "socket is closed".into(),
        })?;
        f(handle)
    }

    fn configure(&self, config: &Config) -> Result<()> {
        self.set_i32(
            OptionId::TransferType,
            i32::from(config.congestion == Some(CongestionType::File)),
        )?;
        self.set_str(OptionId::Congestion, config.congestion_string())?;
        self.set_i32(OptionId::Mss, config.mss)?;
        self.set_i32(OptionId::FlowWindow, config.fc)?;
        let packet_capacity = config.mss - 44;
        let buffer_slot_size = config.mss - 28;
        self.set_i32(
            OptionId::SendBuffer,
            config
                .send_buf_size
                .checked_mul(buffer_slot_size)
                .ok_or_else(|| {
                    invalid("configure send buffer", "buffer size exceeds native range")
                })?,
        )?;
        self.set_i32(
            OptionId::ReceiveBuffer,
            config
                .recv_buf_size
                .checked_mul(buffer_slot_size)
                .ok_or_else(|| {
                    invalid(
                        "configure receive buffer",
                        "buffer size exceeds native range",
                    )
                })?,
        )?;
        self.set_i64(OptionId::MaxBandwidth, config.max_bw)?;
        self.set_i64(OptionId::InputBandwidth, config.input_bw)?;
        self.set_i32(OptionId::OverheadBandwidth, config.overhead_bw)?;
        self.set_i64(OptionId::MinInputBandwidth, config.min_input_bw)?;
        self.set_bool(OptionId::Tsbpd, config.tsbpd_enabled())?;
        self.set_bool(OptionId::MessageApi, config.message_api_enabled())?;
        self.set_bool(OptionId::TooLateDrop, config.tlpktdrop_enabled())?;
        self.set_bool(
            OptionId::NakReport,
            config.nak_report.unwrap_or(true)
                && config.congestion != Some(CongestionType::File),
        )?;
        self.set_bool(OptionId::DriftTracer, config.drift_tracer_enabled())?;
        self.set_bool(
            OptionId::EnforcedEncryption,
            config.enforced_encryption.unwrap_or(true),
        )?;
        self.set_i32(OptionId::RetransmitAlgorithm, config.retransmit_algo())?;
        self.set_i32(
            OptionId::ReceiveLatency,
            milliseconds(config.recv_latency, "configure receive latency")?,
        )?;
        self.set_i32(
            OptionId::PeerLatency,
            milliseconds(config.peer_latency, "configure peer latency")?,
        )?;
        self.set_i32(
            OptionId::ConnectTimeout,
            milliseconds(config.conn_timeout, "configure connection timeout")?,
        )?;
        self.set_i32(
            OptionId::PeerIdleTimeout,
            milliseconds(config.peer_idle_timeout, "configure peer idle timeout")?,
        )?;
        self.set_i32(OptionId::MinVersion, config.min_version as i32)?;
        self.set_i32(OptionId::LossMaxTtl, config.loss_max_ttl)?;
        self.set_i32(OptionId::SendDropDelay, config.snd_drop_delay)?;
        if config.congestion != Some(CongestionType::File) || config.payload_size > 0 {
            self.set_i32(
                OptionId::PayloadSize,
                if config.payload_size > 0 {
                    config.payload_size
                } else {
                    packet_capacity
                },
            )?;
        }
        if !config.stream_id.is_empty() {
            self.set_str(OptionId::StreamId, &config.stream_id)?;
        }
        if !config.passphrase.is_empty() {
            self.set_str(OptionId::Passphrase, &config.passphrase)?;
            self.set_i32(OptionId::KeyLength, config.key_length)?;
            self.set_i32(
                OptionId::KeyRefreshRate,
                i32::try_from(config.km_refresh_rate).map_err(|_| {
                    invalid(
                        "configure key refresh",
                        "key refresh interval exceeds native range",
                    )
                })?,
            )?;
            self.set_i32(
                OptionId::KeyPreannounce,
                i32::try_from(config.km_pre_announce).map_err(|_| {
                    invalid(
                        "configure key announcement",
                        "key announcement interval exceeds native range",
                    )
                })?,
            )?;
        }
        self.with_handle("configure cipher", |handle| {
            match unsafe { lsrt_set_crypto_mode(handle, config.crypto_mode) } {
                0 => Ok(()),
                -2 => Err(unsupported("configure AES-GCM")),
                _ => Err(last_error("configure cipher")),
            }
        })?;
        self.with_handle("configure retransmission bandwidth", |handle| {
            match unsafe {
                lsrt_set_max_rexmit_bw(
                    handle,
                    if config.max_rexmit_bw == 0 {
                        -1
                    } else {
                        config.max_rexmit_bw
                    },
                )
            } {
                0 => Ok(()),
                -2 => Err(unsupported("configure retransmission bandwidth")),
                _ => Err(last_error("configure retransmission bandwidth")),
            }
        })?;
        if config.ip_ttl >= 0 {
            self.set_i32(OptionId::IpTtl, config.ip_ttl)?;
        }
        if config.ip_tos >= 0 {
            self.set_i32(OptionId::IpTos, config.ip_tos)?;
        }
        if config.udp_send_buf_size > 0 {
            self.set_i32(OptionId::UdpSendBuffer, config.udp_send_buf_size)?;
        }
        if config.udp_recv_buf_size > 0 {
            self.set_i32(OptionId::UdpReceiveBuffer, config.udp_recv_buf_size)?;
        }
        if let Some(value) = config.ipv6_only {
            self.set_i32(OptionId::Ipv6Only, i32::from(value))?;
        }
        if let Some(value) = config.sender {
            self.set_bool(OptionId::Sender, value)?;
        }
        if !config.bind_to_device.is_empty() {
            self.set_str(OptionId::BindToDevice, &config.bind_to_device)?;
        }
        if !config.packet_filter.is_empty() {
            self.set_str(OptionId::PacketFilter, &config.packet_filter)?;
        }
        self.set_bool(OptionId::SendSync, false)?;
        self.set_bool(OptionId::ReceiveSync, false)?;
        self.with_handle("disable native linger", |handle| {
            checked(
                unsafe { lsrt_disable_linger(handle) },
                "disable native linger",
            )
        })
    }

    pub(crate) fn acquire_udp(&self, socket: UdpSocket) -> Result<()> {
        self.with_handle("acquire UDP socket", |handle| {
            checked(
                unsafe { srt_bind_acquire(handle, socket.as_raw_fd()) },
                "acquire UDP socket",
            )?;
            // Successful acquisition transfers the descriptor to libsrt.
            mem::forget(socket);
            Ok(())
        })
    }

    pub(crate) fn set_rendezvous(&self, enabled: bool) -> Result<()> {
        self.set_bool(OptionId::Rendezvous, enabled)
    }

    pub(crate) fn connect(&self, peer: SocketAddr) -> Result<()> {
        let (address, length) = sockaddr(peer);
        self.with_handle("connect", |handle| {
            checked(
                unsafe {
                    srt_connect(
                        handle,
                        (&address as *const libc::sockaddr_storage).cast(),
                        length,
                    )
                },
                "connect",
            )
        })
    }

    pub(crate) fn listen(&self) -> Result<()> {
        self.set_accept_callback(Arc::new(|_| None))?;
        self.with_handle("listen", |handle| {
            checked(unsafe { srt_listen(handle, 128) }, "listen")
        })
    }

    pub(crate) fn accept(&self) -> Result<Self> {
        let config = self.options.lock().unwrap().config.clone();
        self.with_handle("accept", |handle| {
            let accepted =
                unsafe { srt_accept(handle, ptr::null_mut(), ptr::null_mut()) };
            if accepted == INVALID_SOCKET {
                return Err(last_error("accept"));
            }
            let socket = Self::from_handle(accepted, config);
            socket.set_bool(OptionId::SendSync, false)?;
            socket.set_bool(OptionId::ReceiveSync, false)?;
            socket.with_handle("disable native linger", |handle| {
                checked(
                    unsafe { lsrt_disable_linger(handle) },
                    "disable native linger",
                )
            })?;
            Ok(socket)
        })
    }

    pub(crate) fn local_addr(&self) -> Result<SocketAddr> {
        self.address(false)
    }
    pub(crate) fn peer_addr(&self) -> Result<SocketAddr> {
        self.address(true)
    }

    fn address(&self, peer: bool) -> Result<SocketAddr> {
        self.with_handle("query socket address", |handle| {
            let mut address: libc::sockaddr_storage = unsafe { mem::zeroed() };
            let mut length = size_of::<libc::sockaddr_storage>() as i32;
            let result = unsafe {
                if peer {
                    srt_getpeername(
                        handle,
                        (&mut address as *mut libc::sockaddr_storage).cast(),
                        &mut length,
                    )
                } else {
                    srt_getsockname(
                        handle,
                        (&mut address as *mut libc::sockaddr_storage).cast(),
                        &mut length,
                    )
                }
            };
            checked(result, "query socket address")?;
            unsafe { socket_addr((&address as *const libc::sockaddr_storage).cast()) }
                .ok_or_else(|| {
                    invalid(
                        "query socket address",
                        "native socket returned an unsupported address family",
                    )
                })
        })
    }

    pub(crate) fn stream_id(&self) -> Result<String> {
        self.get_str(OptionId::StreamId)
    }

    pub(crate) fn send(&self, bytes: &[u8], control: &MsgCtrl) -> Result<usize> {
        let length = i32::try_from(bytes.len())
            .map_err(|_| invalid("send", "message length exceeds native range"))?;
        let ttl = if control.msg_ttl.is_zero() {
            -1
        } else {
            milliseconds(control.msg_ttl, "send")?
        };
        self.with_handle("send", |handle| {
            let source_time = match control.src_time.map(|stamp| stamp.0 as u32) {
                Some(stamp) if stamp != 0 => {
                    let start = unsafe { srt_connection_time(handle) };
                    if start < 0 {
                        return Err(last_error("query connection time"));
                    }
                    source_timestamp(start, unsafe { srt_time_now() }, stamp)
                }
                _ => 0,
            };
            let sent = unsafe {
                lsrt_send(
                    handle,
                    bytes.as_ptr(),
                    length,
                    ttl,
                    i32::from(control.in_order),
                    source_time,
                )
            };
            if sent < 0 {
                Err(last_error("send"))
            } else {
                Ok(sent as usize)
            }
        })
    }

    pub(crate) fn recv(&self, buffer: &mut [u8]) -> Result<(usize, MsgCtrlRead)> {
        // MaybeUninit permits the same writes as the initialized byte buffer.
        let buffer = unsafe {
            std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast(), buffer.len())
        };
        self.receive(buffer)
    }

    pub(crate) fn recv_file_message(&self) -> Result<(Vec<u8>, MsgCtrlRead)> {
        let mut buffer = self.message_buffer.lock().unwrap();
        if buffer.capacity() == 0 {
            let options = self.options.lock().unwrap();
            let capacity = (options.config.recv_buf_size as usize)
                .checked_mul((options.config.mss - 44) as usize)
                .ok_or_else(|| {
                    invalid("receive message", "receive buffer exceeds native range")
                })?;
            buffer
                .try_reserve_exact(capacity)
                .map_err(|error| NativeError {
                    operation: "allocate message buffer",
                    code: 3002,
                    message: error.to_string(),
                })?;
        }
        let (length, control) = self.receive(buffer.spare_capacity_mut())?;
        // libsrt initialized exactly the returned prefix of the spare capacity.
        unsafe {
            buffer.set_len(length);
        }
        let message = buffer.to_vec();
        buffer.clear();
        Ok((message, control))
    }

    fn receive(&self, buffer: &mut [MaybeUninit<u8>]) -> Result<(usize, MsgCtrlRead)> {
        let length = i32::try_from(buffer.len())
            .map_err(|_| invalid("receive", "buffer length exceeds native range"))?;
        self.with_handle("receive", |handle| {
            let (mut sequence, mut message, mut boundary) = (0, 0, 0);
            let received = unsafe {
                lsrt_recv(
                    handle,
                    buffer.as_mut_ptr().cast(),
                    length,
                    &mut sequence,
                    &mut message,
                    &mut boundary,
                )
            };
            if received < 0 {
                return Err(last_error("receive"));
            }
            if received > length {
                return Err(invalid(
                    "receive",
                    "native byte count exceeds the supplied buffer",
                ));
            }
            Ok((
                received as usize,
                MsgCtrlRead {
                    boundary: if boundary == 0 { 3 } else { boundary },
                    pkt_seq: sequence as u32 & 0x7FFF_FFFF,
                    msg_no: message as u32 & 0x03FF_FFFF,
                },
            ))
        })
    }

    pub(crate) fn state(&self) -> ConnState {
        self.with_handle("query state", |handle| {
            Ok(match unsafe { srt_getsockstate(handle) } {
                5 => ConnState::Connected,
                6 => ConnState::Broken,
                7 => ConnState::Closing,
                8 | 9 => ConnState::Closed,
                _ => ConnState::Connecting,
            })
        })
        .unwrap_or(ConnState::Closed)
    }

    pub(crate) fn events(&self) -> u32 {
        self.get_i32(OptionId::Events)
            .map_or(8, |events| events as u32)
    }

    pub(crate) fn reject_reason(&self) -> u32 {
        self.with_handle("query rejection", |handle| {
            let reason = unsafe { srt_getrejectreason(handle) };
            Ok(if (1..1000).contains(&reason) {
                reason as u32 + 1000
            } else {
                reason.max(0) as u32
            })
        })
        .unwrap_or(0)
    }

    pub(crate) fn pending_send(&self) -> Result<usize> {
        self.with_handle("query pending send", |handle| {
            let (mut packets, mut bytes) = (0, 0);
            checked(
                unsafe { srt_getsndbuffer(handle, &mut packets, &mut bytes) },
                "query pending send",
            )?;
            Ok(bytes)
        })
    }

    pub(crate) fn stats(&self, clear: bool) -> Result<Stats> {
        self.snapshot(clear, true)
    }

    fn snapshot(&self, clear: bool, instantaneous: bool) -> Result<Stats> {
        let mut carry = self.stats_carry.lock().unwrap();
        self.with_handle("read statistics", |handle| {
            let mut stats = RawStats::default();
            checked(
                unsafe {
                    lsrt_stats(
                        handle,
                        i32::from(clear),
                        i32::from(instantaneous),
                        &mut stats,
                    )
                },
                "read statistics",
            )?;
            // These native counters have interval values but no lifetime fields.
            if clear {
                carry.recv_retrans =
                    carry.recv_retrans.saturating_add(stats.recv_retrans);
                carry.recv_belated =
                    carry.recv_belated.saturating_add(stats.recv_belated);
            } else {
                stats.recv_retrans =
                    stats.recv_retrans.saturating_add(carry.recv_retrans);
                stats.recv_belated =
                    stats.recv_belated.saturating_add(carry.recv_belated);
            }
            // Native statistics do not expose ACKACK/KM counts, RTT variance,
            // time since receive, or the protocol core's private rate estimates.
            Ok(stats.into())
        })
    }

    pub(crate) fn extended_stats(&self, clear: bool) -> Result<ExtendedStats> {
        let base = self.snapshot(clear, false)?;
        Ok(ExtendedStats {
            avg_snd_buf_pkts: base.send_buf_packets as f64,
            avg_snd_buf_bytes: base.send_buf_bytes as f64,
            avg_rcv_buf_pkts: base.recv_buf_packets as f64,
            avg_rcv_buf_bytes: base.recv_buf_bytes as f64,
            send_rate_bps: 0,
            send_rate_pps: 0,
            base,
        })
    }

    pub(crate) fn get_option(&self, option: SockOpt) -> Result<SockOptValue> {
        use SockOptValue as V;
        let config = self.options.lock().unwrap();
        let value = match option {
            SockOpt::MaxBw => V::I64(self.get_i64(OptionId::MaxBandwidth)?),
            SockOpt::PayloadSize => V::I32(self.get_i32(OptionId::PayloadSize)?),
            SockOpt::RcvLatency => V::Duration(Duration::from_millis(
                self.get_i32(OptionId::ReceiveLatency)?.max(0) as u64,
            )),
            SockOpt::SndLatency => V::Duration(Duration::from_millis(
                self.get_i32(OptionId::PeerLatency)?.max(0) as u64,
            )),
            SockOpt::State => V::State(self.state()),
            SockOpt::PeerVersion => V::U32(self.get_i32(OptionId::PeerVersion)? as u32),
            SockOpt::StreamId => V::Str(self.stream_id()?),
            SockOpt::Mss => V::I32(self.get_i32(OptionId::Mss)?),
            SockOpt::Fc => V::I32(self.get_i32(OptionId::FlowWindow)?),
            SockOpt::InputBw => V::I64(self.get_i64(OptionId::InputBandwidth)?),
            SockOpt::Isn => V::U32(self.get_i32(OptionId::InitialSequence)? as u32),
            SockOpt::PeerIsn => return Err(unsupported("query peer initial sequence")),
            SockOpt::SndKmState => {
                V::KmState(km_state(self.get_i32(OptionId::SendKeyState)?))
            }
            SockOpt::RcvKmState => {
                V::KmState(km_state(self.get_i32(OptionId::ReceiveKeyState)?))
            }
            SockOpt::KmState => V::KmState(km_state(self.get_i32(OptionId::KeyState)?)),
            SockOpt::SndData => V::I32(self.get_i32(OptionId::SendData)?),
            SockOpt::RcvData => V::I32(self.get_i32(OptionId::ReceiveData)?),
            SockOpt::SndBuf => V::I32(
                self.get_i32(OptionId::SendBuffer)?
                    / (self.get_i32(OptionId::Mss)? - 28).max(1),
            ),
            SockOpt::RcvBuf => V::I32(
                self.get_i32(OptionId::ReceiveBuffer)?
                    / (self.get_i32(OptionId::Mss)? - 28).max(1),
            ),
            SockOpt::FlightSize => V::I32(self.stats(false)?.flight_size as i32),
            SockOpt::Rtt => V::I64(self.stats(false)?.rtt_us),
            SockOpt::RttVar => return Err(unsupported("query RTT variance")),
            SockOpt::Version => V::U32(self.get_i32(OptionId::Version)? as u32),
            SockOpt::Congestion => V::Str(self.get_str(OptionId::Congestion)?),
            SockOpt::TransType => {
                V::Congestion(config.config.congestion.unwrap_or(CongestionType::Live))
            }
            SockOpt::MessageApi => V::Bool(self.get_bool(OptionId::MessageApi)?),
            SockOpt::TsbpdMode => V::Bool(self.get_bool(OptionId::Tsbpd)?),
            SockOpt::TlPktDrop => V::Bool(self.get_bool(OptionId::TooLateDrop)?),
            SockOpt::NakReport => V::Bool(self.get_bool(OptionId::NakReport)?),
            SockOpt::RetransmitAlgo => {
                V::I32(self.get_i32(OptionId::RetransmitAlgorithm)?)
            }
            SockOpt::PbKeyLen => V::I32(self.get_i32(OptionId::KeyLength)?),
            SockOpt::CryptoMode => {
                V::I32(self.with_handle("query cipher", |handle| {
                    let mut mode = 0;
                    checked(
                        unsafe { lsrt_get_crypto_mode(handle, &mut mode) },
                        "query cipher",
                    )?;
                    Ok(mode)
                })?)
            }
            SockOpt::PeerIdleTimeout => V::Duration(Duration::from_millis(
                self.get_i32(OptionId::PeerIdleTimeout)?.max(0) as u64,
            )),
            SockOpt::Linger => V::Duration(config.config.linger),
            SockOpt::Event => V::I32(self.events() as i32),
            SockOpt::DriftTracer => V::Bool(self.get_bool(OptionId::DriftTracer)?),
            SockOpt::PacketFilter => V::Str(self.get_str(OptionId::PacketFilter)?),
            SockOpt::MinVersion => V::U32(self.get_i32(OptionId::MinVersion)? as u32),
            SockOpt::EnforcedEncryption => {
                V::Bool(self.get_bool(OptionId::EnforcedEncryption)?)
            }
            SockOpt::GroupConnect => V::Bool(false),
            SockOpt::MaxRexmitBw => V::I64(config.config.max_rexmit_bw),
            SockOpt::OverheadBw => V::I32(self.get_i32(OptionId::OverheadBandwidth)?),
            SockOpt::MinInputBw => V::I64(self.get_i64(OptionId::MinInputBandwidth)?),
            SockOpt::SndDropDelay => V::I32(self.get_i32(OptionId::SendDropDelay)?),
            SockOpt::LossMaxTtl => V::I32(self.get_i32(OptionId::LossMaxTtl)?),
            SockOpt::SndSyn => V::Bool(config.config.snd_syn_enabled()),
            SockOpt::RcvSyn => V::Bool(config.config.rcv_syn_enabled()),
            SockOpt::SndTimeo => V::Duration(config.snd_timeout),
            SockOpt::RcvTimeo => V::Duration(config.rcv_timeout),
            _ => return Err(unsupported("query socket option")),
        };
        Ok(value)
    }

    pub(crate) fn set_option(&self, option: SockOpt, value: SockOptValue) -> Result<()> {
        if option.is_readonly() {
            return Err(invalid("set socket option", "option is read-only"));
        }
        let mut options = self.options.lock().unwrap();
        match (option, value) {
            (SockOpt::MaxBw, SockOptValue::I64(value)) if value >= 0 => {
                self.set_i64(OptionId::MaxBandwidth, value)
            }
            (SockOpt::InputBw, SockOptValue::I64(value)) if value >= 0 => {
                self.set_i64(OptionId::InputBandwidth, value)
            }
            (SockOpt::OverheadBw, SockOptValue::I32(value))
                if (5..=100).contains(&value) =>
            {
                self.set_i32(OptionId::OverheadBandwidth, value)
            }
            (SockOpt::MinInputBw, SockOptValue::I64(value)) if value >= 0 => {
                self.set_i64(OptionId::MinInputBandwidth, value)
            }
            (SockOpt::SndDropDelay, SockOptValue::I32(value)) => {
                self.set_i32(OptionId::SendDropDelay, value.max(-1))
            }
            (SockOpt::LossMaxTtl, SockOptValue::I32(value)) => {
                self.set_i32(OptionId::LossMaxTtl, value.max(0))
            }
            (SockOpt::SndSyn, SockOptValue::Bool(value)) => {
                options.config.snd_syn = Some(value);
                Ok(())
            }
            (SockOpt::RcvSyn, SockOptValue::Bool(value)) => {
                options.config.rcv_syn = Some(value);
                Ok(())
            }
            (SockOpt::Linger, SockOptValue::Duration(value)) => {
                options.config.linger = value.min(MAX_LINGER);
                Ok(())
            }
            (SockOpt::SndTimeo, SockOptValue::Duration(value)) => {
                options.snd_timeout = value;
                Ok(())
            }
            (SockOpt::RcvTimeo, SockOptValue::Duration(value)) => {
                options.rcv_timeout = value;
                Ok(())
            }
            _ => Err(invalid(
                "set socket option",
                "value has the wrong type or is outside the allowed range",
            )),
        }
    }

    pub(crate) fn set_accept_callback(&self, callback: AcceptCallback) -> Result<()> {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let mut previous = self.callback.lock().unwrap();
        if let Some(token) = *previous {
            callbacks().lock().unwrap().insert(token, callback);
            return Ok(());
        }
        let token = NEXT.fetch_add(1, Ordering::Relaxed);
        callbacks().lock().unwrap().insert(token, callback);
        let result = self.with_handle("register accept callback", |handle| {
            checked(
                unsafe {
                    srt_listen_callback(handle, accept_callback, token as *mut c_void)
                },
                "register accept callback",
            )
        });
        if result.is_err() {
            callbacks().lock().unwrap().remove(&token);
        } else if let Some(old) = previous.replace(token) {
            callbacks().lock().unwrap().remove(&old);
        }
        result
    }

    pub(crate) fn close(&self) {
        if let Some(handle) = self.handle.write().unwrap().take() {
            unsafe {
                srt_close(handle);
            }
        }
        if let Some(token) = self.callback.lock().unwrap().take() {
            callbacks().lock().unwrap().remove(&token);
        }
    }

    fn set_i32(&self, option: OptionId, value: i32) -> Result<()> {
        self.set_value(option, &value)
    }
    fn set_i64(&self, option: OptionId, value: i64) -> Result<()> {
        self.set_value(option, &value)
    }
    fn set_value<T>(&self, option: OptionId, value: &T) -> Result<()> {
        self.with_handle("set socket option", |handle| {
            checked(
                unsafe {
                    srt_setsockflag(
                        handle,
                        option as i32,
                        ptr::from_ref(value).cast(),
                        size_of::<T>() as i32,
                    )
                },
                "set socket option",
            )
        })
        .map_err(|error| option_error(error, option))
    }
    fn set_bool(&self, option: OptionId, value: bool) -> Result<()> {
        self.with_handle("set boolean socket option", |handle| {
            checked(
                unsafe { lsrt_set_bool(handle, option as i32, i32::from(value)) },
                "set boolean socket option",
            )
        })
        .map_err(|error| option_error(error, option))
    }
    fn set_str(&self, option: OptionId, value: &str) -> Result<()> {
        let length = i32::try_from(value.len()).map_err(|_| {
            invalid("set string socket option", "string exceeds native range")
        })?;
        self.with_handle("set string socket option", |handle| {
            checked(
                unsafe {
                    srt_setsockflag(handle, option as i32, value.as_ptr().cast(), length)
                },
                "set string socket option",
            )
        })
        .map_err(|error| option_error(error, option))
    }
    fn get_i32(&self, option: OptionId) -> Result<i32> {
        self.get_value(option)
    }
    fn get_i64(&self, option: OptionId) -> Result<i64> {
        self.get_value(option)
    }
    fn get_value<T: Default>(&self, option: OptionId) -> Result<T> {
        self.with_handle("get socket option", |handle| {
            let mut value = T::default();
            let mut size = size_of::<T>() as i32;
            checked(
                unsafe {
                    srt_getsockflag(
                        handle,
                        option as i32,
                        ptr::from_mut(&mut value).cast(),
                        &mut size,
                    )
                },
                "get socket option",
            )?;
            if size != size_of::<T>() as i32 {
                return Err(invalid(
                    "get socket option",
                    "native option has an unexpected size",
                ));
            }
            Ok(value)
        })
        .map_err(|error| option_error(error, option))
    }
    fn get_bool(&self, option: OptionId) -> Result<bool> {
        self.with_handle("get boolean socket option", |handle| {
            let mut value = 0;
            checked(
                unsafe { lsrt_get_bool(handle, option as i32, &mut value) },
                "get boolean socket option",
            )?;
            Ok(value != 0)
        })
        .map_err(|error| option_error(error, option))
    }
    fn get_str(&self, option: OptionId) -> Result<String> {
        self.with_handle("get string socket option", |handle| {
            let mut buffer = [0u8; 1024];
            let mut size = buffer.len() as i32;
            checked(
                unsafe {
                    srt_getsockflag(
                        handle,
                        option as i32,
                        buffer.as_mut_ptr().cast(),
                        &mut size,
                    )
                },
                "get string socket option",
            )?;
            let length = usize::try_from(size)
                .ok()
                .filter(|&n| n <= buffer.len())
                .ok_or_else(|| {
                    invalid(
                        "get string socket option",
                        "native option has an invalid length",
                    )
                })?;
            let bytes = &buffer[..length];
            let bytes = bytes.strip_suffix(&[0]).unwrap_or(bytes);
            Ok(String::from_utf8_lossy(bytes).into_owned())
        })
        .map_err(|error| option_error(error, option))
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.close();
    }
}

fn callbacks() -> &'static Mutex<HashMap<usize, AcceptCallback>> {
    static CALLBACKS: OnceLock<Mutex<HashMap<usize, AcceptCallback>>> = OnceLock::new();
    CALLBACKS.get_or_init(Mutex::default)
}

unsafe extern "C" fn accept_callback(
    opaque: *mut c_void,
    socket: i32,
    version: i32,
    address: *const libc::sockaddr,
    stream: *const c_char,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let callback = callbacks().lock().unwrap().get(&(opaque as usize)).cloned();
        let Some(callback) = callback else {
            return Some(1007);
        };
        let Some(remote_addr) = (unsafe { socket_addr(address) }) else {
            return Some(1004);
        };
        let stream_id = if stream.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(stream) }
                .to_string_lossy()
                .into_owned()
        };
        callback(ConnRequest {
            stream_id,
            remote_addr,
            hs_version: version as u32,
            group_id: 0,
            group_type: 0,
        })
    }));
    match result {
        Ok(None) => 0,
        rejected => {
            let reason = rejected.ok().flatten().unwrap_or(1006);
            let reason = if (1000..=1017).contains(&reason) {
                reason - 1000
            } else {
                reason
            };
            unsafe {
                srt_setrejectreason(socket, reason as i32);
            }
            -1
        }
    }
}

fn initialize() -> Result<()> {
    static INITIALIZED: OnceLock<Result<()>> = OnceLock::new();
    INITIALIZED
        .get_or_init(|| {
            checked(unsafe { srt_startup() }, "initialize libsrt")?;
            unsafe {
                srt_setloghandler(ptr::null_mut(), log_callback);
                srt_setloglevel(4);
            }
            Ok(())
        })
        .clone()
}

unsafe extern "C" fn log_callback(
    _: *mut c_void,
    level: i32,
    _: *const c_char,
    _: i32,
    _: *const c_char,
    message: *const c_char,
) {
    if message.is_null() {
        return;
    }
    let _ = catch_unwind(|| {
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        let level = diagnostic_level(level, &message);
        if log::log_enabled!(target: "libsrt_rs::native", level) {
            log::log!(target: "libsrt_rs::native", level, "{}", message.trim_end());
        }
    });
}

fn diagnostic_level(level: i32, message: &str) -> log::Level {
    // Native SRT labels normal nonblocking waits and asynchronous cleanup races as errors.
    if message.contains("srt_accept: no pending connection available at the moment")
        || (message.contains("remove_usock:")
            && message.contains(
                "not found as either socket or group. Removing only from epoll system.",
            ))
        || (message.contains("SRT:GC")
            && message.contains("epoll/update: IPE: update struck")
            && message.contains("which is NOT SUBSCRIBED to @"))
    {
        return log::Level::Debug;
    }
    match level {
        ..=3 => log::Level::Error,
        4 => log::Level::Warn,
        5 | 6 => log::Level::Info,
        _ => log::Level::Debug,
    }
}

fn last_error(operation: &'static str) -> NativeError {
    let code = unsafe { srt_getlasterror(ptr::null_mut()) };
    let pointer = unsafe { srt_getlasterror_str() };
    let message = if pointer.is_null() {
        "native operation failed".into()
    } else {
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    NativeError {
        operation,
        code,
        message,
    }
}

fn option_error(mut error: NativeError, option: OptionId) -> NativeError {
    error.message = format!("{:?}: {}", option, error.message);
    error
}

fn source_timestamp(start: i64, now: i64, wire: u32) -> i64 {
    if wire == 0 {
        return 0;
    }
    const PERIOD: i128 = 1 << 32;
    let age = i128::from(now).saturating_sub(i128::from(start)).max(0);
    let mut offset = age / PERIOD * PERIOD + i128::from(wire);
    if offset - age > PERIOD / 2 {
        offset -= PERIOD;
    } else if age - offset > PERIOD / 2 {
        offset += PERIOD;
    }
    (i128::from(start) + offset).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

fn invalid(operation: &'static str, message: &str) -> NativeError {
    NativeError {
        operation,
        code: INVALID_PARAMETER,
        message: message.into(),
    }
}

fn unsupported(operation: &'static str) -> NativeError {
    NativeError {
        operation,
        code: UNSUPPORTED,
        message: "operation is unavailable in this native backend".into(),
    }
}

fn checked(result: i32, operation: &'static str) -> Result<()> {
    if result < 0 {
        Err(last_error(operation))
    } else {
        Ok(())
    }
}

fn milliseconds(duration: Duration, operation: &'static str) -> Result<i32> {
    i32::try_from(duration.as_millis())
        .map_err(|_| invalid(operation, "duration exceeds native millisecond range"))
}

fn km_state(value: i32) -> KmState {
    match value {
        1 => KmState::Securing,
        2 => KmState::Secured,
        3 => KmState::NoSecret,
        4 => KmState::BadSecret,
        5 => KmState::BadCryptoMode,
        _ => KmState::Unsecured,
    }
}

fn sockaddr(address: SocketAddr) -> (libc::sockaddr_storage, i32) {
    let mut storage: libc::sockaddr_storage = unsafe { mem::zeroed() };
    let length = match address {
        SocketAddr::V4(address) => {
            let value = libc::sockaddr_in {
                sin_family: libc::AF_INET as _,
                sin_port: address.port().to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(address.ip().octets()),
                },
                ..unsafe { mem::zeroed() }
            };
            unsafe {
                ptr::write((&mut storage as *mut libc::sockaddr_storage).cast(), value);
            }
            size_of::<libc::sockaddr_in>()
        }
        SocketAddr::V6(address) => {
            let mut value: libc::sockaddr_in6 = unsafe { mem::zeroed() };
            value.sin6_family = libc::AF_INET6 as _;
            value.sin6_port = address.port().to_be();
            value.sin6_flowinfo = address.flowinfo();
            value.sin6_addr = libc::in6_addr {
                s6_addr: address.ip().octets(),
            };
            value.sin6_scope_id = address.scope_id();
            unsafe {
                ptr::write((&mut storage as *mut libc::sockaddr_storage).cast(), value);
            }
            size_of::<libc::sockaddr_in6>()
        }
    };
    (storage, length as i32)
}

unsafe fn socket_addr(address: *const libc::sockaddr) -> Option<SocketAddr> {
    if address.is_null() {
        return None;
    }
    match unsafe { (*address).sa_family } as i32 {
        libc::AF_INET => {
            let address = unsafe { &*address.cast::<libc::sockaddr_in>() };
            Some(SocketAddr::V4(SocketAddrV4::new(
                Ipv4Addr::from(address.sin_addr.s_addr.to_ne_bytes()),
                u16::from_be(address.sin_port),
            )))
        }
        libc::AF_INET6 => {
            let address = unsafe { &*address.cast::<libc::sockaddr_in6>() };
            Some(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(address.sin6_addr.s6_addr),
                u16::from_be(address.sin6_port),
                address.sin6_flowinfo,
                address.sin6_scope_id,
            )))
        }
        _ => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Event {
    pub(crate) fd: i32,
    pub(crate) events: i32,
}

pub(crate) struct Epoll(i32);

impl Epoll {
    pub(crate) fn new() -> Result<Self> {
        initialize()?;
        let handle = unsafe { srt_epoll_create() };
        if handle < 0 {
            return Err(last_error("create epoll"));
        }
        let epoll = Self(handle);
        checked(unsafe { srt_epoll_set(handle, 1) }, "configure epoll")?;
        Ok(epoll)
    }

    pub(crate) fn add(&self, socket: i32, events: i32) -> Result<()> {
        checked(
            unsafe { srt_epoll_add_usock(self.0, socket, &events) },
            "register epoll socket",
        )
    }
    pub(crate) fn update(&self, socket: i32, events: i32) -> Result<()> {
        checked(
            unsafe { srt_epoll_update_usock(self.0, socket, &events) },
            "update epoll socket",
        )
    }
    pub(crate) fn remove(&self, socket: i32) -> Result<()> {
        checked(
            unsafe { srt_epoll_remove_usock(self.0, socket) },
            "remove epoll socket",
        )
    }
    pub(crate) fn wait(&self, events: &mut [Event], timeout_ms: i64) -> Result<usize> {
        let length = i32::try_from(events.len()).map_err(|_| {
            invalid("wait for epoll", "event buffer exceeds native range")
        })?;
        let count =
            unsafe { srt_epoll_uwait(self.0, events.as_mut_ptr(), length, timeout_ms) };
        if count < 0 {
            Err(last_error("wait for epoll"))
        } else {
            Ok((count as usize).min(events.len()))
        }
    }
}

impl Drop for Epoll {
    fn drop(&mut self) {
        unsafe {
            srt_epoll_release(self.0);
        }
    }
}

unsafe extern "C" {
    fn srt_startup() -> i32;
    fn srt_create_socket() -> i32;
    fn srt_close(socket: i32) -> i32;
    fn srt_bind_acquire(socket: i32, udp: i32) -> i32;
    fn srt_connect(socket: i32, address: *const libc::sockaddr, length: i32) -> i32;
    fn srt_listen(socket: i32, backlog: i32) -> i32;
    fn srt_accept(socket: i32, address: *mut libc::sockaddr, length: *mut i32) -> i32;
    fn srt_getsockname(
        socket: i32,
        address: *mut libc::sockaddr,
        length: *mut i32,
    ) -> i32;
    fn srt_getpeername(
        socket: i32,
        address: *mut libc::sockaddr,
        length: *mut i32,
    ) -> i32;
    fn srt_setsockflag(
        socket: i32,
        option: i32,
        value: *const c_void,
        length: i32,
    ) -> i32;
    fn srt_getsockflag(
        socket: i32,
        option: i32,
        value: *mut c_void,
        length: *mut i32,
    ) -> i32;
    fn srt_getsockstate(socket: i32) -> i32;
    fn srt_getrejectreason(socket: i32) -> i32;
    fn srt_setrejectreason(socket: i32, reason: i32) -> i32;
    fn srt_connection_time(socket: i32) -> i64;
    fn srt_time_now() -> i64;
    fn srt_getsndbuffer(socket: i32, packets: *mut usize, bytes: *mut usize) -> i32;
    fn srt_listen_callback(
        socket: i32,
        callback: unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            *const libc::sockaddr,
            *const c_char,
        ) -> i32,
        opaque: *mut c_void,
    ) -> i32;
    fn srt_setloghandler(
        opaque: *mut c_void,
        callback: unsafe extern "C" fn(
            *mut c_void,
            i32,
            *const c_char,
            i32,
            *const c_char,
            *const c_char,
        ),
    );
    fn srt_setloglevel(level: i32);
    fn srt_getlasterror(system: *mut c_int) -> i32;
    fn srt_getlasterror_str() -> *const c_char;
    fn srt_epoll_create() -> i32;
    fn srt_epoll_set(epoll: i32, flags: i32) -> i32;
    fn srt_epoll_add_usock(epoll: i32, socket: i32, events: *const i32) -> i32;
    fn srt_epoll_update_usock(epoll: i32, socket: i32, events: *const i32) -> i32;
    fn srt_epoll_remove_usock(epoll: i32, socket: i32) -> i32;
    fn srt_epoll_uwait(epoll: i32, events: *mut Event, length: i32, timeout: i64) -> i32;
    fn srt_epoll_release(epoll: i32) -> i32;
    fn lsrt_set_bool(socket: i32, option: i32, value: i32) -> i32;
    fn lsrt_get_bool(socket: i32, option: i32, value: *mut i32) -> i32;
    fn lsrt_disable_linger(socket: i32) -> i32;
    fn lsrt_set_crypto_mode(socket: i32, mode: i32) -> i32;
    fn lsrt_get_crypto_mode(socket: i32, mode: *mut i32) -> i32;
    fn lsrt_set_max_rexmit_bw(socket: i32, bandwidth: i64) -> i32;
    fn lsrt_send(
        socket: i32,
        bytes: *const u8,
        length: i32,
        ttl: i32,
        inorder: i32,
        source_time: i64,
    ) -> i32;
    fn lsrt_recv(
        socket: i32,
        bytes: *mut u8,
        length: i32,
        sequence: *mut i32,
        message: *mut i32,
        boundary: *mut i32,
    ) -> i32;
    fn lsrt_stats(
        socket: i32,
        clear: i32,
        instantaneous: i32,
        stats: *mut RawStats,
    ) -> i32;
}
#[repr(C)]
#[derive(Default)]
struct RawStats {
    duration_us: i64,
    sent_packets: u64,
    sent_bytes: u64,
    sent_unique_packets: u64,
    sent_unique_bytes: u64,
    retrans_packets: u64,
    retrans_bytes: u64,
    recv_packets: u64,
    recv_bytes: u64,
    recv_unique_packets: u64,
    recv_unique_bytes: u64,
    recv_retrans: u64,
    recv_retrans_bytes: u64,
    lost_packets: u64,
    recv_loss: u64,
    send_loss_rate: f64,
    recv_loss_rate: f64,
    sent_total_bytes: u64,
    recv_total_bytes: u64,
    sent_unique_total_bytes: u64,
    recv_unique_total_bytes: u64,
    recv_loss_bytes: u64,
    retrans_total_bytes: u64,
    recv_retrans_total_bytes: u64,
    sent_drop_total_bytes: u64,
    recv_drop_total_bytes: u64,
    recv_belated_total_bytes: u64,
    recv_undecrypt_total_bytes: u64,
    mbps_send_rate: f64,
    mbps_recv_rate: f64,
    rtt_us: i64,
    rtt_var_us: i64,
    rtt_factor: f64,
    flight_size: usize,
    flow_window: usize,
    send_buf_packets: usize,
    send_buf_available: usize,
    send_buf_bytes: usize,
    recv_buf_packets: usize,
    recv_buf_available: usize,
    recv_buf_bytes: usize,
    us_since_last_recv: i64,
    negotiated_latency_us: i64,
    packet_receive_rate: u32,
    estimated_bandwidth: u32,
    pkt_send_period_us: i64,
    mbps_max_bw: f64,
    ms_snd_buf: i64,
    ms_rcv_buf: i64,
    smooth_bw: u32,
    smooth_delivery: u32,
    sent_acks: u64,
    sent_naks: u64,
    sent_ackacks: u64,
    recv_acks: u64,
    recv_naks: u64,
    recv_ackacks: u64,
    recv_dropped: u64,
    recv_dropped_bytes: u64,
    recv_belated: u64,
    recv_belated_bytes: u64,
    recv_undecrypt: u64,
    recv_undecrypt_bytes: u64,
    sent_dropped: u64,
    sent_dropped_bytes: u64,
    sent_km: u64,
    recv_km: u64,
    snd_km_state: i32,
    rcv_km_state: i32,
    peer_error_code: u32,
    snd_duration_us: i64,
    congestion_window: usize,
    reorder_tolerance: i32,
    reorder_distance: i32,
    rcv_avg_belated_time_us: i64,
    snd_filter_extra: u64,
    rcv_filter_extra: u64,
    rcv_filter_supply: u64,
    rcv_filter_loss: u64,
    negotiated_mss: i32,
    negotiated_fc: i32,
    ms_snd_tsbpd_delay_us: i64,
    ms_rcv_tsbpd_delay_us: i64,
}

impl From<RawStats> for Stats {
    fn from(raw: RawStats) -> Self {
        Self {
            duration_us: raw.duration_us,
            sent_packets: raw.sent_packets,
            sent_bytes: raw.sent_bytes,
            sent_unique_packets: raw.sent_unique_packets,
            sent_unique_bytes: raw.sent_unique_bytes,
            retrans_packets: raw.retrans_packets,
            retrans_bytes: raw.retrans_bytes,
            recv_packets: raw.recv_packets,
            recv_bytes: raw.recv_bytes,
            recv_unique_packets: raw.recv_unique_packets,
            recv_unique_bytes: raw.recv_unique_bytes,
            recv_retrans: raw.recv_retrans,
            recv_retrans_bytes: raw.recv_retrans_bytes,
            lost_packets: raw.lost_packets,
            recv_loss: raw.recv_loss,
            send_loss_rate: raw.send_loss_rate,
            recv_loss_rate: raw.recv_loss_rate,
            sent_total_bytes: raw.sent_total_bytes,
            recv_total_bytes: raw.recv_total_bytes,
            sent_unique_total_bytes: raw.sent_unique_total_bytes,
            recv_unique_total_bytes: raw.recv_unique_total_bytes,
            recv_loss_bytes: raw.recv_loss_bytes,
            retrans_total_bytes: raw.retrans_total_bytes,
            recv_retrans_total_bytes: raw.recv_retrans_total_bytes,
            sent_drop_total_bytes: raw.sent_drop_total_bytes,
            recv_drop_total_bytes: raw.recv_drop_total_bytes,
            recv_belated_total_bytes: raw.recv_belated_total_bytes,
            recv_undecrypt_total_bytes: raw.recv_undecrypt_total_bytes,
            mbps_send_rate: raw.mbps_send_rate,
            mbps_recv_rate: raw.mbps_recv_rate,
            rtt_us: raw.rtt_us,
            rtt_var_us: raw.rtt_var_us,
            rtt_factor: raw.rtt_factor,
            flight_size: raw.flight_size,
            flow_window: raw.flow_window,
            send_buf_packets: raw.send_buf_packets,
            send_buf_available: raw.send_buf_available,
            send_buf_bytes: raw.send_buf_bytes,
            recv_buf_packets: raw.recv_buf_packets,
            recv_buf_available: raw.recv_buf_available,
            recv_buf_bytes: raw.recv_buf_bytes,
            us_since_last_recv: raw.us_since_last_recv,
            negotiated_latency_us: raw.negotiated_latency_us,
            packet_receive_rate: raw.packet_receive_rate,
            estimated_bandwidth: raw.estimated_bandwidth,
            pkt_send_period_us: raw.pkt_send_period_us,
            mbps_max_bw: raw.mbps_max_bw,
            ms_snd_buf: raw.ms_snd_buf,
            ms_rcv_buf: raw.ms_rcv_buf,
            smooth_bw: raw.smooth_bw,
            smooth_delivery: raw.smooth_delivery,
            sent_acks: raw.sent_acks,
            sent_naks: raw.sent_naks,
            sent_ackacks: raw.sent_ackacks,
            recv_acks: raw.recv_acks,
            recv_naks: raw.recv_naks,
            recv_ackacks: raw.recv_ackacks,
            recv_dropped: raw.recv_dropped,
            recv_dropped_bytes: raw.recv_dropped_bytes,
            recv_belated: raw.recv_belated,
            recv_belated_bytes: raw.recv_belated_bytes,
            recv_undecrypt: raw.recv_undecrypt,
            recv_undecrypt_bytes: raw.recv_undecrypt_bytes,
            sent_dropped: raw.sent_dropped,
            sent_dropped_bytes: raw.sent_dropped_bytes,
            sent_km: raw.sent_km,
            recv_km: raw.recv_km,
            snd_km_state: km_state(raw.snd_km_state),
            rcv_km_state: km_state(raw.rcv_km_state),
            peer_error_code: raw.peer_error_code,
            snd_duration_us: raw.snd_duration_us,
            congestion_window: raw.congestion_window,
            reorder_tolerance: raw.reorder_tolerance,
            reorder_distance: raw.reorder_distance,
            rcv_avg_belated_time_us: raw.rcv_avg_belated_time_us,
            snd_filter_extra: raw.snd_filter_extra,
            rcv_filter_extra: raw.rcv_filter_extra,
            rcv_filter_supply: raw.rcv_filter_supply,
            rcv_filter_loss: raw.rcv_filter_loss,
            negotiated_mss: raw.negotiated_mss,
            negotiated_fc: raw.negotiated_fc,
            ms_snd_tsbpd_delay_us: raw.ms_snd_tsbpd_delay_us,
            ms_rcv_tsbpd_delay_us: raw.ms_rcv_tsbpd_delay_us,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::align_of;
    use std::sync::Barrier;

    fn configured_socket() -> Socket {
        let mut config = crate::default_config();
        config.validate().unwrap();
        Socket::new(&config).unwrap()
    }

    #[test]
    fn statistics_bridge_layout_matches_headers() {
        unsafe extern "C" {
            fn lsrt_stats_size() -> usize;
            fn lsrt_stats_alignment() -> usize;
        }
        assert_eq!(size_of::<RawStats>(), unsafe { lsrt_stats_size() });
        assert_eq!(align_of::<RawStats>(), unsafe { lsrt_stats_alignment() });
    }

    #[test]
    fn addresses_round_trip_with_ipv6_scope() {
        let addresses = [
            "192.0.2.7:3456".parse().unwrap(),
            SocketAddr::V6(SocketAddrV6::new(
                "fe80::1234".parse().unwrap(),
                4567,
                12,
                9,
            )),
        ];
        for address in addresses {
            let (native, _) = sockaddr(address);
            assert_eq!(
                unsafe { socket_addr(ptr::from_ref(&native).cast()) },
                Some(address)
            );
        }
        assert_eq!(unsafe { socket_addr(ptr::null()) }, None);
    }

    #[test]
    fn source_timestamps_follow_the_nearest_wrap_epoch() {
        const PERIOD: i64 = 1 << 32;
        let start = 7_000_000_000;
        assert_eq!(source_timestamp(start, start + 123, 0), 0);
        assert_eq!(source_timestamp(start, start + 123, PERIOD as u32), 0);
        assert_eq!(source_timestamp(start, start + 123, 100), start + 100);
        assert_eq!(
            source_timestamp(start, start + PERIOD + 100, 75),
            start + PERIOD + 75
        );
        assert_eq!(
            source_timestamp(start, start + PERIOD - 10, 5),
            start + PERIOD + 5
        );
        assert_eq!(
            source_timestamp(start, start + PERIOD + 10, u32::MAX),
            start + PERIOD - 1
        );
        assert_eq!(
            source_timestamp(start, start + 4 * PERIOD + 100, 75),
            start + 4 * PERIOD + 75
        );
    }

    #[test]
    fn expected_native_waits_and_cleanup_do_not_mask_real_errors() {
        assert_eq!(
            diagnostic_level(
                3,
                "srt_accept: no pending connection available at the moment"
            ),
            log::Level::Debug
        );
        assert_eq!(
            diagnostic_level(
                3,
                "remove_usock: @42 not found as either socket or group. Removing only from epoll system."
            ),
            log::Level::Debug
        );
        assert_eq!(
            diagnostic_level(
                3,
                "SRT:GC*E:SRT.ei: epoll/update: IPE: update struck E1 which is NOT SUBSCRIBED to @42"
            ),
            log::Level::Debug
        );
        assert_eq!(
            diagnostic_level(
                3,
                "epoll/update: IPE: update struck E1 which is NOT SUBSCRIBED to @42"
            ),
            log::Level::Error
        );
        assert_eq!(
            diagnostic_level(3, "srt_accept: system resource exhaustion"),
            log::Level::Error
        );
        assert_eq!(diagnostic_level(4, "peer packet loss"), log::Level::Warn);
    }

    #[test]
    fn unsupported_stream_identifiers_fail_without_truncation() {
        let mut config = crate::default_config();
        config.stream_id = "resource\0private".into();
        config.validate().unwrap();
        let error = Socket::new(&config).err().unwrap();
        assert_eq!(error.code, INVALID_PARAMETER);
        assert!(error.message.contains("NUL"));
    }

    #[test]
    fn native_options_are_typed_and_remain_nonblocking() {
        let socket = configured_socket();
        assert_eq!(
            socket.get_option(SockOpt::PayloadSize).unwrap(),
            SockOptValue::I32(1456)
        );
        assert_eq!(
            socket.get_option(SockOpt::MessageApi).unwrap(),
            SockOptValue::Bool(true)
        );
        assert_eq!(
            socket.get_option(SockOpt::SndSyn).unwrap(),
            SockOptValue::Bool(true)
        );
        for option in [SockOpt::SndSyn, SockOpt::RcvSyn] {
            socket
                .set_option(option, SockOptValue::Bool(false))
                .unwrap();
            assert_eq!(
                socket.get_option(option).unwrap(),
                SockOptValue::Bool(false)
            );
            socket.set_option(option, SockOptValue::Bool(true)).unwrap();
        }
        assert!(!socket.get_bool(OptionId::SendSync).unwrap());
        assert!(!socket.get_bool(OptionId::ReceiveSync).unwrap());
        let error = socket
            .set_option(SockOpt::MaxBw, SockOptValue::Bool(true))
            .unwrap_err();
        assert_eq!(error.code, INVALID_PARAMETER);
        assert_eq!(socket.reject_reason(), 0);
        assert_eq!(
            socket.get_option(SockOpt::RcvBuf).unwrap(),
            SockOptValue::I32(crate::config::DEFAULT_RECV_BUF_SIZE)
        );
        let error = socket.set_str(OptionId::Passphrase, "secret").unwrap_err();
        assert!(error.message.contains("Passphrase"));
        assert!(!error.message.contains("secret"));
    }

    #[test]
    fn closure_is_idempotent_and_invalidates_native_access() {
        let socket = configured_socket();
        socket.close();
        socket.close();
        assert_eq!(socket.id(), INVALID_SOCKET);
        assert_eq!(socket.state(), ConnState::Closed);
        assert_eq!(
            socket.send(b"closed", &MsgCtrl::live()).unwrap_err().code,
            5004
        );
    }

    #[test]
    fn failed_message_reads_keep_scratch_capacity_without_exposing_bytes() {
        let socket = configured_socket();
        assert!(socket.recv_file_message().is_err());
        let pointer = {
            let buffer = socket.message_buffer.lock().unwrap();
            assert!(buffer.is_empty());
            assert!(
                buffer.capacity() >= crate::config::DEFAULT_RECV_BUF_SIZE as usize * 1456
            );
            buffer.as_ptr()
        };
        assert!(socket.recv_file_message().is_err());
        let buffer = socket.message_buffer.lock().unwrap();
        assert!(buffer.is_empty());
        assert_eq!(buffer.as_ptr(), pointer);
    }

    #[test]
    fn callback_keeps_state_alive_while_socket_is_closed() {
        let socket = configured_socket();
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let callback: AcceptCallback = {
            let entered = entered.clone();
            let release = release.clone();
            Arc::new(move |_| {
                entered.wait();
                release.wait();
                None
            })
        };
        socket.set_accept_callback(callback.clone()).unwrap();
        let token = socket.callback.lock().unwrap().unwrap();
        let invocation = std::thread::spawn(move || {
            let (address, _) = sockaddr("127.0.0.1:5678".parse().unwrap());
            unsafe {
                accept_callback(
                    token as *mut c_void,
                    -1,
                    5,
                    ptr::from_ref(&address).cast(),
                    ptr::null(),
                )
            }
        });
        entered.wait();
        socket.close();
        assert_eq!(Arc::strong_count(&callback), 2);
        release.wait();
        assert_eq!(invocation.join().unwrap(), 0);
        assert_eq!(Arc::strong_count(&callback), 1);
    }

    #[test]
    fn callback_panics_do_not_cross_the_c_boundary() {
        let socket = configured_socket();
        socket
            .set_accept_callback(Arc::new(|_| panic!("callback failed")))
            .unwrap();
        let token = socket.callback.lock().unwrap().unwrap();
        let (address, _) = sockaddr("127.0.0.1:5678".parse().unwrap());
        assert_eq!(
            unsafe {
                accept_callback(
                    token as *mut c_void,
                    -1,
                    5,
                    ptr::from_ref(&address).cast(),
                    ptr::null(),
                )
            },
            -1
        );
    }
}
