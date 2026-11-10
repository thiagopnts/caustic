//! OS-level UDP socket options applied before binding.
//!
//! [`Listener::bind`](super::Listener::bind) and [`dial`](super::dial) receive
//! already-bound sockets. Use [`bind_udp`] for options that must be set before
//! binding, such as `IPV6_V6ONLY`.
//!
//! TTL/TOS select the IPv4 options for IPv4-mapped IPv6 addresses.
//! `SO_BINDTODEVICE` is restricted to Linux IPv4 sockets. `IPV6_TCLASS` is applied
//! on Linux only; other platforms retain their default traffic class.

use std::io;
use std::net::SocketAddr;

use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;

use crate::config::Config;

/// Creates a UDP socket, applies the configured OS-level options **before**
/// binding to `addr`, and returns it as a tokio [`UdpSocket`] ready to hand to
/// [`Listener::bind`](super::Listener::bind) or [`dial`](super::dial).
///
/// Honors, from [`Config`]:
/// * `udp_send_buf_size` / `udp_recv_buf_size` → `SO_SNDBUF` / `SO_RCVBUF`,
/// * `ip_ttl` → `IP_TTL` or `IPV6_UNICAST_HOPS`,
/// * `ip_tos` → `IP_TOS` or `IPV6_TCLASS`,
/// * `ipv6_only` → `IPV6_V6ONLY` (IPv6 sockets only),
/// * `bind_to_device` → `SO_BINDTODEVICE` (Linux + IPv4 only).
///
/// Unset sentinels (`ip_ttl <= 0`, `ip_tos < 0`, zero buffer sizes, `None`,
/// empty device) leave the OS default in place. A config from
/// [`default_config`](crate::default_config) or `Config::default()` is safe to
/// pass without [`validate`](Config::validate)ing first — the gates skip its
/// sentinel values. The gates only skip sentinels, though; they do **not**
/// range-check, so a hand-set out-of-range value (`ip_ttl = 256`, a sub-MSS
/// buffer size) is applied verbatim and left for the kernel to reject. A caller
/// supplying its own option values should `validate()` the config first.
///
/// Must be called from within a tokio runtime (the final [`UdpSocket::from_std`]
/// registers with the reactor).
pub fn bind_udp(addr: SocketAddr, cfg: &Config) -> io::Result<UdpSocket> {
    let sock = Socket::new(Domain::for_address(addr), Type::DGRAM, Some(Protocol::UDP))?;
    apply_pre_bind_opts(&sock, addr, cfg)?;
    // Required before handing the std socket to tokio's from_std.
    sock.set_nonblocking(true)?;
    sock.bind(&addr.into())?;
    let std_sock: std::net::UdpSocket = sock.into();
    UdpSocket::from_std(std_sock)
}

/// Which IP-level option family applies to a given bind address — libsrt's
/// introspection rule (`channel.cpp`): an AF_INET socket, or an IPv6 socket bound
/// to a (non-unspecified) v4-mapped address, uses the IPv4-level option; every
/// other IPv6 case uses the IPv6-level option.
#[non_exhaustive]
enum IpLevel {
    /// `IP_TTL` / `IP_TOS`.
    V4,
    /// `IPV6_UNICAST_HOPS` / `IPV6_TCLASS`.
    V6,
}

fn ip_level(addr: SocketAddr) -> IpLevel {
    match addr {
        SocketAddr::V4(_) => IpLevel::V4,
        SocketAddr::V6(a) => {
            let ip = a.ip();
            // libsrt: a v4-mapped (and not unspecified) address takes the IPv4
            // option; unspecified `::` and real global v6 take the IPv6 option.
            if !ip.is_unspecified() && ip.to_ipv4_mapped().is_some() {
                IpLevel::V4
            } else {
                IpLevel::V6
            }
        }
    }
}

fn apply_pre_bind_opts(sock: &Socket, addr: SocketAddr, cfg: &Config) -> io::Result<()> {
    if cfg.udp_send_buf_size > 0 {
        sock.set_send_buffer_size(cfg.udp_send_buf_size as usize)?;
    }
    if cfg.udp_recv_buf_size > 0 {
        sock.set_recv_buffer_size(cfg.udp_recv_buf_size as usize)?;
    }

    // IPV6_V6ONLY — must precede bind (EINVAL afterward on Linux). Best-effort,
    // like libsrt (`channel.cpp` ignores the setsockopt result): a failure here
    // must not abort the bind.
    if addr.is_ipv6()
        && let Some(only) = cfg.ipv6_only
    {
        let _ = sock.set_only_v6(only);
    }

    let level = ip_level(addr);

    // Both -1 and 0 leave the default TTL unchanged.
    if cfg.ip_ttl > 0 {
        match level {
            IpLevel::V4 => sock.set_ttl_v4(cfg.ip_ttl as u32)?,
            IpLevel::V6 => sock.set_unicast_hops_v6(cfg.ip_ttl as u32)?,
        }
    }

    // Zero is a valid DSCP value (CS0); only -1 leaves the OS default unchanged.
    if cfg.ip_tos >= 0 {
        match level {
            IpLevel::V4 => sock.set_tos_v4(cfg.ip_tos as u32)?,
            IpLevel::V6 => set_tclass_v6(sock, cfg.ip_tos as u32)?,
        }
    }

    // SO_BINDTODEVICE — Linux + IPv4 only (see module docs).
    if !cfg.bind_to_device.is_empty() {
        bind_to_device(sock, addr, &cfg.bind_to_device)?;
    }

    Ok(())
}

/// Sets `IPV6_TCLASS` on Linux. Other platforms retain the OS default.
#[cfg(target_os = "linux")]
fn set_tclass_v6(sock: &Socket, tclass: u32) -> io::Result<()> {
    sock.set_tclass_v6(tclass)
}

#[cfg(not(target_os = "linux"))]
fn set_tclass_v6(_sock: &Socket, _tclass: u32) -> io::Result<()> {
    Ok(())
}

/// Binds the socket to a network interface (`SO_BINDTODEVICE`) via socket2's
/// `bind_device`. libsrt restricts this to AF_INET (`channel.cpp` throws
/// `MJ_NOTSUP` otherwise), so a non-IPv4 socket returns [`io::ErrorKind::Unsupported`].
/// Off Linux the option does not exist (libsrt compiles it out under
/// `SRT_ENABLE_BINDTODEVICE`), so the whole feature is a no-op.
#[cfg(target_os = "linux")]
fn bind_to_device(sock: &Socket, addr: SocketAddr, device: &str) -> io::Result<()> {
    if !addr.is_ipv4() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "SRTO_BINDTODEVICE requires an IPv4 socket",
        ));
    }
    sock.bind_device(Some(device.as_bytes()))
}

#[cfg(not(target_os = "linux"))]
fn bind_to_device(_sock: &Socket, _addr: SocketAddr, _device: &str) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::default_config;

    fn cfg() -> Config {
        default_config()
    }

    /// Builds an unbound socket and applies the pre-bind options to it, so the
    /// readback uses safe socket2 getters (the options are set on the socket
    /// regardless of bind, except IPV6_V6ONLY which is read pre-bind too).
    fn applied(addr: &str, cfg: &Config) -> io::Result<Socket> {
        let a: SocketAddr = addr.parse().unwrap();
        let s = Socket::new(Domain::for_address(a), Type::DGRAM, Some(Protocol::UDP))?;
        apply_pre_bind_opts(&s, a, cfg)?;
        Ok(s)
    }

    #[test]
    fn buffer_sizes_applied() {
        let mut c = cfg();
        c.udp_recv_buf_size = 32_768;
        c.udp_send_buf_size = 32_768;
        let s = applied("127.0.0.1:0", &c).unwrap();
        // Linux reports ~2× the requested SO_*BUF, so assert `>=` the request.
        assert!(s.recv_buffer_size().unwrap() >= 32_768);
        assert!(s.send_buffer_size().unwrap() >= 32_768);
    }

    #[test]
    fn ttl_and_tos_ipv4() {
        let mut c = cfg();
        c.ip_ttl = 5;
        c.ip_tos = 40;
        let s = applied("127.0.0.1:0", &c).unwrap();
        assert_eq!(s.ttl_v4().unwrap(), 5);
        assert_eq!(s.tos_v4().unwrap(), 40);
    }

    #[test]
    fn tos_zero_is_applied_ttl_zero_is_not() {
        // ip_tos = 0 (valid DSCP CS0) is applied; ip_ttl = 0 (sentinel) is skipped.
        let mut c = cfg();
        c.ip_ttl = 0;
        c.ip_tos = 0;
        let s = applied("127.0.0.1:0", &c).unwrap();
        assert_eq!(s.tos_v4().unwrap(), 0);
        // TTL untouched ⇒ the OS default (commonly 64), never 0.
        assert!(s.ttl_v4().unwrap() > 0);
    }

    #[test]
    fn ttl_ipv6_uses_unicast_hops() {
        let mut c = cfg();
        c.ip_ttl = 9;
        let s = applied("[::1]:0", &c).unwrap();
        assert_eq!(s.unicast_hops_v6().unwrap(), 9);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tos_ipv6_uses_tclass() {
        let mut c = cfg();
        c.ip_tos = 40;
        let s = applied("[::]:0", &c).unwrap();
        assert_eq!(s.tclass_v6().unwrap(), 40);
    }

    #[test]
    fn ipv6_only_applied_both_ways() {
        let mut c = cfg();
        c.ipv6_only = Some(true);
        assert!(applied("[::]:0", &c).unwrap().only_v6().unwrap());

        let mut c = cfg();
        c.ipv6_only = Some(false);
        assert!(!applied("[::]:0", &c).unwrap().only_v6().unwrap());
    }

    #[test]
    fn v4_mapped_address_uses_ipv4_ttl() {
        // libsrt's introspection: a v4-mapped IPv6 address takes IP_TTL, not hops.
        let mut c = cfg();
        c.ip_ttl = 7;
        let s = applied("[::ffff:127.0.0.1]:0", &c).unwrap();
        assert_eq!(s.ttl_v4().unwrap(), 7);
    }

    #[test]
    fn unset_options_are_a_noop() {
        // default_config ⇒ ttl/tos = -1, bufs = 0, ipv6_only = None, empty device.
        assert!(applied("127.0.0.1:0", &cfg()).is_ok());
    }

    #[test]
    fn v4_mapped_address_uses_ipv4_tos() {
        // libsrt's introspection: a v4-mapped IPv6 address takes IP_TOS, not TCLASS.
        let mut c = cfg();
        c.ip_tos = 40;
        let s = applied("[::ffff:127.0.0.1]:0", &c).unwrap();
        assert_eq!(s.tos_v4().unwrap(), 40);
    }

    /// End-to-end: bind_udp returns a usable tokio socket bound to the address.
    #[tokio::test]
    async fn bind_udp_binds_loopback() {
        let sock = bind_udp("127.0.0.1:0".parse().unwrap(), &cfg()).unwrap();
        assert!(sock.local_addr().unwrap().ip().is_loopback());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bind_to_device_ipv6_is_rejected() {
        // libsrt restricts SO_BINDTODEVICE to AF_INET; no privilege needed to hit it.
        let mut c = cfg();
        c.bind_to_device = "lo".into();
        let err = applied("[::1]:0", &c).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bind_to_device_ipv4_applies_or_needs_privilege() {
        // SO_BINDTODEVICE needs CAP_NET_RAW; tolerate EPERM under unprivileged CI.
        let mut c = cfg();
        c.bind_to_device = "lo".into();
        match applied("127.0.0.1:0", &c) {
            Ok(_) => {}
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bind_to_device_unknown_device_errors() {
        // A nonexistent device must surface an error (not be silently swallowed).
        let mut c = cfg();
        c.bind_to_device = "surto-no-such-dev0".into();
        assert!(applied("127.0.0.1:0", &c).is_err());
    }
}
