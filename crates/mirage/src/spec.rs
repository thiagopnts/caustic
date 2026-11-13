//! Where mirage's stream comes from, and where it goes, as given on the
//! command line.

use std::net::{Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::str::FromStr;

use url::Url;

/// Where the stream comes from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Source {
    /// `srt://:6000`: encoders call mirage over SRT.
    SrtListen(SocketAddr),
    /// `srt://host:6000`: mirage calls an SRT listener.
    SrtCall(SocketAddr),
    /// `moq+https://relay/path`: mirage pulls a MoQ relay's broadcasts.
    Moq(Url),
    /// A transport stream file.
    File(PathBuf),
}

/// Where the swapped stream goes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Sink {
    /// `srt://:7000`: players call mirage over SRT.
    SrtListen(SocketAddr),
    /// `srt://host:7000`: mirage calls an SRT listener with the stream.
    SrtCall(SocketAddr),
    /// `moq://:4443`: mirage serves MoQ viewers.
    Moq(SocketAddr),
    /// A transport stream file.
    File(PathBuf),
}

impl FromStr for Source {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, String> {
        if let Some(address) = spec.strip_prefix("srt://") {
            return Ok(match srt(address)? {
                Endpoint::Listen(address) => Self::SrtListen(address),
                Endpoint::Call(address) => Self::SrtCall(address),
            });
        }
        if let Some(relay) = spec.strip_prefix("moq+") {
            let relay = Url::parse(relay).map_err(|error| format!("{spec}: {error}"))?;
            return Ok(Self::Moq(relay));
        }
        file(spec).map(Self::File)
    }
}

impl FromStr for Sink {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, String> {
        if let Some(address) = spec.strip_prefix("srt://") {
            return Ok(match srt(address)? {
                Endpoint::Listen(address) => Self::SrtListen(address),
                Endpoint::Call(address) => Self::SrtCall(address),
            });
        }
        if let Some(address) = spec.strip_prefix("moq://") {
            return match srt(address)? {
                Endpoint::Listen(address) => Ok(Self::Moq(address)),
                Endpoint::Call(_) => Err(format!(
                    "{spec}: MoQ serves, on an address of this host such as moq://:4443"
                )),
            };
        }
        file(spec).map(Self::File)
    }
}

/// An SRT endpoint: where mirage listens, or what it calls.
enum Endpoint {
    Listen(SocketAddr),
    Call(SocketAddr),
}

/// `:6000`, or an unspecified address such as `0.0.0.0:6000`, listens; a
/// host and port, resolved now, is called.
fn srt(address: &str) -> Result<Endpoint, String> {
    let address = address.trim_end_matches('/');
    if let Some(port) = address.strip_prefix(':') {
        let port = port
            .parse::<u16>()
            .map_err(|error| format!("{address}: {error}"))?;
        return Ok(Endpoint::Listen(SocketAddr::from((
            Ipv6Addr::UNSPECIFIED,
            port,
        ))));
    }
    let resolved = address
        .to_socket_addrs()
        .map_err(|error| format!("{address}: {error}"))?
        .next()
        .ok_or_else(|| format!("{address}: no address"))?;
    Ok(if resolved.ip().is_unspecified() {
        Endpoint::Listen(resolved)
    } else {
        Endpoint::Call(resolved)
    })
}

/// A file's path: anything that is not a URL.
fn file(spec: &str) -> Result<PathBuf, String> {
    if spec.contains("://") {
        return Err(format!(
            "{spec}: not srt://, moq://, or moq+https://, nor a file"
        ));
    }
    if spec.is_empty() {
        return Err("an empty path".into());
    }
    Ok(PathBuf::from(spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_listens_on_a_port_and_calls_a_host() {
        let any = |port: u16| SocketAddr::from((Ipv6Addr::UNSPECIFIED, port));
        assert_eq!("srt://:6000".parse(), Ok(Source::SrtListen(any(6000))));
        assert_eq!(
            "srt://0.0.0.0:6000".parse(),
            Ok(Source::SrtListen("0.0.0.0:6000".parse().unwrap()))
        );
        assert_eq!(
            "srt://127.0.0.1:9000/".parse(),
            Ok(Source::SrtCall("127.0.0.1:9000".parse().unwrap()))
        );
        assert_eq!("srt://:7000".parse(), Ok(Sink::SrtListen(any(7000))));
        assert_eq!(
            "srt://[::1]:7000".parse(),
            Ok(Sink::SrtCall("[::1]:7000".parse().unwrap()))
        );
        assert!("srt://:sixty".parse::<Source>().is_err());
    }

    #[test]
    fn moq_pulls_a_relay_and_serves_on_a_port() {
        assert_eq!(
            "moq+https://relay.example.com/anon".parse(),
            Ok(Source::Moq(
                Url::parse("https://relay.example.com/anon").unwrap()
            ))
        );
        assert_eq!(
            "moq://:4443".parse(),
            Ok(Sink::Moq(SocketAddr::from((Ipv6Addr::UNSPECIFIED, 4443))))
        );
        assert!(
            "moq://127.0.0.1:4443".parse::<Sink>().is_err(),
            "serves, rather than calls"
        );
        assert!("moq+not a url".parse::<Source>().is_err());
    }

    #[test]
    fn anything_else_is_a_file() {
        assert_eq!("clip.ts".parse(), Ok(Source::File("clip.ts".into())));
        assert_eq!("/tmp/out.ts".parse(), Ok(Sink::File("/tmp/out.ts".into())));
        assert!("rtmp://host/app".parse::<Source>().is_err());
        assert!("".parse::<Sink>().is_err());
    }
}
