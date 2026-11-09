//! The SRT packet-filter framework for Forward Error Correction (FEC).
//!
//! This implements XOR-based proactive loss recovery using row and column FEC
//! groups (per SMPTE 2022-1-2007), matching the wire format and recovery
//! behaviour of the reference C++ SRT `FECFilterBuiltin`. A [`FecSender`]
//! turns a stream of data packets into FEC control packets; a [`FecReceiver`]
//! consumes data and FEC packets and recovers single losses per group,
//! recursively across the two dimensions.
//!
//! The config string (e.g. `"fec,cols:10,rows:5,layout:staircase,arq:onreq"`)
//! is parsed by [`Config::parse`] and serialised by [`Config::format`].

mod fec;

pub use fec::{FecReceiver, FecSender, RecoveredPacket};

use core::fmt;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

/// Size of the FEC control-packet header, in bytes:
/// `[0]` group index (`-1` = row, `0..N` = column), `[1]` flag clip,
/// `[2..4]` length clip (big-endian).
pub const EXTRA_HEADER_SIZE: usize = 4;

/// Maximum FEC columns. The column group index rides a single signed byte on the
/// wire (`-1` = row, `0..=127` = column, see [`EXTRA_HEADER_SIZE`]), so a matrix
/// wider than 128 columns cannot be addressed at all. Bounding it also stops an
/// untrusted peer's handshake filter (adopted during FEC negotiation) from
/// triggering a huge `cols`-sized buffer allocation — an OOM DoS.
pub const MAX_COLS: u32 = 128;
/// Maximum FEC rows. No wire-index constraint (the row index is always `-1`), but
/// bounded to cap the per-series row-group allocation a peer filter would drive
/// (real configs use well under 20).
pub const MAX_ROWS: u32 = 128;

/// Cooperation level between FEC and ARQ (retransmission).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum ArqLevel {
    /// Send NAK immediately on gap detection; FEC recoveries are a bonus.
    Always,
    /// Defer NAK until the FEC group completes; only report what FEC can't
    /// recover. The default.
    #[default]
    OnReq,
    /// Suppress all NAK; rely entirely on FEC.
    Never,
}

/// How column groups are arranged in the packet stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Layout {
    /// Stagger column starting points by `(1 + rows)` per column. The default.
    #[default]
    Staircase,
    /// Place all column bases at the same matrix origin.
    Even,
}

/// Parsed FEC filter parameters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Config {
    /// Number of columns (mandatory, ≥ 2).
    pub cols: u32,
    /// Number of rows (1 = column-only).
    pub rows: u32,
    /// Column arrangement.
    pub layout: Layout,
    /// FEC/ARQ cooperation level.
    pub arq: ArqLevel,
    /// Suppress row FEC, emitting column FEC only.
    pub cols_only: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            cols: 0,
            rows: 1,
            layout: Layout::Staircase,
            arq: ArqLevel::OnReq,
            cols_only: false,
        }
    }
}

/// Errors from parsing or negotiating an FEC config.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The config string was empty.
    #[error("filter: empty config string")]
    Empty,
    /// The first token was neither `fec` nor a registered filter.
    #[error("filter: unknown filter type {0:?} (registered: fec)")]
    UnknownFilter(String),
    /// A parameter was not in `key:value` form.
    #[error("filter: invalid parameter {0:?} (expected key:value)")]
    InvalidParameter(String),
    /// A numeric parameter failed to parse.
    #[error("filter: invalid {key} value {val:?}")]
    InvalidValue {
        /// Parameter key.
        key: &'static str,
        /// Offending value.
        val: String,
    },
    /// `cols` was below the minimum of 2.
    #[error("filter: cols must be >= 2, got {0}")]
    ColsTooSmall(i64),
    /// `cols` exceeded [`MAX_COLS`].
    #[error("filter: cols must be <= {max}, got {0}", max = MAX_COLS)]
    ColsTooLarge(i64),
    /// `rows` was not positive.
    #[error("filter: rows must be positive, got {0}")]
    RowsNotPositive(i64),
    /// `rows` exceeded [`MAX_ROWS`].
    #[error("filter: rows must be <= {max}, got {0}", max = MAX_ROWS)]
    RowsTooLarge(i64),
    /// An unrecognised `layout` value.
    #[error("filter: invalid layout {0:?} (must be \"even\" or \"staircase\")")]
    InvalidLayout(String),
    /// An unrecognised `arq` value.
    #[error("filter: invalid arq {0:?} (must be \"always\", \"onreq\", or \"never\")")]
    InvalidArq(String),
    /// An unrecognised parameter key.
    #[error("filter: unknown parameter {0:?}")]
    UnknownParameter(String),
    /// The mandatory `cols` parameter was missing.
    #[error("filter: cols parameter is mandatory")]
    ColsMandatory,
    /// Local and peer configs disagreed on a parameter during negotiation.
    #[error("filter: {0} mismatch (local={local}, peer={peer})", local = .1, peer = .2)]
    Mismatch(&'static str, String, String),
}

impl Config {
    /// Parses a config string such as
    /// `"fec,cols:10,rows:5,layout:staircase,arq:onreq"`. The first token must
    /// be `fec`; `cols` is mandatory and must be ≥ 2.
    pub fn parse(s: &str) -> Result<Config, Error> {
        if s.is_empty() {
            return Err(Error::Empty);
        }
        let mut parts = s.split(',');
        let name = parts.next().unwrap_or("");
        // Registered aliases validate the name; connections still construct FEC directly.
        if name != "fec" && lookup(name).is_none() {
            return Err(Error::UnknownFilter(name.to_string()));
        }

        let mut cfg = Config::default();
        let mut has_cols = false;

        for part in parts {
            let (key, val) = part
                .split_once(':')
                .ok_or_else(|| Error::InvalidParameter(part.to_string()))?;
            match key {
                "cols" => {
                    let v: i64 = val.parse().map_err(|_| Error::InvalidValue {
                        key: "cols",
                        val: val.to_string(),
                    })?;
                    if v < 2 {
                        return Err(Error::ColsTooSmall(v));
                    }
                    if v > MAX_COLS as i64 {
                        return Err(Error::ColsTooLarge(v));
                    }
                    cfg.cols = v as u32;
                    has_cols = true;
                }
                "rows" => {
                    let v: i64 = val.parse().map_err(|_| Error::InvalidValue {
                        key: "rows",
                        val: val.to_string(),
                    })?;
                    if v <= 0 {
                        return Err(Error::RowsNotPositive(v));
                    }
                    if v > MAX_ROWS as i64 {
                        return Err(Error::RowsTooLarge(v));
                    }
                    cfg.rows = v as u32;
                }
                "layout" => {
                    cfg.layout = match val {
                        "staircase" => Layout::Staircase,
                        "even" => Layout::Even,
                        _ => return Err(Error::InvalidLayout(val.to_string())),
                    };
                }
                "arq" => {
                    cfg.arq = match val {
                        "always" => ArqLevel::Always,
                        "onreq" => ArqLevel::OnReq,
                        "never" => ArqLevel::Never,
                        _ => return Err(Error::InvalidArq(val.to_string())),
                    };
                }
                _ => return Err(Error::UnknownParameter(key.to_string())),
            }
        }

        if !has_cols {
            return Err(Error::ColsMandatory);
        }
        Ok(cfg)
    }

    /// Serialises this config back to the wire string format.
    pub fn format(&self) -> String {
        self.to_string()
    }

    /// Checks that a local and peer config are compatible (all parameters must
    /// match, per `packetfilter.cpp:CheckFilterCompat`), returning the agreed
    /// config.
    pub fn negotiate(self, peer: Config) -> Result<Config, Error> {
        if self.cols != peer.cols {
            return Err(Error::Mismatch(
                "cols",
                self.cols.to_string(),
                peer.cols.to_string(),
            ));
        }
        if self.rows != peer.rows {
            return Err(Error::Mismatch(
                "rows",
                self.rows.to_string(),
                peer.rows.to_string(),
            ));
        }
        if self.layout != peer.layout {
            return Err(Error::Mismatch(
                "layout",
                format!("{:?}", self.layout),
                format!("{:?}", peer.layout),
            ));
        }
        if self.arq != peer.arq {
            return Err(Error::Mismatch(
                "arq",
                format!("{:?}", self.arq),
                format!("{:?}", peer.arq),
            ));
        }
        Ok(self)
    }
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fec,cols:{}", self.cols)?;
        if self.rows > 1 {
            write!(f, ",rows:{}", self.rows)?;
        }
        match self.layout {
            Layout::Even => write!(f, ",layout:even")?,
            Layout::Staircase => write!(f, ",layout:staircase")?,
        }
        match self.arq {
            ArqLevel::Always => write!(f, ",arq:always"),
            ArqLevel::Never => write!(f, ",arq:never"),
            ArqLevel::OnReq => write!(f, ",arq:onreq"),
        }
    }
}

/// Extracts the filter name (first comma-separated token) from a config string.
pub fn filter_name(config: &str) -> &str {
    config.split(',').next().unwrap_or("")
}

/// Builds a packet filter from a parsed [`Config`]. `payload_size` is the
/// maximum payload per packet; `isn` is the initial sequence number applied to
/// both ends.
///
/// The registry is consulted by [`Config::parse`] only to validate the filter
/// name; the connection constructs its FEC pair directly
/// (`FecSender::new`/`FecReceiver::new` with the per-direction send/recv ISNs),
/// so registered factories are not invoked on the connection's data path.
pub type FilterFactory = fn(
    cfg: Config,
    payload_size: usize,
    isn: u32,
) -> Result<(FecSender, FecReceiver), Error>;

/// Constructs the built-in XOR-FEC sender/receiver pair.
fn fec_factory(
    cfg: Config,
    payload_size: usize,
    isn: u32,
) -> Result<(FecSender, FecReceiver), Error> {
    Ok((
        FecSender::new(cfg, payload_size, isn),
        FecReceiver::new(cfg, payload_size, isn),
    ))
}

/// Registered filter factories, keyed by name, including the built-in `fec`.
static REGISTRY: LazyLock<Mutex<HashMap<String, FilterFactory>>> = LazyLock::new(|| {
    let mut m: HashMap<String, FilterFactory> = HashMap::new();
    m.insert("fec".to_string(), fec_factory as FilterFactory);
    Mutex::new(m)
});

/// Registers a filter factory under `name`, so a config string whose first token
/// is `name` is accepted by [`Config::parse`].
/// The name must match the first comma-separated token of the config string.
pub fn register(name: &str, factory: FilterFactory) {
    REGISTRY.lock().unwrap().insert(name.to_string(), factory);
}

/// Returns the factory registered for `name`, or `None`.
/// [`Config::parse`] uses only its presence to validate a
/// non-`fec` filter name.
pub fn lookup(name: &str) -> Option<FilterFactory> {
    REGISTRY.lock().unwrap().get(name).copied()
}

/// Removes a registered filter factory so tests do not leak names into the
/// process-global registry. Tolerates a
/// poisoned lock so it still runs during unwinding.
#[cfg(test)]
pub(crate) fn unregister(name: &str) {
    REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(name);
}

#[cfg(test)]
mod tests;
