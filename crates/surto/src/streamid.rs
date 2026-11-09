//! Structured SRT stream IDs (C++ access-control format).

use std::collections::HashMap;

/// The magic prefix for structured stream IDs.
const STREAM_ID_PREFIX: &str = "#!::";

/// The session type of a structured stream ID (the `t` key).
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum StreamType {
    /// Live media streaming (`stream`).
    Stream,
    /// File transfer (`file`).
    File,
    /// Authentication only (`auth`).
    Auth,
    /// Any other (non-standard) value.
    Other(String),
}

impl StreamType {
    fn parse(v: &str) -> StreamType {
        match v {
            "stream" => StreamType::Stream,
            "file" => StreamType::File,
            "auth" => StreamType::Auth,
            _ => StreamType::Other(v.to_string()),
        }
    }
}

/// The data direction of a structured stream ID (the `m` key).
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum StreamMode {
    /// Pull data from the server (`request`).
    Request,
    /// Push data to the server (`publish`).
    Publish,
    /// Both directions (`bidirectional`).
    Bidirectional,
    /// Any other (non-standard) value.
    Other(String),
}

impl StreamMode {
    fn parse(v: &str) -> StreamMode {
        match v {
            "request" => StreamMode::Request,
            "publish" => StreamMode::Publish,
            "bidirectional" => StreamMode::Bidirectional,
            _ => StreamMode::Other(v.to_string()),
        }
    }
}

/// The parsed fields of a structured SRT stream ID.
///
/// Absent typed keys (`t`, `m`) are `None`; absent string keys are empty.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct StreamIdInfo {
    /// `u` — user/application name.
    pub user_name: String,
    /// `r` — resource path (e.g. `live/stream`).
    pub resource_name: String,
    /// `h` — host name.
    pub host_name: String,
    /// `s` — session identifier.
    pub session_id: String,
    /// `t` — session type.
    pub stream_type: Option<StreamType>,
    /// `m` — data direction.
    pub mode: Option<StreamMode>,
    /// Any non-standard keys.
    pub extra: HashMap<String, String>,
}

/// Parses a raw SRT stream ID into structured fields.
///
/// Two formats are supported:
/// - **Bare path**: the entire string becomes [`resource_name`](StreamIdInfo::resource_name).
/// - **Structured**: starts with `#!::` followed by comma-separated `key=value`
///   pairs (e.g. `#!::u=admin,r=live/stream,m=publish`).
///
/// Returns `None` only if the `#!::` prefix is present but no valid pairs are
/// found; a bare path (including the empty string) always parses.
pub fn parse_stream_id(raw: &str) -> Option<StreamIdInfo> {
    let mut info = StreamIdInfo::default();

    // Bare path — no prefix.
    let Some(body) = raw.strip_prefix(STREAM_ID_PREFIX) else {
        info.resource_name = raw.to_string();
        return Some(info);
    };

    if body.is_empty() {
        return None;
    }

    let mut parsed = 0;
    for field in body.split(',') {
        let Some((k, v)) = field.split_once('=') else {
            continue; // no '=' — malformed
        };
        if k.is_empty() {
            continue; // empty key — malformed
        }
        parsed += 1;
        match k {
            "u" => info.user_name = v.to_string(),
            "r" => info.resource_name = v.to_string(),
            "h" => info.host_name = v.to_string(),
            "s" => info.session_id = v.to_string(),
            "t" => info.stream_type = Some(StreamType::parse(v)),
            "m" => info.mode = Some(StreamMode::parse(v)),
            _ => {
                info.extra.insert(k.to_string(), v.to_string());
            }
        }
    }

    if parsed == 0 { None } else { Some(info) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_access_control() {
        let info = parse_stream_id(
            "#!::u=admin,r=live/stream,m=publish,t=stream,h=srt.example.com,s=sess123",
        )
        .unwrap();
        assert_eq!(info.user_name, "admin");
        assert_eq!(info.resource_name, "live/stream");
        assert_eq!(info.host_name, "srt.example.com");
        assert_eq!(info.session_id, "sess123");
        assert_eq!(info.stream_type, Some(StreamType::Stream));
        assert_eq!(info.mode, Some(StreamMode::Publish));
        assert!(info.extra.is_empty());
    }

    #[test]
    fn subset_of_keys() {
        let info = parse_stream_id("#!::r=live/test,m=request").unwrap();
        assert_eq!(info.resource_name, "live/test");
        assert_eq!(info.mode, Some(StreamMode::Request));
        assert_eq!(info.stream_type, None);
        assert_eq!(info.user_name, "");
    }

    #[test]
    fn non_standard_keys_in_extra() {
        let info =
            parse_stream_id("#!::r=live/test,x-token=abc123,x-region=us-east").unwrap();
        assert_eq!(info.resource_name, "live/test");
        assert_eq!(info.extra.len(), 2);
        assert_eq!(info.extra["x-token"], "abc123");
        assert_eq!(info.extra["x-region"], "us-east");
    }

    #[test]
    fn bare_path() {
        let info = parse_stream_id("live/stream").unwrap();
        assert_eq!(info.resource_name, "live/stream");
    }

    #[test]
    fn empty_string() {
        let info = parse_stream_id("").unwrap();
        assert_eq!(info.resource_name, "");
    }

    #[test]
    fn prefix_only_fails() {
        assert!(parse_stream_id("#!::").is_none());
    }

    #[test]
    fn malformed_pairs_skipped() {
        let info = parse_stream_id("#!::r=live/test,badfield,=noval,m=publish").unwrap();
        assert_eq!(info.resource_name, "live/test");
        assert_eq!(info.mode, Some(StreamMode::Publish));
    }

    #[test]
    fn empty_value_valid() {
        let info = parse_stream_id("#!::r=,u=admin").unwrap();
        assert_eq!(info.resource_name, "");
        assert_eq!(info.user_name, "admin");
    }

    #[test]
    fn bidirectional_and_file() {
        let info = parse_stream_id("#!::m=bidirectional,t=file").unwrap();
        assert_eq!(info.mode, Some(StreamMode::Bidirectional));
        assert_eq!(info.stream_type, Some(StreamType::File));
    }

    #[test]
    fn auth_type() {
        let info = parse_stream_id("#!::t=auth,u=admin").unwrap();
        assert_eq!(info.stream_type, Some(StreamType::Auth));
        assert_eq!(info.user_name, "admin");
    }

    #[test]
    fn all_malformed_fails() {
        assert!(parse_stream_id("#!::badfield,=noval").is_none());
    }

    #[test]
    fn single_key() {
        let info = parse_stream_id("#!::u=viewer").unwrap();
        assert_eq!(info.user_name, "viewer");
    }
}
