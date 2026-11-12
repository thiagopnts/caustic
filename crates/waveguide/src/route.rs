//! Routes: from what a session says about itself to the broadcast it
//! publishes, or a refusal. A route is any `Fn(&SessionInfo) -> Option<String>`;
//! authorization goes there too.

use crate::SessionInfo;

/// Names each session's broadcast after its stream id, under `prefix`:
/// with prefix `live/`, stream ids `cam1`, `/cam1`, and `live/cam1` all
/// publish `live/cam1`. A session without a stream id is refused.
pub fn stream_id(
    prefix: impl Into<String>,
) -> impl Fn(&SessionInfo) -> Option<String> + Send + Sync + 'static {
    let prefix = prefix.into();
    move |info| {
        let id = info.stream_id.trim_start_matches('/');
        let name = id.strip_prefix(prefix.as_str()).unwrap_or(id);
        (!name.is_empty()).then(|| format!("{prefix}{name}"))
    }
}

/// Publishes every session as `name`.
pub fn fixed(
    name: impl Into<String>,
) -> impl Fn(&SessionInfo) -> Option<String> + Send + Sync + 'static {
    let name = name.into();
    move |_| Some(name.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(stream_id: &str) -> SessionInfo {
        SessionInfo {
            stream_id: stream_id.to_string(),
            peer: None,
        }
    }

    #[test]
    fn stream_ids_name_broadcasts_under_a_prefix() {
        let route = stream_id("live/");
        for id in ["cam1", "/cam1", "live/cam1", "/live/cam1"] {
            assert_eq!(route(&session(id)).as_deref(), Some("live/cam1"), "{id}");
        }
        assert_eq!(
            route(&session("studio/b")).as_deref(),
            Some("live/studio/b")
        );
        for id in ["", "/", "live/", "/live/"] {
            assert_eq!(route(&session(id)), None, "{id:?}");
        }
        assert_eq!(fixed("files/a")(&session("")).as_deref(), Some("files/a"));
    }
}
