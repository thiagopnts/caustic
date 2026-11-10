//! Rejection reasons, peer error codes, and sentinel connection errors.

use crate::packet::HandshakeType;

/// A handshake rejection code, carried in the `HandshakeType` field of a
/// rejection response. Codes ≥ 1000 pass through the wire format unchanged.
pub type RejectReason = HandshakeType;

/// Unknown reason.
pub const REJ_UNKNOWN: RejectReason = HandshakeType(1000);
/// System function error.
pub const REJ_SYSTEM: RejectReason = HandshakeType(1001);
/// Rejected by peer.
pub const REJ_PEER: RejectReason = HandshakeType(1002);
/// Resource allocation problem.
pub const REJ_RESOURCE: RejectReason = HandshakeType(1003);
/// Incorrect data in handshake.
pub const REJ_ROGUE: RejectReason = HandshakeType(1004);
/// Listener's backlog exceeded.
pub const REJ_BACKLOG: RejectReason = HandshakeType(1005);
/// Internal program error.
pub const REJ_IPE: RejectReason = HandshakeType(1006);
/// Socket is closing.
pub const REJ_CLOSE: RejectReason = HandshakeType(1007);
/// Peer version too old.
pub const REJ_VERSION: RejectReason = HandshakeType(1008);
/// Rendezvous cookie collision (reserved).
pub const REJ_RDV_COOKIE: RejectReason = HandshakeType(1009);
/// Wrong password.
pub const REJ_BAD_SECRET: RejectReason = HandshakeType(1010);
/// Password required or unexpected.
pub const REJ_UNSECURE: RejectReason = HandshakeType(1011);
/// Stream flag collision.
pub const REJ_MESSAGE_API: RejectReason = HandshakeType(1012);
/// Incompatible congestion controller.
pub const REJ_CONGESTION: RejectReason = HandshakeType(1013);
/// Incompatible packet filter.
pub const REJ_FILTER: RejectReason = HandshakeType(1014);
/// Incompatible group.
pub const REJ_GROUP: RejectReason = HandshakeType(1015);
/// Connection timeout.
pub const REJ_TIMEOUT: RejectReason = HandshakeType(1016);
/// Conflicting cryptographic configurations.
pub const REJ_CRYPTO: RejectReason = HandshakeType(1017);

/// Base for user-defined rejection codes. Codes ≥ 2000 pass through unchanged.
pub const REJ_USER_DEFINED: RejectReason = HandshakeType(2000);

// Extended rejection codes for access control (C++ `access_control.h`),
// within the user-defined range and passed through the wire unchanged.

/// Malformed stream ID.
pub const REJ_X_BAD_REQUEST: RejectReason = HandshakeType(1400);
/// Authentication required.
pub const REJ_X_UNAUTHORIZED: RejectReason = HandshakeType(1401);
/// Server overloaded.
pub const REJ_X_OVERLOADED: RejectReason = HandshakeType(1402);
/// Access denied.
pub const REJ_X_FORBIDDEN: RejectReason = HandshakeType(1403);
/// Resource not found.
pub const REJ_X_NOT_FOUND: RejectReason = HandshakeType(1404);
/// Unsupported mode.
pub const REJ_X_BAD_MODE: RejectReason = HandshakeType(1405);
/// Parameters unacceptable.
pub const REJ_X_UNACCEPTABLE: RejectReason = HandshakeType(1406);
/// Resource conflict.
pub const REJ_X_CONFLICT: RejectReason = HandshakeType(1409);
/// Resource locked.
pub const REJ_X_LOCKED: RejectReason = HandshakeType(1423);
/// Server internal error.
pub const REJ_X_INTERNAL_ERROR: RejectReason = HandshakeType(1500);
/// Service unavailable.
pub const REJ_X_UNAVAILABLE: RejectReason = HandshakeType(1503);

/// Peer error code sent via a `PEERERROR` control packet (RFC §3.2.10), carried
/// in the `type_specific` field of the control header.
///
/// Filesystem error on the peer (e.g. disk write failure during file transfer)
/// — the only code defined by the SRT spec. Matches C++ `EFILE = 4000`.
pub const PEER_ERROR_FILE_SYSTEM: u32 = 4000;

/// A transport backend failure with its operation and native error code.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[error("srt: {operation} failed (backend code {code}): {message}")]
pub struct BackendError {
    /// The backend operation that failed.
    pub operation: &'static str,
    /// The backend's error code.
    pub code: i32,
    /// The backend's diagnostic message.
    pub message: String,
}

/// Sentinel errors for common connection conditions.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A non-blocking send/receive could not complete immediately
    /// (`SRTO_SNDSYN`/`SRTO_RCVSYN` disabled).
    #[error("srt: operation would block")]
    WouldBlock,

    /// Operation attempted on a closed group (connection bonding).
    #[error("srt: group closed")]
    GroupClosed,

    /// `accept` called on a closed listener.
    #[error("srt: listener closed")]
    ListenerClosed,

    /// A nil connection was passed to a group or watcher.
    #[error("srt: nil connection")]
    NilConnection,

    /// No group member could send (all active/standby members failed or the
    /// group has no usable members).
    #[error("srt: all group members failed")]
    AllMembersFailed,

    /// The peer sent an error.
    #[error("srt: peer error")]
    PeerError,

    /// The connection timed out due to inactivity.
    #[error("srt: connection timeout")]
    ConnectionTimeout,

    /// The peer sent a shutdown control packet.
    #[error("srt: peer shutdown")]
    PeerShutdown,

    /// The selected backend does not implement the requested operation.
    #[error("srt: unsupported operation: {0}")]
    UnsupportedOperation(&'static str),

    /// A transport backend operation failed.
    #[error("{0}")]
    Backend(#[from] BackendError),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connection_and_group_errors_preserve_backend_sources() {
        let backend = BackendError {
            operation: "send",
            code: 2001,
            message: "connection lost".into(),
        };
        let connection_error = crate::conn::Error::from(backend.clone());
        let group_error = Error::from(backend.clone());
        for error in [
            &connection_error as &dyn std::error::Error,
            &group_error as &dyn std::error::Error,
        ] {
            let source = error.source().unwrap().downcast_ref::<BackendError>();
            assert_eq!(source, Some(&backend));
        }
    }
}
