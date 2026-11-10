//! Group API compatibility and explicit native-backend capability errors.

use std::fmt;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::Conn;
use crate::config::Config;
use crate::errors::Error;

const UNSUPPORTED: &str = "bonded groups are not available through this backend";

/// The redundancy strategy requested for a group.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum GroupMode {
    /// Send on every member and deduplicate received packets.
    Broadcast,
    /// Use an active link with weighted standby links.
    Backup,
}

impl fmt::Display for GroupMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Broadcast => "broadcast",
            Self::Backup => "backup",
        })
    }
}

/// The lifecycle status of a group member.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemberStatus {
    /// Handshake in progress.
    Pending,
    /// Connected and ready for activation.
    Idle,
    /// Actively sending or receiving.
    Running,
    /// Failed, disconnected, or closed.
    Broken,
}

impl fmt::Display for MemberStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Broken => "broken",
        })
    }
}

/// The status and identity of a group member.
#[derive(Clone, Copy, Debug)]
pub struct GroupMemberData {
    /// Caller-assigned member identifier.
    pub token: i32,
    /// The member's lifecycle status.
    pub member_state: MemberStatus,
    /// Backup activation priority.
    pub weight: u16,
    /// The remote peer's address, when known.
    pub peer_addr: Option<SocketAddr>,
}

/// Aggregate statistics for a group.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupStats {
    /// Total member connections.
    pub members: usize,
    /// Members actively sending or receiving.
    pub active_members: usize,
    /// Total packets sent across all members.
    pub sent_packets: u64,
    /// Packets delivered after receive deduplication.
    pub recv_packets: u64,
    /// Duplicate packets discarded during receive.
    pub recv_dedups: u64,
}

/// A compatibility handle for the group API.
///
/// This backend does not implement bonded groups. Connecting, adding members,
/// and writing return [`Error::UnsupportedOperation`]. No native group is
/// allocated and no traffic is sent. After [`close`](Self::close), those
/// operations return [`Error::GroupClosed`].
pub struct Group {
    mode: GroupMode,
    closed: AtomicBool,
}

impl Group {
    /// Creates an empty compatibility handle for the requested mode.
    pub fn new(mode: GroupMode) -> Self {
        Self {
            mode,
            closed: AtomicBool::new(false),
        }
    }

    /// Returns zero because no native group has been allocated.
    pub fn group_id(&self) -> u32 {
        0
    }

    /// Returns the requested redundancy mode.
    pub fn mode(&self) -> GroupMode {
        self.mode
    }

    /// Has no effect because this backend does not implement bonded groups.
    pub fn set_stability_timeout(&self, _duration: Duration) {}

    /// Returns an explicit capability error without resolving or dialing `addr`.
    pub async fn connect(
        &self,
        _addr: &str,
        _config: &Config,
        _token: i32,
        _weight: u16,
    ) -> Result<(), Error> {
        Err(self.operation_error())
    }

    /// Returns an explicit capability error; the supplied connection is dropped.
    pub async fn add_conn(
        &self,
        _conn: Conn,
        _token: i32,
        _weight: u16,
    ) -> Result<(), Error> {
        Err(self.operation_error())
    }

    /// Returns an explicit capability error; the supplied connection is dropped.
    pub async fn add_pending_conn(
        &self,
        _conn: Conn,
        _token: i32,
        _weight: u16,
    ) -> Result<(), Error> {
        Err(self.operation_error())
    }

    /// Returns an explicit capability error without sending `data`.
    pub async fn write(&self, _data: &[u8]) -> Result<usize, Error> {
        Err(self.operation_error())
    }

    /// Returns `None` because no member connections can be established.
    pub async fn read(&self) -> Option<Vec<u8>> {
        None
    }

    /// Returns an empty list because no member connections can be established.
    pub fn members(&self) -> Vec<GroupMemberData> {
        Vec::new()
    }

    /// Returns zero counters for this empty compatibility handle.
    pub fn stats(&self) -> GroupStats {
        GroupStats::default()
    }

    /// Returns `None` because no member RTT has been measured.
    pub async fn rtt(&self) -> Option<Duration> {
        None
    }

    /// Marks this handle closed. Repeated calls have no effect.
    pub async fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn operation_error(&self) -> Error {
        if self.closed.load(Ordering::Acquire) {
            Error::GroupClosed
        } else {
            Error::UnsupportedOperation(UNSUPPORTED)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn unavailable_groups_never_report_successful_io() {
        for mode in [GroupMode::Broadcast, GroupMode::Backup] {
            let group = Group::new(mode);
            assert_eq!(group.mode(), mode);
            assert_eq!(group.group_id(), 0);
            assert_eq!(
                group
                    .connect("unresolved.invalid:9000", &Config::default(), 1, 1)
                    .await,
                Err(Error::UnsupportedOperation(UNSUPPORTED))
            );
            assert_eq!(
                group.write(b"payload").await,
                Err(Error::UnsupportedOperation(UNSUPPORTED))
            );
            assert_eq!(group.read().await, None);
            assert!(group.members().is_empty());
            assert_eq!(group.stats().members, 0);
            assert_eq!(group.stats().sent_packets, 0);
            assert_eq!(group.rtt().await, None);
        }
    }

    #[tokio::test]
    async fn close_is_idempotent_and_changes_the_operation_error() {
        let group = Group::new(GroupMode::Backup);
        group.close().await;
        group.close().await;
        assert_eq!(
            group
                .connect("127.0.0.1:9000", &Config::default(), 1, 1)
                .await,
            Err(Error::GroupClosed)
        );
        assert_eq!(group.write(b"payload").await, Err(Error::GroupClosed));
        assert_eq!(group.read().await, None);
    }
}
