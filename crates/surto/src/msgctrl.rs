//! Per-message metadata for advanced send/receive operations (`SRT_MSGCTRL`).

use crate::clock::Timestamp;
use crate::packet::PacketPosition;
use std::time::Duration;

/// Per-message metadata: source timestamp and TTL on send; message boundary and
/// sequence info on receive.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct MsgCtrl {
    /// Custom source timestamp (send only). `None` uses the current time.
    pub src_time: Option<Timestamp>,

    /// Per-message time-to-live (send only). Packets older than this are dropped
    /// from the send buffer before retransmission. Zero means no per-message TTL
    /// (use the global TSBPD drop threshold).
    pub msg_ttl: Duration,

    /// Whether this message must be delivered in order (send only). When `false`,
    /// the receiver may deliver it out of order. Default `true` for live.
    pub in_order: bool,

    /// Packet position within a message (read only): one of the
    /// [`PacketPosition`] discriminants, as an `int`.
    pub boundary: i32,

    /// Sequence number of the message's last packet (read only). For a
    /// single-packet message this is also its only/first seq; for a multi-packet
    /// message it is the final fragment's seq, matching libsrt's `m_RcvBaseSeqNo`
    /// so bonded-group receive-dedup keys on the same value libsrt uses.
    pub pkt_seq: u32,

    /// Message number (read only).
    pub msg_no: u32,
}

impl MsgCtrl {
    /// Live-mode settings with in-order delivery enabled.
    pub fn live() -> MsgCtrl {
        MsgCtrl {
            in_order: true,
            ..MsgCtrl::default()
        }
    }
}

/// The read-only subset of [`MsgCtrl`], returned alongside the payload by
/// [`Connection::read_ctrl`](crate::conn::Connection::read_ctrl), populated from
/// the delivered packet header.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MsgCtrlRead {
    /// Packet position within the message (the [`PacketPosition`] discriminant).
    pub boundary: i32,
    /// Sequence number of the message's last packet (matches libsrt
    /// `m_RcvBaseSeqNo`; equals the only/first seq for single-packet messages).
    pub pkt_seq: u32,
    /// Message number.
    pub msg_no: u32,
}

/// Converts a [`PacketPosition`] to the [`MsgCtrl::boundary`] integer value.
pub fn boundary_from_position(pos: PacketPosition) -> i32 {
    pos as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_values() {
        assert_eq!(boundary_from_position(PacketPosition::Middle), 0b00);
        assert_eq!(boundary_from_position(PacketPosition::Last), 0b01);
        assert_eq!(boundary_from_position(PacketPosition::First), 0b10);
        assert_eq!(boundary_from_position(PacketPosition::Single), 0b11);
    }

    #[test]
    fn default_is_zeroed() {
        let mc = MsgCtrl::default();
        assert_eq!(mc.src_time, None);
        assert_eq!(mc.msg_ttl, Duration::ZERO);
        assert!(!mc.in_order);
    }
}
