//! Shared helpers for the send/recv buffer test modules.

use crate::packet::{HeaderBody, Packet, PacketPosition};
use bytes::Bytes;

/// Builds a single-fragment data packet with message number 1.
pub(crate) fn data_pkt(seqno: u32, ts: u32, payload: &str) -> Packet {
    Packet::new_data(
        None,
        seqno,
        ts,
        0,
        Bytes::copy_from_slice(payload.as_bytes()),
    )
}

/// Builds a data packet with explicit position, message number, and order flag.
/// `order == false` allows out-of-order reads.
pub(crate) fn make_pkt(
    seqno: u32,
    pos: PacketPosition,
    msg_no: u32,
    order: bool,
    payload: &str,
) -> Packet {
    let mut p = data_pkt(seqno, 0, payload);
    if let HeaderBody::Data(d) = &mut p.header.body {
        d.position = pos;
        d.message_number = msg_no;
        d.order = order;
    }
    p
}

/// Sets a packet's position and message number (some tests construct via
/// `new_data` then tweak the header).
pub(crate) fn with_pos_msg(mut p: Packet, pos: PacketPosition, msg_no: u32) -> Packet {
    if let HeaderBody::Data(d) = &mut p.header.body {
        d.position = pos;
        d.message_number = msg_no;
    }
    p
}

/// Returns a packet's sequence number as a raw `u32`.
pub(crate) fn seq_no(p: &Packet) -> u32 {
    p.header.data().map_or(0, |d| d.sequence_number)
}

/// Returns a packet's message number.
pub(crate) fn msg_no(p: &Packet) -> u32 {
    p.header.data().map_or(0, |d| d.message_number)
}

/// Returns whether a cloned/returned packet carries the retransmitted flag.
pub(crate) fn is_retransmitted(p: &Packet) -> bool {
    p.header.data().is_some_and(|d| d.retransmitted)
}

/// Returns a packet's payload as a UTF-8 string slice for comparison.
pub(crate) fn payload(p: &Packet) -> &str {
    std::str::from_utf8(&p.data).unwrap_or("<non-utf8>")
}
