//! Ring-buffer-based send and receive buffers for SRT.
//!
//! Power-of-two sizing and bitmask indexing provide O(1) access by sequence
//! number. Each buffer is owned by one connection state machine; time is
//! injected as [`Timestamp`](crate::clock::Timestamp) values.

mod recv;
mod send;

#[cfg(test)]
mod test_support;

pub use recv::{DeliveryTimeFunc, EntryState, InsertResult, RecvBuffer};
pub use send::SendBuffer;

use crate::packet::{DataHeader, HeaderBody, Packet, PacketPosition};
use crate::seq::Number;

/// Returns the smallest power of two `>= n`, with a floor of 1.
pub(crate) fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut n = n - 1;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n |= n >> 32;
    n + 1
}

// Buffers store data packets. These accessors return defaults for control
// packets, which have no data-header fields.

#[inline]
pub(crate) fn pkt_seq(p: &Packet) -> Number {
    Number::new(p.header.data().map_or(0, |d| d.sequence_number))
}

#[inline]
pub(crate) fn pkt_position(p: &Packet) -> PacketPosition {
    p.header
        .data()
        .map_or(PacketPosition::Single, |d| d.position)
}

#[inline]
pub(crate) fn pkt_order(p: &Packet) -> bool {
    p.header.data().is_none_or(|d| d.order)
}

#[inline]
pub(crate) fn pkt_message_number(p: &Packet) -> u32 {
    p.header.data().map_or(0, |d| d.message_number)
}

/// Marks a cloned packet as retransmitted.
#[inline]
pub(crate) fn mark_retransmitted(p: &mut Packet) {
    if let HeaderBody::Data(d) = &mut p.header.body {
        d.retransmitted = true;
    } else {
        // Promote a defaulted/control body to a retransmitted data header so the
        // flag survives; in practice the buffer only ever holds data packets.
        p.header.body = HeaderBody::Data(DataHeader {
            retransmitted: true,
            ..DataHeader::default()
        });
    }
}
