//! The rendezvous-mode handshake state machine (sans-io).
//!
//! Both peers dial each other simultaneously (no listener): they exchange
//! WAVEHAND / CONCLUSION / AGREEMENT packets, resolve who plays the
//! INITIATOR vs RESPONDER role via a *cookie contest*, and drive a small state
//! machine to a connected state.
//!
//! The state machine is independent of sockets and timers. Its async driver
//! lives in `crate::io`.

use std::fmt;

use crate::errors::{REJ_RDV_COOKIE, REJ_ROGUE};
use crate::packet::HandshakeType;

/// Rendezvous handshake state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RdvState {
    /// Initial: no contact from the peer yet.
    Waving,
    /// Received the peer's WAVEHAND.
    Attention,
    /// Received the peer's CONCLUSION while still WAVING (serial arrangement).
    Fine,
    /// RESPONDER received CONCLUSION+HSREQ in ATTENTION.
    Initiated,
    /// Final connected state.
    Connected,
}

impl fmt::Display for RdvState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RdvState::Waving => "WAVING",
            RdvState::Attention => "ATTENTION",
            RdvState::Fine => "FINE",
            RdvState::Initiated => "INITIATED",
            RdvState::Connected => "CONNECTED",
        })
    }
}

/// The role assigned by the cookie contest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RdvSide {
    /// Unresolved (cookie collision) — re-WAVEHAND, do not run the state machine.
    Draw,
    /// Larger cookie → sends HSREQ first.
    Initiator,
    /// Smaller cookie → sends HSRSP in response.
    Responder,
}

/// The result of a state-machine transition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RdvTransition {
    /// The state to move to.
    pub new_state: RdvState,
    /// The handshake type of the response to send — or a rejection code (test
    /// it with [`HandshakeType::is_rejection`]).
    pub rsp_type: HandshakeType,
    /// Whether to attach extensions (HSREQ/HSRSP, plus KM) to the response.
    pub needs_ext: bool,
    /// When [`needs_ext`](Self::needs_ext) is set, `true` selects HSRSP, `false`
    /// HSREQ.
    pub needs_hsrsp: bool,
}

/// Determines the INITIATOR/RESPONDER role by comparing the two cookies.
///
/// The arithmetic is load-bearing and matches the upstreams bit-for-bit: the
/// cookies are reinterpreted as `i32`, subtracted in `i64` space, and the role
/// is decided by bit 31 of the 64-bit difference (NOT a 32-bit sign test) plus a
/// signed `i32` magnitude tie-break. Equal cookies (mod 2³²) are a draw.
pub fn rdv_cookie_contest(agent_cookie: u32, peer_cookie: u32) -> RdvSide {
    let agent = agent_cookie as i32;
    let peer = peer_cookie as i32;
    let contest = agent as i64 - peer as i64;

    if contest & 0xFFFF_FFFF == 0 {
        return RdvSide::Draw;
    }
    if contest & 0x8000_0000 != 0 {
        let revert = peer as i64 - agent as i64;
        if revert & 0x8000_0000 != 0 && agent > peer {
            return RdvSide::Initiator;
        }
        return RdvSide::Responder;
    }
    RdvSide::Initiator
}

/// Computes the next rendezvous handshake state and response.
///
/// A pure function of the current `state`, the received handshake `recv_type`,
/// our resolved `side`, and whether the received CONCLUSION carried extension
/// flags (`has_ext_flags` = `recv_type == CONCLUSION && extension_field != 0`).
///
/// The `Draw` arm is defensive only: the driver MUST run [`rdv_cookie_contest`]
/// and reject a `Draw` side before calling this. The defensive `Draw` arm
/// returns `REJ_RDV_COOKIE` as a terminal rejection.
pub fn rdv_switch_state(
    state: RdvState,
    recv_type: HandshakeType,
    side: RdvSide,
    has_ext_flags: bool,
) -> RdvTransition {
    let t = |new_state, rsp_type, needs_ext, needs_hsrsp| RdvTransition {
        new_state,
        rsp_type,
        needs_ext,
        needs_hsrsp,
    };
    let is_initiator = side == RdvSide::Initiator;
    let is_responder = side == RdvSide::Responder;

    match state {
        RdvState::Waving => {
            if recv_type == HandshakeType::WAVEHAND {
                return t(
                    RdvState::Attention,
                    HandshakeType::CONCLUSION,
                    is_initiator,
                    false,
                );
            }
            if recv_type == HandshakeType::CONCLUSION {
                return t(
                    RdvState::Fine,
                    HandshakeType::CONCLUSION,
                    true,
                    is_responder,
                );
            }
        }

        RdvState::Attention => {
            if recv_type == HandshakeType::WAVEHAND {
                // Peer missed our CONCLUSION; resend it.
                return t(
                    RdvState::Attention,
                    HandshakeType::CONCLUSION,
                    is_initiator,
                    false,
                );
            }
            if recv_type == HandshakeType::CONCLUSION {
                if is_initiator {
                    if !has_ext_flags {
                        // Empty CONCLUSION — peer has not sent HSRSP yet; keep waiting.
                        return t(
                            RdvState::Attention,
                            HandshakeType::CONCLUSION,
                            true,
                            false,
                        );
                    }
                    // CONCLUSION+HSRSP — we are done.
                    return t(
                        RdvState::Connected,
                        HandshakeType::AGREEMENT,
                        false,
                        false,
                    );
                }
                if is_responder {
                    if !has_ext_flags {
                        // Empty CONCLUSION — peer has not sent HSREQ yet; keep waiting.
                        return t(
                            RdvState::Attention,
                            HandshakeType::CONCLUSION,
                            false,
                            false,
                        );
                    }
                    // CONCLUSION+HSREQ — respond with HSRSP.
                    return t(RdvState::Initiated, HandshakeType::CONCLUSION, true, true);
                }
                // The cookie contest should already have rejected a draw.
                return t(RdvState::Waving, REJ_RDV_COOKIE, false, false);
            }
            if recv_type == HandshakeType::AGREEMENT {
                if is_initiator {
                    // Peer already sent AGREEMENT — we are connected.
                    return t(RdvState::Connected, HandshakeType::DONE, false, false);
                }
                // RESPONDER got AGREEMENT before completing the exchange — resend
                // CONCLUSION+HSRSP.
                return t(RdvState::Attention, HandshakeType::CONCLUSION, true, true);
            }
        }

        RdvState::Fine => {
            if recv_type == HandshakeType::CONCLUSION {
                if is_initiator && has_ext_flags {
                    // CONCLUSION+HSRSP — we are done.
                    return t(
                        RdvState::Connected,
                        HandshakeType::AGREEMENT,
                        false,
                        false,
                    );
                }
                // Repeated CONCLUSION, or RESPONDER awaiting AGREEMENT — resend ours.
                return t(
                    RdvState::Fine,
                    HandshakeType::CONCLUSION,
                    true,
                    is_responder,
                );
            }
            if recv_type == HandshakeType::AGREEMENT {
                return t(RdvState::Connected, HandshakeType::DONE, false, false);
            }
        }

        RdvState::Initiated => {
            if recv_type == HandshakeType::AGREEMENT {
                return t(RdvState::Connected, HandshakeType::DONE, false, false);
            }
            if recv_type == HandshakeType::CONCLUSION {
                // Peer missed our CONCLUSION+HSRSP; resend it.
                return t(RdvState::Initiated, HandshakeType::CONCLUSION, true, true);
            }
        }

        RdvState::Connected => {
            return t(RdvState::Connected, HandshakeType::DONE, false, false);
        }
    }

    // Invalid transition.
    t(RdvState::Waving, REJ_ROGUE, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cookie_contest_vectors() {
        use RdvSide::*;
        let cases: &[(u32, u32, RdvSide)] = &[
            (1000, 500, Initiator),
            (500, 1000, Responder),
            (42, 42, Draw),
            (0, 0, Draw),
            (0, 1, Responder),
            (1, 0, Initiator),
            (0x8000_0001, 0x0000_0001, Responder),
            (0x0000_0001, 0x8000_0001, Initiator),
            (0xFFFF_FFFF, 0x8000_0000, Initiator),
            (0x8000_0000, 0xFFFF_FFFF, Responder),
            (0x7FFF_FFFF, 0x8000_0001, Responder),
            (0xFFFF_FFFF, 0xFFFF_FFFE, Initiator),
            (0xFFFF_FFFE, 0xFFFF_FFFF, Responder),
            // special cases
            (0xFFFF_0000, 0x0000_FFFF, Responder),
            (100, 101, Responder),
            (101, 100, Initiator),
        ];
        for &(agent, peer, want) in cases {
            assert_eq!(
                rdv_cookie_contest(agent, peer),
                want,
                "rdv_cookie_contest({agent:#x}, {peer:#x})"
            );
        }
    }

    #[test]
    fn cookie_contest_symmetry() {
        // If A->B is INITIATOR, then B->A is RESPONDER (TestRdvCookieContestSymmetry).
        let pairs: &[(u32, u32)] = &[
            (100, 200),
            (0x8000_0001, 0x0000_0001),
            (0xFFFF_FFFF, 1),
            (0x7FFF_FFFF, 0x8000_0001),
        ];
        for &(a, b) in pairs {
            let ab = rdv_cookie_contest(a, b);
            let ba = rdv_cookie_contest(b, a);
            assert_ne!(ab, RdvSide::Draw);
            assert_ne!(ba, RdvSide::Draw);
            assert_ne!(ab, ba, "asymmetric pair {a:#x} vs {b:#x}");
            if ab == RdvSide::Initiator {
                assert_eq!(ba, RdvSide::Responder);
            } else {
                assert_eq!(ba, RdvSide::Initiator);
            }
        }
    }

    fn tr(s: RdvState, c: HandshakeType, n: bool, h: bool) -> RdvTransition {
        RdvTransition {
            new_state: s,
            rsp_type: c,
            needs_ext: n,
            needs_hsrsp: h,
        }
    }

    #[test]
    fn switch_state_table() {
        use HandshakeType as Ht;
        use RdvSide::*;
        use RdvState::*;
        // (state, recv, side, has_ext, expected)
        let cases: &[(RdvState, HandshakeType, RdvSide, bool, RdvTransition)] = &[
            // WAVING
            (
                Waving,
                Ht::WAVEHAND,
                Initiator,
                false,
                tr(Attention, Ht::CONCLUSION, true, false),
            ),
            (
                Waving,
                Ht::WAVEHAND,
                Responder,
                false,
                tr(Attention, Ht::CONCLUSION, false, false),
            ),
            (
                Waving,
                Ht::CONCLUSION,
                Initiator,
                false,
                tr(Fine, Ht::CONCLUSION, true, false),
            ),
            (
                Waving,
                Ht::CONCLUSION,
                Responder,
                true,
                tr(Fine, Ht::CONCLUSION, true, true),
            ),
            // ATTENTION
            (
                Attention,
                Ht::WAVEHAND,
                Initiator,
                false,
                tr(Attention, Ht::CONCLUSION, true, false),
            ),
            (
                Attention,
                Ht::WAVEHAND,
                Responder,
                false,
                tr(Attention, Ht::CONCLUSION, false, false),
            ),
            (
                Attention,
                Ht::CONCLUSION,
                Initiator,
                true,
                tr(Connected, Ht::AGREEMENT, false, false),
            ),
            (
                Attention,
                Ht::CONCLUSION,
                Initiator,
                false,
                tr(Attention, Ht::CONCLUSION, true, false),
            ),
            (
                Attention,
                Ht::CONCLUSION,
                Responder,
                true,
                tr(Initiated, Ht::CONCLUSION, true, true),
            ),
            (
                Attention,
                Ht::CONCLUSION,
                Responder,
                false,
                tr(Attention, Ht::CONCLUSION, false, false),
            ),
            (
                Attention,
                Ht::AGREEMENT,
                Initiator,
                false,
                tr(Connected, Ht::DONE, false, false),
            ),
            (
                Attention,
                Ht::AGREEMENT,
                Responder,
                false,
                tr(Attention, Ht::CONCLUSION, true, true),
            ),
            // FINE
            (
                Fine,
                Ht::CONCLUSION,
                Initiator,
                true,
                tr(Connected, Ht::AGREEMENT, false, false),
            ),
            (
                Fine,
                Ht::CONCLUSION,
                Initiator,
                false,
                tr(Fine, Ht::CONCLUSION, true, false),
            ),
            (
                Fine,
                Ht::CONCLUSION,
                Responder,
                true,
                tr(Fine, Ht::CONCLUSION, true, true),
            ),
            (
                Fine,
                Ht::CONCLUSION,
                Responder,
                false,
                tr(Fine, Ht::CONCLUSION, true, true),
            ),
            (
                Fine,
                Ht::AGREEMENT,
                Initiator,
                false,
                tr(Connected, Ht::DONE, false, false),
            ),
            (
                Fine,
                Ht::AGREEMENT,
                Responder,
                false,
                tr(Connected, Ht::DONE, false, false),
            ),
            // INITIATED
            (
                Initiated,
                Ht::AGREEMENT,
                Responder,
                false,
                tr(Connected, Ht::DONE, false, false),
            ),
            (
                Initiated,
                Ht::CONCLUSION,
                Responder,
                true,
                tr(Initiated, Ht::CONCLUSION, true, true),
            ),
            // CONNECTED
            (
                Connected,
                Ht::WAVEHAND,
                Initiator,
                false,
                tr(Connected, Ht::DONE, false, false),
            ),
        ];
        for &(state, recv, side, ext, want) in cases {
            assert_eq!(
                rdv_switch_state(state, recv, side, ext),
                want,
                "rdv_switch_state({state:?}, {recv}, {side:?}, {ext})"
            );
        }
    }

    #[test]
    fn switch_state_invalid_transitions_reject() {
        use HandshakeType as Ht;
        use RdvSide::*;
        use RdvState::*;
        // TestRdvSwitchState_InvalidTransitions: these fall through to REJ_ROGUE.
        let cases: &[(RdvState, HandshakeType, RdvSide)] = &[
            (Waving, Ht::AGREEMENT, Initiator),
            (Fine, Ht::WAVEHAND, Initiator),
            (Initiated, Ht::WAVEHAND, Responder),
        ];
        for &(state, recv, side) in cases {
            let trans = rdv_switch_state(state, recv, side, false);
            assert!(
                trans.rsp_type.is_rejection(),
                "expected rejection for {state:?}+{recv}"
            );
            assert_eq!(trans.rsp_type, REJ_ROGUE);
        }
    }

    #[test]
    fn switch_state_draw_in_attention_rejects_rdv_cookie() {
        // TestRdvSwitchState_DrawInAttention.
        let trans = rdv_switch_state(
            RdvState::Attention,
            HandshakeType::CONCLUSION,
            RdvSide::Draw,
            false,
        );
        assert_eq!(trans.new_state, RdvState::Waving);
        assert_eq!(trans.rsp_type, REJ_RDV_COOKIE);
    }

    #[test]
    fn state_display() {
        assert_eq!(RdvState::Waving.to_string(), "WAVING");
        assert_eq!(RdvState::Attention.to_string(), "ATTENTION");
        assert_eq!(RdvState::Fine.to_string(), "FINE");
        assert_eq!(RdvState::Initiated.to_string(), "INITIATED");
        assert_eq!(RdvState::Connected.to_string(), "CONNECTED");
    }
}
