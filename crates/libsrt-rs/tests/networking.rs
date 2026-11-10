//! The same networking client is compiled against both SRT backends.

#![cfg(feature = "runtime")]

mod native {
    use libsrt_rs as transport;

    include!("support/network_contract.rs");
}

#[cfg(feature = "interop-tests")]
mod rust {
    use surto as transport;

    include!("support/network_contract.rs");
}
