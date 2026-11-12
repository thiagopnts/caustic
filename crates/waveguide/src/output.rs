//! What a runtime writes: outputs.

use std::future::Future;
use std::io;

use bytes::Bytes;

/// Where an output session's bytes go, such as an SRT connection or a file.
pub trait Output: Send + 'static {
    /// Writes `chunk`, whole transport packets when a TS mux makes them,
    /// waiting while the transport is busy. An error ends the session.
    fn write(&mut self, chunk: Bytes) -> impl Future<Output = io::Result<()>> + Send;

    /// Ends the output: writes out what it buffered, and closes it.
    fn close(self) -> impl Future<Output = io::Result<()>> + Send
    where
        Self: Sized,
    {
        async { Ok(()) }
    }
}
