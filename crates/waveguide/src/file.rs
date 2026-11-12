//! Files as inputs.

use std::io;
use std::path::{Path, PathBuf};

use bytes::{Bytes, BytesMut};
use tokio::fs::File;
use tokio::io::AsyncReadExt;

use crate::Input;

/// How much a read asks for.
const CHUNK: usize = 64 << 10;

/// A file, read to its end as fast as its session's chain takes it.
///
/// It opens on the first read, on its input's reactor.
#[derive(Debug)]
pub struct FileInput {
    path: PathBuf,
    file: Option<File>,
}

impl FileInput {
    /// The file at `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            file: None,
        }
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Input for FileInput {
    async fn read(&mut self) -> io::Result<Option<Bytes>> {
        let file = match &mut self.file {
            Some(file) => file,
            None => self.file.insert(File::open(&self.path).await?),
        };
        let mut chunk = BytesMut::with_capacity(CHUNK);
        let read = file.read_buf(&mut chunk).await?;
        Ok((read > 0).then(|| chunk.freeze()))
    }
}
