//! Files as inputs and outputs.

use std::io;
use std::path::{Path, PathBuf};

use bytes::{Bytes, BytesMut};
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufWriter};

use crate::{Input, Output};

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

/// A file written from the start, as fast as the disk takes it.
///
/// It is created, or truncated, on the first write, so an output that never
/// writes leaves no file behind.
#[derive(Debug)]
pub struct FileOutput {
    path: PathBuf,
    file: Option<BufWriter<File>>,
}

impl FileOutput {
    /// The file at `path`.
    pub fn create(path: impl Into<PathBuf>) -> Self {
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

impl Output for FileOutput {
    async fn write(&mut self, chunk: Bytes) -> io::Result<()> {
        let file = match &mut self.file {
            Some(file) => file,
            None => {
                let file = File::create(&self.path).await?;
                self.file.insert(BufWriter::with_capacity(CHUNK, file))
            }
        };
        file.write_all(&chunk).await
    }

    async fn close(self) -> io::Result<()> {
        match self.file {
            Some(mut file) => file.flush().await,
            None => Ok(()),
        }
    }
}
