//! Metadata that rides with frames: timecode, captions, and payloads carried
//! without being interpreted.
//!
//! Metadata lives in the frame it describes. It needs no track of its own,
//! crosses fan-out by sharing that frame, and survives decoding and encoding,
//! which carry it from compressed frames to pictures and back. Parsers
//! extract only the kinds a pipeline asks for, and leave the bitstream
//! intact, so passthrough outputs keep the original SEI.

use bytes::Bytes;

use crate::timecode::Timecode;

/// A kind of frame metadata, with typed access through [`Metadata::get`].
pub trait MetaKind: Clone + Sized + 'static {
    /// This kind's value inside `meta`, if `meta` is this kind.
    fn get(meta: &Meta) -> Option<&Self>;
    /// Wraps a value.
    fn into_meta(self) -> Meta;
}

macro_rules! metadata {
    ($( $(#[$doc:meta])* $name:ident($ty:ty); )+) => {
        /// One item of frame metadata.
        #[derive(Clone, PartialEq, Debug)]
        #[non_exhaustive]
        pub enum Meta {
            $( $(#[$doc])* $name($ty), )+
        }

        $(
            impl MetaKind for $ty {
                fn get(meta: &Meta) -> Option<&Self> {
                    match meta {
                        Meta::$name(value) => Some(value),
                        #[allow(unreachable_patterns)]
                        _ => None,
                    }
                }

                fn into_meta(self) -> Meta {
                    Meta::$name(self)
                }
            }
        )+
    };
}

metadata! {
    /// SMPTE timecode: H.264 `pic_timing` and H.265 `time_code` SEI, and AV1
    /// timecode metadata OBUs.
    Timecode(Timecode);
    /// CEA-608/708 caption data, from SEI or AV1 ITU-T T.35 metadata.
    Captions(CaptionData);
    /// A payload carried verbatim, so outputs and encoders can write it back.
    Opaque(OpaqueMeta);
}

/// One frame's caption data: ATSC A/53 `cc_data` triplets.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CaptionData {
    /// The `cc_data` triplets.
    pub cc_data: Bytes,
}

/// Where an uninterpreted metadata payload came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Scheme {
    /// An H.264 or H.265 SEI message of this payload type.
    Sei {
        /// The SEI payload type.
        payload_type: u32,
    },
    /// An AV1 metadata OBU of this type.
    Av1 {
        /// The `metadata_type`.
        metadata_type: u32,
    },
}

/// An uninterpreted metadata payload.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OpaqueMeta {
    /// Its origin.
    pub scheme: Scheme,
    /// The payload, with emulation prevention removed.
    pub payload: Bytes,
}

/// The metadata of one frame. A frame without any allocates nothing.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Metadata(Vec<Meta>);

impl Metadata {
    /// The item of kind `M`.
    pub fn get<M: MetaKind>(&self) -> Option<&M> {
        self.0.iter().find_map(M::get)
    }

    /// Sets the item of kind `M`, replacing any previous one.
    pub fn insert<M: MetaKind>(&mut self, value: M) {
        match self.0.iter_mut().find(|meta| M::get(meta).is_some()) {
            Some(slot) => *slot = value.into_meta(),
            None => self.0.push(value.into_meta()),
        }
    }

    /// Appends `meta`, keeping others of its kind, as for several opaque
    /// payloads.
    pub fn push(&mut self, meta: Meta) {
        self.0.push(meta);
    }

    /// Every item, in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &Meta> {
        self.0.iter()
    }

    /// Whether there are no items.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The number of items.
    pub fn len(&self) -> usize {
        self.0.len()
    }
}
