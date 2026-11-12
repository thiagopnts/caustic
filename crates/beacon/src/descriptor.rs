//! Splice descriptors: the descriptor loop of a `splice_info_section`.
//!
//! The `segmentation_descriptor`, which ad and program signaling relies on,
//! is modelled field for field. Every other descriptor is kept verbatim as
//! [`SpliceDescriptor::Unknown`], so a section still round-trips.

use crate::bits::{BitReader, BitWriter};
use crate::{EncodeError, Error};

/// `splice_descriptor_tag` of the `segmentation_descriptor`.
pub(crate) const SEGMENTATION_TAG: u8 = 0x02;
/// `CUEI`, the identifier that SCTE-35's own descriptors start with.
pub(crate) const CUEI: u32 = 0x4355_4549;

/// Builds [`SegmentationType`], its `raw` and `name` accessors, and the
/// conversion from `u8`, from one table of `(variant, value, name)` rows. The
/// first row is the default.
macro_rules! segmentation_types {
    (
        $dvar:ident = $dval:literal => $dname:literal,
        $( $variant:ident = $value:literal => $name:literal ),* $(,)?
    ) => {
        /// `segmentation_type_id` (ANSI/SCTE 35, Table 23).
        ///
        /// Values outside the table are kept as [`SegmentationType::Other`].
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        #[non_exhaustive]
        pub enum SegmentationType {
            #[doc = concat!($dname, " (`", stringify!($dval), "`).")]
            #[default]
            $dvar,
            $(
                #[doc = concat!($name, " (`", stringify!($value), "`).")]
                $variant,
            )*
            /// Any other `segmentation_type_id`.
            Other(u8),
        }

        impl SegmentationType {
            /// The `segmentation_type_id`.
            pub const fn raw(self) -> u8 {
                match self {
                    Self::$dvar => $dval,
                    $( Self::$variant => $value, )*
                    Self::Other(value) => value,
                }
            }

            /// The type's name in the standard, or `"Unknown"` for
            /// [`Other`](SegmentationType::Other).
            pub const fn name(self) -> &'static str {
                match self {
                    Self::$dvar => $dname,
                    $( Self::$variant => $name, )*
                    Self::Other(_) => "Unknown",
                }
            }
        }

        impl From<u8> for SegmentationType {
            fn from(value: u8) -> Self {
                match value {
                    $dval => Self::$dvar,
                    $( $value => Self::$variant, )*
                    other => Self::Other(other),
                }
            }
        }
    };
}

segmentation_types! {
    NotIndicated = 0x00 => "Not Indicated",
    ContentIdentification = 0x01 => "Content Identification",
    ProgramStart = 0x10 => "Program Start",
    ProgramEnd = 0x11 => "Program End",
    ProgramEarlyTermination = 0x12 => "Program Early Termination",
    ProgramBreakaway = 0x13 => "Program Breakaway",
    ProgramResumption = 0x14 => "Program Resumption",
    ProgramRunoverPlanned = 0x15 => "Program Runover Planned",
    ProgramRunoverUnplanned = 0x16 => "Program Runover Unplanned",
    ProgramOverlapStart = 0x17 => "Program Overlap Start",
    ProgramBlackoutOverride = 0x18 => "Program Blackout Override",
    ProgramStartInProgress = 0x19 => "Program Start - In Progress",
    ChapterStart = 0x20 => "Chapter Start",
    ChapterEnd = 0x21 => "Chapter End",
    BreakStart = 0x22 => "Break Start",
    BreakEnd = 0x23 => "Break End",
    OpeningCreditStart = 0x24 => "Opening Credit Start",
    OpeningCreditEnd = 0x25 => "Opening Credit End",
    ClosingCreditStart = 0x26 => "Closing Credit Start",
    ClosingCreditEnd = 0x27 => "Closing Credit End",
    ProviderAdStart = 0x30 => "Provider Advertisement Start",
    ProviderAdEnd = 0x31 => "Provider Advertisement End",
    DistributorAdStart = 0x32 => "Distributor Advertisement Start",
    DistributorAdEnd = 0x33 => "Distributor Advertisement End",
    ProviderPlacementOpportunityStart = 0x34 => "Provider Placement Opportunity Start",
    ProviderPlacementOpportunityEnd = 0x35 => "Provider Placement Opportunity End",
    DistributorPlacementOpportunityStart = 0x36 => "Distributor Placement Opportunity Start",
    DistributorPlacementOpportunityEnd = 0x37 => "Distributor Placement Opportunity End",
    ProviderOverlayPlacementOpportunityStart = 0x38 => "Provider Overlay Placement Opportunity Start",
    ProviderOverlayPlacementOpportunityEnd = 0x39 => "Provider Overlay Placement Opportunity End",
    DistributorOverlayPlacementOpportunityStart = 0x3A => "Distributor Overlay Placement Opportunity Start",
    DistributorOverlayPlacementOpportunityEnd = 0x3B => "Distributor Overlay Placement Opportunity End",
    ProviderPromoStart = 0x3C => "Provider Promo Start",
    ProviderPromoEnd = 0x3D => "Provider Promo End",
    DistributorPromoStart = 0x3E => "Distributor Promo Start",
    DistributorPromoEnd = 0x3F => "Distributor Promo End",
    UnscheduledEventStart = 0x40 => "Unscheduled Event Start",
    UnscheduledEventEnd = 0x41 => "Unscheduled Event End",
    AlternateContentOpportunityStart = 0x42 => "Alternate Content Opportunity Start",
    AlternateContentOpportunityEnd = 0x43 => "Alternate Content Opportunity End",
    ProviderAdBlockStart = 0x44 => "Provider Ad Block Start",
    ProviderAdBlockEnd = 0x45 => "Provider Ad Block End",
    DistributorAdBlockStart = 0x46 => "Distributor Ad Block Start",
    DistributorAdBlockEnd = 0x47 => "Distributor Ad Block End",
    NetworkStart = 0x50 => "Network Start",
    NetworkEnd = 0x51 => "Network End",
}

impl SegmentationType {
    /// Whether descriptors of this type may carry `sub_segment_num` and
    /// `sub_segments_expected`: the advertisement, placement opportunity,
    /// overlay, and ad block starts.
    pub const fn has_sub_segments(self) -> bool {
        matches!(
            self.raw(),
            0x30 | 0x32 | 0x34 | 0x36 | 0x38 | 0x3A | 0x44 | 0x46
        )
    }
}

impl From<SegmentationType> for u8 {
    fn from(segmentation_type: SegmentationType) -> u8 {
        segmentation_type.raw()
    }
}

impl std::fmt::Display for SegmentationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A descriptor in the loop of a
/// [`SpliceInfoSection`](crate::SpliceInfoSection).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SpliceDescriptor {
    /// `segmentation_descriptor()` (tag `0x02`, identifier `CUEI`).
    Segmentation(SegmentationDescriptor),
    /// Any other descriptor, or a segmentation descriptor that does not
    /// parse, kept as its raw body so it re-encodes unchanged.
    Unknown {
        /// The `splice_descriptor_tag`.
        tag: u8,
        /// The body after the tag and length, identifier included; at most
        /// 255 bytes.
        data: Vec<u8>,
    },
}

impl SpliceDescriptor {
    /// The `splice_descriptor_tag`.
    pub const fn tag(&self) -> u8 {
        match self {
            Self::Segmentation(_) => SEGMENTATION_TAG,
            Self::Unknown { tag, .. } => *tag,
        }
    }

    /// The whole descriptor: tag, `descriptor_length`, and body.
    pub(crate) fn encode(&self, w: &mut BitWriter) -> Result<(), EncodeError> {
        let (tag, body) = match self {
            Self::Segmentation(segmentation) => {
                (SEGMENTATION_TAG, segmentation.encode()?)
            }
            Self::Unknown { tag, data } => (*tag, data.clone()),
        };
        w.write(8, u64::from(tag));
        w.write_len("descriptor_length", 8, body.len())?;
        w.write_bytes(&body);
        Ok(())
    }
}

/// `segmentation_descriptor()`: what a segment of the program is.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentationDescriptor {
    /// `segmentation_event_id`.
    pub event_id: u32,
    /// The segmentation, or `None` when this descriptor cancels event
    /// `event_id` (`segmentation_event_cancel_indicator`).
    pub segmentation: Option<Segmentation>,
}

/// What a segmentation descriptor that is not a cancellation describes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Segmentation {
    /// `segmentation_type_id`.
    pub type_id: SegmentationType,
    /// `segment_num`.
    pub segment_num: u8,
    /// `segments_expected`.
    pub segments_expected: u8,
    /// `sub_segment_num` and `sub_segments_expected`, which only the types
    /// listed by [`SegmentationType::has_sub_segments`] carry.
    pub sub_segment: Option<SubSegment>,
    /// `segmentation_duration`, in 90 kHz ticks (40 bits).
    pub duration: Option<u64>,
    /// `segmentation_upid`.
    pub upid: Upid,
    /// The delivery restrictions, or `None` when delivery is not restricted
    /// (`delivery_not_restricted_flag`).
    pub delivery_restrictions: Option<DeliveryRestrictions>,
    /// The components segmented, as `(component_tag, pts_offset)` with
    /// 33-bit offsets in 90 kHz ticks, or `None` for the whole program
    /// (`program_segmentation_flag`).
    pub components: Option<Vec<(u8, u64)>>,
}

/// `sub_segment_num` and `sub_segments_expected`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubSegment {
    /// `sub_segment_num`.
    pub num: u8,
    /// `sub_segments_expected`.
    pub expected: u8,
}

/// `segmentation_upid()`: the content or event identifier, kept as its raw
/// bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Upid {
    /// `segmentation_upid_type` (ANSI/SCTE 35, Table 22): `0x00` for none,
    /// `0x08` for an AiringID, `0x0C` for an MPU, `0x0F` for a URI, and so
    /// on.
    pub upid_type: u8,
    /// The identifier; at most 255 bytes.
    pub value: Vec<u8>,
}

/// The delivery restrictions of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeliveryRestrictions {
    /// `web_delivery_allowed_flag`.
    pub web_delivery_allowed: bool,
    /// `no_regional_blackout_flag`.
    pub no_regional_blackout: bool,
    /// `archive_allowed_flag`.
    pub archive_allowed: bool,
    /// `device_restrictions` (2 bits): restrict group 0, 1, or 2, or 3 for
    /// none.
    pub device_restrictions: u8,
}

impl SegmentationDescriptor {
    /// Decodes a segmentation descriptor from its body, which starts with
    /// the `CUEI` identifier the caller has checked.
    fn decode(body: &[u8]) -> Result<Self, Error> {
        let mut r = BitReader::new(body);
        r.skip(32)?; // identifier
        let event_id = r.read(32)? as u32;
        let cancel = r.read_bit()?;
        r.skip(7)?; // segmentation_event_id_compliance_indicator, reserved
        if cancel {
            return Ok(Self {
                event_id,
                segmentation: None,
            });
        }

        let program = r.read_bit()?;
        let has_duration = r.read_bit()?;
        let delivery_restrictions = if r.read_bit()? {
            r.skip(5)?;
            None
        } else {
            Some(DeliveryRestrictions {
                web_delivery_allowed: r.read_bit()?,
                no_regional_blackout: r.read_bit()?,
                archive_allowed: r.read_bit()?,
                device_restrictions: r.read(2)? as u8,
            })
        };
        let components = if program {
            None
        } else {
            let count = r.read(8)?;
            let components = (0..count).map(|_| {
                let tag = r.read(8)? as u8;
                r.skip(7)?;
                Ok((tag, r.read(33)?))
            });
            Some(components.collect::<Result<_, Error>>()?)
        };
        let duration = if has_duration {
            Some(r.read(40)?)
        } else {
            None
        };
        let upid_type = r.read(8)? as u8;
        let upid_len = r.read(8)? as usize;
        let upid = Upid {
            upid_type,
            value: r.bytes(upid_len)?.to_vec(),
        };
        let type_id = SegmentationType::from(r.read(8)? as u8);
        let segment_num = r.read(8)? as u8;
        let segments_expected = r.read(8)? as u8;
        // Encoders that predate sub-segments leave them out even for these
        // types, so they are read only when the descriptor has room.
        let sub_segment = if type_id.has_sub_segments() && r.remaining_bits() >= 16 {
            Some(SubSegment {
                num: r.read(8)? as u8,
                expected: r.read(8)? as u8,
            })
        } else {
            None
        };
        if r.remaining_bits() > 0 {
            log::debug!(
                "segmentation descriptor {event_id}: ignoring {} trailing bytes",
                r.remaining_bits() / 8
            );
        }

        Ok(Self {
            event_id,
            segmentation: Some(Segmentation {
                type_id,
                segment_num,
                segments_expected,
                sub_segment,
                duration,
                upid,
                delivery_restrictions,
                components,
            }),
        })
    }

    /// The descriptor body, from the `CUEI` identifier on.
    fn encode(&self) -> Result<Vec<u8>, EncodeError> {
        let mut w = BitWriter::with_capacity(32);
        w.write(32, u64::from(CUEI));
        w.write(32, u64::from(self.event_id));
        w.write_bit(self.segmentation.is_none()); // segmentation_event_cancel_indicator
        w.write_bit(true); // segmentation_event_id_compliance_indicator
        w.write(6, 0x3F);
        let Some(segmentation) = &self.segmentation else {
            return Ok(w.into_bytes());
        };

        w.write_bit(segmentation.components.is_none()); // program_segmentation_flag
        w.write_bit(segmentation.duration.is_some()); // segmentation_duration_flag
        match &segmentation.delivery_restrictions {
            None => {
                w.write_bit(true); // delivery_not_restricted_flag
                w.write(5, 0x1F);
            }
            Some(restrictions) => {
                w.write_bit(false);
                w.write_bit(restrictions.web_delivery_allowed);
                w.write_bit(restrictions.no_regional_blackout);
                w.write_bit(restrictions.archive_allowed);
                w.write_field(
                    "device_restrictions",
                    2,
                    u64::from(restrictions.device_restrictions),
                )?;
            }
        }
        if let Some(components) = &segmentation.components {
            w.write_len("component_count", 8, components.len())?;
            for &(tag, pts_offset) in components {
                w.write(8, u64::from(tag));
                w.write(7, 0x7F);
                w.write_field("pts_offset", 33, pts_offset)?;
            }
        }
        if let Some(duration) = segmentation.duration {
            w.write_field("segmentation_duration", 40, duration)?;
        }
        w.write(8, u64::from(segmentation.upid.upid_type));
        w.write_len("segmentation_upid_length", 8, segmentation.upid.value.len())?;
        w.write_bytes(&segmentation.upid.value);
        w.write(8, u64::from(segmentation.type_id.raw()));
        w.write(8, u64::from(segmentation.segment_num));
        w.write(8, u64::from(segmentation.segments_expected));
        if let Some(sub_segment) = segmentation.sub_segment {
            if !segmentation.type_id.has_sub_segments() {
                return Err(EncodeError::SubSegment(segmentation.type_id));
            }
            w.write(8, u64::from(sub_segment.num));
            w.write(8, u64::from(sub_segment.expected));
        }
        Ok(w.into_bytes())
    }
}

/// Decodes a descriptor loop. Each entry is a tag, a length, and a body. A
/// `CUEI` segmentation descriptor is parsed, and anything else, or one that
/// fails to parse, is kept raw. A length that runs past the loop ends it, as
/// a receiver tolerates a malformed tail.
pub(crate) fn decode_loop(data: &[u8]) -> Vec<SpliceDescriptor> {
    let mut descriptors = Vec::new();
    let mut rest = data;
    while let [tag, length, tail @ ..] = rest {
        let Some((body, next)) = tail.split_at_checked(usize::from(*length)) else {
            log::debug!("SCTE-35 descriptor 0x{tag:02X} runs past its loop");
            break;
        };
        let tag = *tag;
        let parsed = match body {
            [a, b, c, d, ..]
                if tag == SEGMENTATION_TAG
                    && u32::from_be_bytes([*a, *b, *c, *d]) == CUEI =>
            {
                SegmentationDescriptor::decode(body).ok()
            }
            _ => None,
        };
        descriptors.push(match parsed {
            Some(segmentation) => SpliceDescriptor::Segmentation(segmentation),
            None => {
                log::debug!("SCTE-35 descriptor 0x{tag:02X} kept verbatim");
                SpliceDescriptor::Unknown {
                    tag,
                    data: body.to_vec(),
                }
            }
        });
        rest = next;
    }
    descriptors
}
