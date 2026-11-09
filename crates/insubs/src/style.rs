//! Styling enumerations shared by the CEA-608 and CEA-708 models.
//!
//! Every enum here maps to a small fixed-width bit field in the caption
//! bitstream and in the binary [wire format](crate::CaptionFrame::serialize).
//! Conversions to and from that raw form go through the standard [`From`]
//! traits — `Enum::from(byte)` and `u8::from(value)` — derived with
//! [`num_enum`]. Reserved or unknown bit patterns decode to each enum's
//! documented default variant rather than failing.

use num_enum::{FromPrimitive, IntoPrimitive};

/// Size of the caption text pen.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum PenSize {
    /// Small pen.
    Small = 0,
    /// Standard pen. The default.
    #[default]
    Standard = 1,
    /// Large pen.
    Large = 2,
}

/// Font style for CEA-708 captions.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum FontTag {
    /// Undefined / decoder default font.
    #[default]
    Default = 0,
    /// Monospaced serif.
    MonoSerif = 1,
    /// Proportional serif.
    PropSerif = 2,
    /// Monospaced sans-serif.
    MonoSans = 3,
    /// Proportional sans-serif.
    PropSans = 4,
    /// Casual.
    Casual = 5,
    /// Cursive.
    Cursive = 6,
    /// Small caps.
    SmallCaps = 7,
}

/// Vertical text offset (subscript / superscript).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum PenOffset {
    /// Subscript.
    Subscript = 0,
    /// Normal baseline. The default.
    #[default]
    Normal = 1,
    /// Superscript.
    Superscript = 2,
}

/// Text edge rendering style.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum EdgeType {
    /// No edge. The default.
    #[default]
    None = 0,
    /// Raised edge.
    Raised = 1,
    /// Depressed edge.
    Depressed = 2,
    /// Uniform outline.
    Uniform = 3,
    /// Left drop shadow.
    LeftDropShadow = 4,
    /// Right drop shadow.
    RightDropShadow = 5,
}

/// Transparency of a color.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum Opacity {
    /// Fully opaque. The default.
    #[default]
    Solid = 0,
    /// Flashing.
    Flash = 1,
    /// Translucent.
    Translucent = 2,
    /// Fully transparent.
    Transparent = 3,
}

/// Window border rendering style.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum BorderType {
    /// No border. The default.
    #[default]
    None = 0,
    /// Raised border.
    Raised = 1,
    /// Depressed border.
    Depressed = 2,
    /// Uniform border.
    Uniform = 3,
    /// Left drop shadow.
    LeftDropShadow = 4,
    /// Right drop shadow.
    RightDropShadow = 5,
}

/// Direction text flows within a window.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum PrintDirection {
    /// Left to right. The default.
    #[default]
    LeftToRight = 0,
    /// Right to left.
    RightToLeft = 1,
    /// Top to bottom.
    TopToBottom = 2,
    /// Bottom to top.
    BottomToTop = 3,
}

/// Direction content scrolls within a window.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum ScrollDirection {
    /// Left to right.
    LeftToRight = 0,
    /// Right to left.
    RightToLeft = 1,
    /// Top to bottom.
    TopToBottom = 2,
    /// Bottom to top. The default for caption windows.
    #[default]
    BottomToTop = 3,
}

/// How a window appears on or leaves the screen.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum DisplayEffect {
    /// Snap (instant). The default.
    #[default]
    Snap = 0,
    /// Fade.
    Fade = 1,
    /// Wipe.
    Wipe = 2,
}

/// Text alignment within a window.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum Justification {
    /// Left aligned. The default.
    #[default]
    Left = 0,
    /// Right aligned.
    Right = 1,
    /// Centered.
    Center = 2,
    /// Fully justified.
    Full = 3,
}

/// The anchor point of a CEA-708 window, relative to which it is positioned.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, IntoPrimitive, FromPrimitive,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum AnchorId {
    /// Upper left. The default.
    #[default]
    UpperLeft = 0,
    /// Upper center.
    UpperCenter = 1,
    /// Upper right.
    UpperRight = 2,
    /// Middle left.
    MiddleLeft = 3,
    /// Middle center.
    MiddleCenter = 4,
    /// Middle right.
    MiddleRight = 5,
    /// Lower left.
    LowerLeft = 6,
    /// Lower center.
    LowerCenter = 7,
    /// Lower right.
    LowerRight = 8,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_known_values() {
        assert_eq!(PenSize::from(2), PenSize::Large);
        assert_eq!(u8::from(PenSize::Large), 2);
        assert_eq!(EdgeType::from(5), EdgeType::RightDropShadow);
        assert_eq!(AnchorId::from(8), AnchorId::LowerRight);
        assert_eq!(u8::from(FontTag::PropSans), 4);
    }

    #[test]
    fn reserved_values_fall_back_to_default() {
        assert_eq!(PenSize::from(3), PenSize::Standard);
        assert_eq!(EdgeType::from(7), EdgeType::None);
        assert_eq!(DisplayEffect::from(3), DisplayEffect::Snap);
        assert_eq!(AnchorId::from(15), AnchorId::UpperLeft);
    }

    #[test]
    fn defaults_match_spec_normals() {
        assert_eq!(PenSize::default(), PenSize::Standard);
        assert_eq!(PenOffset::default(), PenOffset::Normal);
        assert_eq!(Opacity::default(), Opacity::Solid);
        assert_eq!(EdgeType::default(), EdgeType::None);
    }
}
