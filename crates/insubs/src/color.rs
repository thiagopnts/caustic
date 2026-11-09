//! The [`Color`] type used throughout caption styling.

use core::fmt;

/// An 8-bit-per-channel RGB color.
///
/// CEA-608 draws from a small fixed palette and CEA-708 quantizes each channel
/// to two bits, but both are represented here as full 24-bit RGB so the rest of
/// the API can treat color uniformly. This is also exactly how colors are laid
/// out in the binary [wire format](crate::CaptionFrame::serialize).
///
/// ```
/// use insubs::Color;
///
/// assert_eq!(Color::RED, Color::rgb(0xff, 0x00, 0x00));
/// assert_eq!(Color::RED.to_hex(), "ff0000");
/// assert_eq!(Color::from_hex("#ff0000"), Some(Color::RED));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Color {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
}

impl Color {
    /// Black, `#000000`. This is also [`Color::default`].
    pub const BLACK: Color = Color::rgb(0x00, 0x00, 0x00);
    /// White, `#ffffff`.
    pub const WHITE: Color = Color::rgb(0xff, 0xff, 0xff);
    /// Red, `#ff0000`.
    pub const RED: Color = Color::rgb(0xff, 0x00, 0x00);
    /// Green, `#00ff00`.
    pub const GREEN: Color = Color::rgb(0x00, 0xff, 0x00);
    /// Blue, `#0000ff`.
    pub const BLUE: Color = Color::rgb(0x00, 0x00, 0xff);
    /// Cyan, `#00ffff`.
    pub const CYAN: Color = Color::rgb(0x00, 0xff, 0xff);
    /// Yellow, `#ffff00`.
    pub const YELLOW: Color = Color::rgb(0xff, 0xff, 0x00);
    /// Magenta, `#ff00ff`.
    pub const MAGENTA: Color = Color::rgb(0xff, 0x00, 0xff);

    /// Creates a color from its red, green, and blue channels.
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Color { r, g, b }
    }

    /// Returns the lowercase six-digit hex form *without* a leading `#`, e.g.
    /// `"ff0000"`.
    ///
    /// Use the [`Display`](fmt::Display) implementation if you want a leading
    /// `#`.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!("{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    /// Parses a six-digit hex string, with or without a leading `#`, into a
    /// color. Returns `None` if the input is not exactly six hex digits.
    ///
    /// ```
    /// # use insubs::Color;
    /// assert_eq!(Color::from_hex("aabbcc"), Some(Color::rgb(0xaa, 0xbb, 0xcc)));
    /// assert_eq!(Color::from_hex("#AABBCC"), Some(Color::rgb(0xaa, 0xbb, 0xcc)));
    /// assert_eq!(Color::from_hex("xyz"), None);
    /// ```
    #[must_use]
    pub fn from_hex(s: &str) -> Option<Self> {
        let s = s.strip_prefix('#').unwrap_or(s);
        if s.len() != 6 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        let v = u32::from_str_radix(s, 16).ok()?;
        Some(Color::rgb((v >> 16) as u8, (v >> 8) as u8, v as u8))
    }
}

impl fmt::Display for Color {
    /// Formats as `#rrggbb` with lowercase hex digits.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }
}
