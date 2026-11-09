//! SRT payload encryption and decryption.
//!
//! SRT supports two cipher modes:
//!
//! - **AES-CTR** (default): a stream cipher with no authentication.
//! - **AES-GCM**: authenticated encryption with the packet header as
//!   associated data.
//!
//! Both derive a Key Encryption Key (KEK) from the passphrase via
//! PBKDF2-HMAC-SHA1 and exchange the Stream Encryption Key(s) (SEKs) wrapped
//! with RFC 3394 AES Key Wrap. A [`Context`] owns the SEKs and salt
//! for one connection; it is accessed through `&mut self` for state changes
//! and `&self` for per-packet crypto, so no internal locking is needed.

mod keywrap;

pub use keywrap::{key_unwrap, key_wrap};

use aes::cipher::{KeyIvInit, StreamCipher, generic_array::GenericArray};
use aes_gcm::AesGcm;
use aes_gcm::aead::{Aead, KeyInit as AeadKeyInit, Payload, consts::U12};

use crate::packet::{CifKeyMaterial, PacketEncryption};

type Aes128Gcm = AesGcm<aes::Aes128, U12>;
type Aes192Gcm = AesGcm<aes::Aes192, U12>;
type Aes256Gcm = AesGcm<aes::Aes256, U12>;

type Aes128Ctr = ctr::Ctr128BE<aes::Aes128>;
type Aes192Ctr = ctr::Ctr128BE<aes::Aes192>;
type Aes256Ctr = ctr::Ctr128BE<aes::Aes256>;

/// GCM authentication-tag size, in bytes.
pub const GCM_TAG_SIZE: usize = 16;
/// GCM nonce size, in bytes (96 bits).
pub const GCM_NONCE_SIZE: usize = 12;

/// SRT cipher mode (`HCRYPT_CIPHER_*`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
#[non_exhaustive]
pub enum CipherMode {
    /// AES-CTR (default, legacy).
    Ctr = 2,
    /// AES-GCM (authenticated encryption).
    Gcm = 4,
}

impl CipherMode {
    /// The GCM authentication code, used in the key-material `authentication`
    /// field (0 for CTR, 1 for GCM).
    pub const fn authentication(self) -> u8 {
        match self {
            CipherMode::Ctr => 0,
            CipherMode::Gcm => 1,
        }
    }
}

/// Errors produced by the crypto layer.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The encryption key slot was invalid (e.g. `None`).
    #[error("crypto: invalid encryption key type")]
    InvalidKey,
    /// The passphrase did not unwrap the key material.
    #[error("crypto: invalid passphrase")]
    InvalidPassphrase,
    /// GCM authentication failed during decryption.
    #[error("crypto: GCM authentication failed")]
    AuthFailed,
    /// The configured key size was not 16, 24 or 32 bytes.
    #[error("crypto: invalid key size {0}, must be 16, 24, or 32")]
    InvalidKeySize(usize),
    /// Key-wrap plaintext was empty or not a multiple of 8 bytes.
    #[error("keywrap: plaintext must be a non-empty multiple of 8 bytes")]
    WrapPlaintext,
    /// Key-unwrap ciphertext was not a multiple of 8 bytes (≥ 16).
    #[error("keywrap: ciphertext must be a multiple of 8 bytes")]
    UnwrapCiphertext,
    /// Key-unwrap integrity check failed.
    #[error("keywrap: integrity check failed")]
    UnwrapFailed,
    /// An unwrapped key had an unexpected length.
    #[error("crypto: unwrapped key wrong length ({got}, want {want})")]
    UnwrappedKeyWrongLength {
        /// Actual length.
        got: usize,
        /// Expected length.
        want: usize,
    },
    /// The system random source failed.
    #[error("crypto: random source failure")]
    Random,
}

/// Per-connection SRT encryption state: the cipher mode, salt, and even/odd
/// Stream Encryption Keys.
#[derive(Clone)]
pub struct Context {
    mode: CipherMode,
    key_length: usize,
    salt: [u8; 16],
    even_sek: Option<Vec<u8>>,
    odd_sek: Option<Vec<u8>>,
    /// GCM 1.5.3 backward-compat nonce derivation (salt[4..16] instead of
    /// salt[0..12]); enabled for peers with version in `[1.5.3, 1.5.4)`.
    use_gcm_153: bool,
}

impl Context {
    /// Creates a CTR-mode context with the given key length (16/24/32 bytes),
    /// a random salt, and freshly generated even and odd SEKs.
    pub fn new(key_length: usize) -> Result<Context, Error> {
        Context::new_with_mode(key_length, CipherMode::Ctr)
    }

    /// Like [`Context::new`] but with an explicit cipher mode.
    pub fn new_with_mode(key_length: usize, mode: CipherMode) -> Result<Context, Error> {
        if !matches!(key_length, 16 | 24 | 32) {
            return Err(Error::InvalidKeySize(key_length));
        }
        let mut ctx = Context {
            mode,
            key_length,
            salt: [0u8; 16],
            even_sek: None,
            odd_sek: None,
            use_gcm_153: false,
        };
        fill_random(&mut ctx.salt)?;
        ctx.generate_sek(PacketEncryption::Even)?;
        ctx.generate_sek(PacketEncryption::Odd)?;
        Ok(ctx)
    }

    /// Returns the cipher mode.
    pub fn mode(&self) -> CipherMode {
        self.mode
    }

    /// Changes the cipher mode (e.g. after learning it from a peer's KMREQ).
    pub fn set_mode(&mut self, mode: CipherMode) {
        self.mode = mode;
    }

    /// Enables or disables GCM 1.5.3 backward-compatible nonce derivation.
    pub fn set_gcm_153(&mut self, enabled: bool) {
        self.use_gcm_153 = enabled;
    }

    /// Returns the current salt.
    pub fn salt(&self) -> [u8; 16] {
        self.salt
    }

    /// Returns the configured key length, in bytes.
    pub fn key_length(&self) -> usize {
        self.key_length
    }

    /// Generates a fresh random SEK for the given slot.
    pub fn generate_sek(&mut self, key: PacketEncryption) -> Result<(), Error> {
        let mut sek = vec![0u8; self.key_length];
        fill_random(&mut sek)?;
        match key {
            PacketEncryption::Even => self.even_sek = Some(sek),
            PacketEncryption::Odd => self.odd_sek = Some(sek),
            _ => return Err(Error::InvalidKey),
        }
        Ok(())
    }

    /// Zeroes and removes the SEK for the given slot (used after a key switch).
    pub fn clear_sek(&mut self, key: PacketEncryption) {
        let slot = match key {
            PacketEncryption::Even => &mut self.even_sek,
            PacketEncryption::Odd => &mut self.odd_sek,
            _ => return,
        };
        if let Some(sek) = slot {
            sek.fill(0);
        }
        *slot = None;
    }

    fn sek(&self, key: PacketEncryption) -> Option<&[u8]> {
        match key {
            PacketEncryption::Even => self.even_sek.as_deref(),
            PacketEncryption::Odd => self.odd_sek.as_deref(),
            _ => None,
        }
    }

    /// Encrypts `data` with the given key slot and sequence number.
    ///
    /// For CTR the result is the same length as `data`; for GCM it is
    /// [`GCM_TAG_SIZE`] bytes longer and `header` (the 16-byte marshalled data
    /// header) is authenticated as associated data.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(sequence = seq_no, bytes = data.len())
        )
    )]
    pub fn encrypt_payload(
        &self,
        data: &[u8],
        header: &[u8],
        key: PacketEncryption,
        seq_no: u32,
    ) -> Result<Vec<u8>, Error> {
        let sek = self.sek(key).ok_or(Error::InvalidKey)?;
        match self.mode {
            CipherMode::Ctr => {
                let mut out = data.to_vec();
                ctr_apply(sek, &ctr_iv(&self.salt, seq_no), &mut out);
                Ok(out)
            }
            CipherMode::Gcm => {
                let nonce = gcm_nonce(&self.salt, seq_no, self.use_gcm_153);
                let aad = aad(header);
                gcm_seal(sek, &nonce, aad, data)
            }
        }
    }

    /// Decrypts `data` with the given key slot and sequence number.
    ///
    /// For GCM, `data` must include the trailing [`GCM_TAG_SIZE`]-byte tag, and
    /// [`Error::AuthFailed`] is returned if verification fails.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(sequence = seq_no, bytes = data.len())
        )
    )]
    pub fn decrypt_payload(
        &self,
        data: &[u8],
        header: &[u8],
        key: PacketEncryption,
        seq_no: u32,
    ) -> Result<Vec<u8>, Error> {
        let sek = self.sek(key).ok_or(Error::InvalidKey)?;
        match self.mode {
            CipherMode::Ctr => {
                let mut out = data.to_vec();
                ctr_apply(sek, &ctr_iv(&self.salt, seq_no), &mut out);
                Ok(out)
            }
            CipherMode::Gcm => {
                if data.len() < GCM_TAG_SIZE {
                    return Err(Error::AuthFailed);
                }
                let nonce = gcm_nonce(&self.salt, seq_no, self.use_gcm_153);
                let aad = aad(header);
                gcm_open(sek, &nonce, aad, data)
            }
        }
    }

    /// Populates `km` with the wrapped SEK(s) for the given key slot.
    pub fn marshal_km(
        &self,
        km: &mut CifKeyMaterial,
        passphrase: &str,
        key: PacketEncryption,
    ) -> Result<(), Error> {
        if key == PacketEncryption::None {
            return Err(Error::InvalidKey);
        }

        km.s = 0;
        km.version = 1;
        km.packet_type = 2;
        km.sign = 0x2029;
        km.key_based_encryption = key;
        km.key_encryption_key_index = 0;
        km.stream_encapsulation = 2;
        km.salt_len = 16;
        km.key_len = self.key_length as u16;
        km.cipher = self.mode as u8;
        km.authentication = self.mode.authentication();
        km.salt = bytes::Bytes::copy_from_slice(&self.salt);

        // Build the plaintext: one or two keys.
        let mut plaintext = Vec::with_capacity(2 * self.key_length);
        match key {
            PacketEncryption::Even => {
                plaintext.extend_from_slice(self.req_sek(PacketEncryption::Even)?)
            }
            PacketEncryption::Odd => {
                plaintext.extend_from_slice(self.req_sek(PacketEncryption::Odd)?)
            }
            PacketEncryption::Both => {
                plaintext.extend_from_slice(self.req_sek(PacketEncryption::Even)?);
                plaintext.extend_from_slice(self.req_sek(PacketEncryption::Odd)?);
            }
            PacketEncryption::None => return Err(Error::InvalidKey),
        }

        let kek = calculate_kek(passphrase, &self.salt, self.key_length);
        km.wrap = bytes::Bytes::from(key_wrap(&kek, &plaintext)?);
        Ok(())
    }

    /// Unwraps the SEK(s) from `km` using `passphrase`, adopting its salt and
    /// cipher mode.
    pub fn unmarshal_km(
        &mut self,
        km: &CifKeyMaterial,
        passphrase: &str,
    ) -> Result<(), Error> {
        if km.key_based_encryption == PacketEncryption::None {
            return Err(Error::InvalidKey);
        }

        // Derive and validate all key material before committing it. A forged KMREQ
        // or wrong passphrase must not change the keys used for in-flight packets.
        let candidate_salt: Option<[u8; 16]> = if km.salt.len() == 16 {
            Some(km.salt[..].try_into().unwrap())
        } else {
            None
        };
        let candidate_mode = if km.cipher == CipherMode::Gcm as u8 {
            CipherMode::Gcm
        } else {
            CipherMode::Ctr
        };

        let salt_for_kek = candidate_salt.unwrap_or(self.salt);
        let kek = calculate_kek(passphrase, &salt_for_kek, self.key_length);
        let plaintext =
            key_unwrap(&kek, &km.wrap).map_err(|_| Error::InvalidPassphrase)?;

        let n = if km.key_based_encryption == PacketEncryption::Both {
            2
        } else {
            1
        };
        let expected = n * self.key_length;
        if plaintext.len() != expected {
            return Err(Error::UnwrappedKeyWrongLength {
                got: plaintext.len(),
                want: expected,
            });
        }

        // All fallible steps passed — commit.
        if let Some(s) = candidate_salt {
            self.salt = s;
        }
        self.mode = candidate_mode;
        match km.key_based_encryption {
            PacketEncryption::Even => self.even_sek = Some(plaintext),
            PacketEncryption::Odd => self.odd_sek = Some(plaintext),
            PacketEncryption::Both => {
                self.even_sek = Some(plaintext[..self.key_length].to_vec());
                self.odd_sek = Some(plaintext[self.key_length..].to_vec());
            }
            PacketEncryption::None => unreachable!(),
        }
        Ok(())
    }

    fn req_sek(&self, key: PacketEncryption) -> Result<&[u8], Error> {
        self.sek(key).ok_or(Error::InvalidKey)
    }
}

// ---- CTR ------------------------------------------------------------------

/// Builds the 16-byte AES-CTR IV per SRT §6.1.2:
/// `CTR[0..10] = salt[0..10]`, `CTR[10..14] = salt[10..14] XOR seq`, rest 0.
fn ctr_iv(salt: &[u8; 16], seq_no: u32) -> [u8; 16] {
    let mut ctr = [0u8; 16];
    ctr[10..14].copy_from_slice(&seq_no.to_be_bytes());
    for i in 0..14 {
        ctr[i] ^= salt[i];
    }
    ctr
}

fn ctr_apply(sek: &[u8], iv: &[u8; 16], data: &mut [u8]) {
    let iv = GenericArray::from_slice(iv);
    match sek.len() {
        16 => Aes128Ctr::new(GenericArray::from_slice(sek), iv).apply_keystream(data),
        24 => Aes192Ctr::new(GenericArray::from_slice(sek), iv).apply_keystream(data),
        32 => Aes256Ctr::new(GenericArray::from_slice(sek), iv).apply_keystream(data),
        _ => unreachable!("validated key length"),
    }
}

// ---- GCM ------------------------------------------------------------------

/// Builds the 96-bit GCM nonce from the salt and sequence number.
///
/// `v1.5.4+`: `nonce[8..12] = seq`, XORed with `salt[0..12]`.
/// `v1.5.3`: build a 16-byte CTR-style IV (`seq` at offset 12, XOR full salt),
/// then take bytes `[4..16]`.
fn gcm_nonce(salt: &[u8; 16], seq_no: u32, legacy: bool) -> [u8; GCM_NONCE_SIZE] {
    let mut nonce = [0u8; GCM_NONCE_SIZE];
    if legacy {
        let mut iv = [0u8; 16];
        iv[12..16].copy_from_slice(&seq_no.to_be_bytes());
        for i in 0..16 {
            iv[i] ^= salt[i];
        }
        nonce.copy_from_slice(&iv[4..16]);
    } else {
        nonce[8..12].copy_from_slice(&seq_no.to_be_bytes());
        for i in 0..GCM_NONCE_SIZE {
            nonce[i] ^= salt[i];
        }
    }
    nonce
}

fn aad(header: &[u8]) -> &[u8] {
    if header.len() >= 16 {
        &header[..16]
    } else {
        &[]
    }
}

fn gcm_seal(
    sek: &[u8],
    nonce: &[u8; GCM_NONCE_SIZE],
    aad: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, Error> {
    let nonce = GenericArray::from_slice(nonce);
    let payload = Payload { msg: data, aad };
    let result = match sek.len() {
        16 => Aes128Gcm::new(GenericArray::from_slice(sek)).encrypt(nonce, payload),
        24 => Aes192Gcm::new(GenericArray::from_slice(sek)).encrypt(nonce, payload),
        32 => Aes256Gcm::new(GenericArray::from_slice(sek)).encrypt(nonce, payload),
        _ => unreachable!("validated key length"),
    };
    result.map_err(|_| Error::AuthFailed)
}

fn gcm_open(
    sek: &[u8],
    nonce: &[u8; GCM_NONCE_SIZE],
    aad: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, Error> {
    let nonce = GenericArray::from_slice(nonce);
    let payload = Payload { msg: data, aad };
    let result = match sek.len() {
        16 => Aes128Gcm::new(GenericArray::from_slice(sek)).decrypt(nonce, payload),
        24 => Aes192Gcm::new(GenericArray::from_slice(sek)).decrypt(nonce, payload),
        32 => Aes256Gcm::new(GenericArray::from_slice(sek)).decrypt(nonce, payload),
        _ => unreachable!("validated key length"),
    };
    result.map_err(|_| Error::AuthFailed)
}

// ---- KEK derivation -------------------------------------------------------

/// Derives a KEK from a passphrase and salt via SRT §6.1.4:
/// `PBKDF2(HMAC-SHA1, passphrase, LSB(64, salt), 2048, key_length)`.
fn calculate_kek(passphrase: &str, salt: &[u8; 16], key_length: usize) -> Vec<u8> {
    let mut kek = vec![0u8; key_length];
    pbkdf2::pbkdf2_hmac::<sha1::Sha1>(passphrase.as_bytes(), &salt[8..], 2048, &mut kek);
    kek
}

fn fill_random(buf: &mut [u8]) -> Result<(), Error> {
    getrandom::getrandom(buf).map_err(|_| Error::Random)
}

#[cfg(test)]
mod tests;
