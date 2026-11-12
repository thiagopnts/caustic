//! Typed selection: destructure a broadcast's dynamic catalog into typed
//! readers, checked once at subscription time.

use lumen::codec::Codec;
use lumen::track::TrackInfo;

use crate::broadcast::BroadcastReader;
use crate::error::TrackError;
use crate::track::{Lag, TrackReader};

/// An in-progress selection over a snapshot of the catalog.
pub struct Selection<'a> {
    reader: &'a BroadcastReader,
    unclaimed: Vec<TrackInfo>,
    lag: Lag,
}

impl<'a> Selection<'a> {
    pub(crate) fn new(
        reader: &'a BroadcastReader,
        unclaimed: Vec<TrackInfo>,
        lag: Lag,
    ) -> Self {
        Self {
            reader,
            unclaimed,
            lag,
        }
    }

    /// The first unclaimed track satisfying `predicate`, without claiming it.
    pub fn peek(&self, predicate: impl Fn(&TrackInfo) -> bool) -> Option<&TrackInfo> {
        self.unclaimed.iter().find(|track| predicate(track))
    }

    /// Claims the first unclaimed `C` track satisfying `predicate`.
    pub fn claim<C: Codec>(
        &mut self,
        predicate: impl Fn(&TrackInfo) -> bool,
    ) -> Result<TrackReader<C>, TrackError> {
        let index = self
            .unclaimed
            .iter()
            .position(|track| track.is::<C>() && predicate(track))
            .ok_or(TrackError::Missing { codec: C::NAME })?;
        let info = self.unclaimed.remove(index);
        self.reader.track::<C>(info.id, self.lag)
    }

    /// Runs `select`, releasing its claims if it finds a track missing.
    fn optional<T>(
        &mut self,
        select: impl FnOnce(&mut Self) -> Result<T, TrackError>,
    ) -> Result<Option<T>, TrackError> {
        let saved = self.unclaimed.clone();
        match select(self) {
            Ok(value) => Ok(Some(value)),
            Err(TrackError::Missing { .. }) => {
                self.unclaimed = saved;
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }
}

/// Something that can be selected out of a broadcast.
///
/// Each element claims the first unclaimed track that matches it, in catalog
/// order. `Option<T>` makes `T` optional, releasing anything it claimed when
/// it fails; `Vec<T>` takes every remaining match; `[T; N]` requires exactly
/// `N`; and tuples compose. Applications implement it for selectors of their
/// own, such as any video track whatever its codec.
pub trait Select: Sized {
    /// Claims what this selector needs from `selection`.
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError>;
}

impl<C: Codec> Select for TrackReader<C> {
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
        selection.claim::<C>(|_| true)
    }
}

impl<T: Select> Select for Option<T> {
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
        selection.optional(T::select)
    }
}

impl<T: Select> Select for Vec<T> {
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
        let mut all = Vec::new();
        while let Some(value) = selection.optional(T::select)? {
            all.push(value);
        }
        Ok(all)
    }
}

impl<T: Select, const N: usize> Select for [T; N] {
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
        let mut all = Vec::with_capacity(N);
        for _ in 0..N {
            all.push(T::select(selection)?);
        }
        match all.try_into() {
            Ok(array) => Ok(array),
            Err(_) => unreachable!("exactly N elements were selected"),
        }
    }
}

macro_rules! select_tuples {
    ($($name:ident),+) => {
        impl<$($name: Select),+> Select for ($($name,)+) {
            fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
                Ok(($($name::select(selection)?,)+))
            }
        }
    };
}

select_tuples!(A);
select_tuples!(A, B);
select_tuples!(A, B, C);
select_tuples!(A, B, C, D);
select_tuples!(A, B, C, D, E);
select_tuples!(A, B, C, D, E, F);
select_tuples!(A, B, C, D, E, F, G);
select_tuples!(A, B, C, D, E, F, G, H);
