use crate::types::Float;

// NOTE: No serde derivations because Deserialize isn't implemented
// for slices. In the public API, this type is only accessible
// through a function parameter in `Algorithm`, so this type shouldn't
// be serialized/deserialized anyway.
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
/// A window of past reference noise samples.
///
/// This type presents an immutable reference to the past
/// $k$ noise samples from the current time step, where $k$
/// is the window size. In mathematical notation, this can
/// be represented as $\[x(n), x(n-1), ..., x(n-k)\]$.
///
/// Samples are ordered from most to least recent,
/// i.e., [`get(0)`] returns the newest sample, and
/// the iterator produced by [`iter()`] iterates over
/// samples from most to least recent.
///
/// [`get(0)`]: #method.get
/// [`iter()`]: #method.iter
pub struct NoiseWindowView<'a, F: Float> {
    /// Contiguous chronological slice `[x(n - k + 1), ..., x(n)]`.
    samples: &'a [F],
}

impl<'a, F: Float> NoiseWindowView<'a, F> {
    /// Creates a view over a chronological slice `[x(n - k + 1), ..., x(n)]`.
    #[inline]
    pub(crate) fn from_chronological(samples: &'a [F]) -> Self {
        Self { samples }
    }

    /// Returns a sample from the window.
    ///
    /// Samples are ordered from most to least recent,
    /// i.e., `get(0)` returns the newest sample.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&F> {
        let rev_idx = self.samples.len().checked_sub(1)?.checked_sub(index)?;
        self.samples.get(rev_idx)
    }

    #[allow(
        clippy::len_without_is_empty,
        reason = "Buffer has a fixed size and can't be empty"
    )]
    /// The size of the window.
    /// This number is equal to the filter's window size.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Produces an iterator over the samples in the window.
    ///
    /// Samples are returned in reverse-chronological order,
    /// i.e., the first item will be the most recent sample,
    /// and the last will be the least recent.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = F> {
        self.samples.iter().rev().copied()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "Tests")]
mod tests {
    use super::*;
    use crate::test_utils::all_approx_equal;

    #[test]
    fn noise_window_indexing_works() {
        let samples = [1.0, 2.0, 3.0, 4.0];
        let view = NoiseWindowView::from_chronological(&samples);

        assert_eq!(view.len(), 4);
        assert_eq!(view.get(0), Some(&4.0));
        assert_eq!(view.get(1), Some(&3.0));
        assert_eq!(view.get(2), Some(&2.0));
        assert_eq!(view.get(3), Some(&1.0));
        assert_eq!(view.get(4), None);
        assert_eq!(view.get(usize::MAX), None);

        let collected: Vec<f64> = view.iter().collect();
        assert!(all_approx_equal(
            collected.iter(),
            [4.0, 3.0, 2.0, 1.0].iter()
        ));
    }
}
