use crate::algorithms::Algorithm;

use crate::error::{Error, Result};
use crate::types::buffers::NoiseWindowView;
use crate::types::signals::{InputSample, InputSignal, NoiseReference, OutputSample, OutputSignal};
use crate::types::{BlockSize, FilterWeights, Float, NoiseEstimate};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
/// Used as an input parameter to filter types like [`LmsFilter`] to specify the
/// filter's processing mode.
///
/// The processing mode defines how many samples are processed at a time,
/// and, by extension, how often the filter's weights are updated.
///
/// `ProcessingMode::Sample` means that the filter processes one sample from
/// the desired signal ([`InputSignal`]) at a time.
/// With this setting, the filter's weights are updated after each sample.
///
/// `ProcessingMode::Block{ block_size }` means that the filter processes `block_size`
/// samples at a time. The same weights are used for processing all of these samples,
/// as they are only updated after the whole block is processed.
///
/// Importantly, `block_size` cannot be zero, and will result in the filter's `new()`
/// method returning an error.
///
/// Note also that `ProcessingMode::Block{ block_size: 1}` is functionally equivalent
/// to `ProcessingMode::Sample`.
///
/// [`LmsFilter`]: struct.LmsFilter.html
pub enum ProcessingMode {
    Sample,
    Block { block_size: usize },
}
impl ProcessingMode {
    /// Returns the effective block size for the given mode.
    ///
    /// # Errors
    ///
    /// Returns an error for `ProcessingMode::Block{ block_size: 0 }`.
    pub(crate) fn block_size(&self) -> Result<BlockSize> {
        let block_size = match *self {
            ProcessingMode::Sample => 1,
            ProcessingMode::Block { block_size } => block_size,
        };
        BlockSize::new(block_size)
    }
}

/// Underlying, algorithm-agnostic filter implementation.
///
/// This type implements the core filter logic, while delegating
/// the updating of the weights to a type that implements the [`Algorithm`] trait.
///
/// `FilterBase` should only be used for custom structs that `impl Algorithm`.
/// For algorithms included in the crate, use the filter types in `adaptif::filters`,
/// e.g. [`LmsFilter`] for a least mean squares filter.
///
/// [`LmsFilter`]: struct.LmsFilter.html
///
/// # Example
///
/// ``` rust
/// # use adaptif::Error;
/// # use adaptif::Algorithm;
/// use adaptif::filters::FilterBase;
/// use adaptif::types::{BlockSize, WindowSize};
/// use adaptif::types::{InputSignal, NoiseReference};
/// # use adaptif::types::NoiseWindowView;
///
/// # pub struct MyAlgorithm {
/// #     pub alpha: f64,
/// #     pub window_size: WindowSize,
/// # }
/// # impl Algorithm<f64> for MyAlgorithm {
/// #     fn update_step(&mut self, weights: &mut [f64], error: f64, noise_window: NoiseWindowView<f64>) {
/// #         for (w, x) in weights.iter_mut().zip(noise_window.iter()) {
/// #             *w += self.alpha * error * x;
/// #         }
/// #     }
/// #     fn window_size(&self) -> WindowSize {
/// #         self.window_size
/// #     }
/// # }
/// // Create an algorithm object from a type that implement Algorithm
/// let algorithm = MyAlgorithm {
///     alpha: 1.0,
///     window_size: WindowSize::new(16)?,
/// };
///
/// // Instantiate the filter using FilterBase and our custom algorithm
/// let mut filter = FilterBase::new(algorithm, BlockSize::new(1)?);
///
/// // Sample inputs
/// let input_signal = InputSignal::new(vec![1.0, -2.5, 3.0])?;
/// let noise_ref = NoiseReference::new(vec![2.0, -1.2, -3.8])?;
///
/// // Adapt the filter using our algorithm's update rules
/// let output = filter.adapt(&input_signal, &noise_ref)?;
///
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FilterBase<F: Float, A: Algorithm<F>> {
    /// Implements the update logic for the filter's weights.
    algorithm: A,
    /// Weights used by the filter when processing input signals. These weights
    /// are updated based on the rules defined by `algorithm` to adapt the filter
    /// to a signal. The number of weights (`weights.len()`) is determined by
    /// the algorithm's window size.
    weights: FilterWeights<F>,
    /// How many samples are processed at once.
    block_size: BlockSize,
}
impl<F: Float, A: Algorithm<F>> FilterBase<F, A> {
    /// Initializes a filter with weights set to zero.
    pub fn new(algorithm: A, block_size: BlockSize) -> Self {
        let weights = FilterWeights::new(algorithm.window_size());

        FilterBase {
            algorithm,
            weights,
            block_size,
        }
    }

    /// Iteratively adapts the filter to the input signal and noise reference
    /// using the chosen algorithm, and returns the denoised signal.
    ///
    /// Because the filter estimates the noise for each input sample
    /// from past noise reference samples, the noise reference must be as long as
    /// or longer than the input signal.
    ///
    /// Since adaptation is performed "on-the-fly", the output signal will start noisy
    /// and become less so over time. In order to fully denoise a signal, call `adapt()`
    /// to adapt the filter offline, then call `filter()` to denoise the signal with fixed
    /// weights.
    ///
    /// # Errors
    ///
    /// Returns an error if the noise reference is shorter than the input signal,
    /// i.e.,`noise_ref.len() < input_signal.len()`.
    pub fn adapt(
        &mut self,
        input_signal: &InputSignal<F>,
        noise_ref: &NoiseReference<F>,
    ) -> Result<Vec<F>> {
        check_signal_lengths(input_signal, noise_ref)?;

        let input = input_signal.as_ref();
        let n_samples = input.len();
        #[allow(clippy::missing_panics_doc, reason = "checked by check_signal_lengths")]
        let noise = noise_ref
            .as_ref()
            .get(..n_samples)
            .expect("noise_ref is at least as long as input_signal");

        let window_size = *self.weights.window_size();
        let block_size = *self.block_size;
        let prefix_len = n_samples.min(window_size - 1);
        let prefix_buf = build_prefix_buffer(noise, window_size);
        let mut cleaned_signal = OutputSignal::zeroed(n_samples);

        if block_size == 1 {
            self.adapt_sample(
                input,
                noise,
                &prefix_buf,
                prefix_len,
                window_size,
                cleaned_signal.as_mut_slice(),
            );
        } else {
            self.adapt_block(
                input,
                noise,
                &prefix_buf,
                prefix_len,
                window_size,
                block_size,
                cleaned_signal.as_mut_slice(),
            );
        }

        Ok(cleaned_signal.into())
    }

    /// Sample-mode adaptation loop (`block_size == 1`).
    fn adapt_sample(
        &mut self,
        input: &[F],
        noise: &[F],
        prefix_buf: &[F],
        prefix_len: usize,
        window_size: usize,
        cleaned_signal: &mut [F],
    ) {
        for ((out, &d_n), win) in cleaned_signal
            .iter_mut()
            .take(prefix_len)
            .zip(input.iter())
            .zip(prefix_buf.windows(window_size))
        {
            let y = NoiseEstimate(dot_reverse(&self.weights, win));
            let error = compute_error(InputSample(d_n), y);
            *out = *error;
            self.algorithm.update_step(
                &mut self.weights,
                *error,
                NoiseWindowView::from_chronological(win),
            );
        }

        if let (Some(out_steady), Some(in_steady)) = (
            cleaned_signal.get_mut(prefix_len..),
            input.get(prefix_len..),
        ) {
            for ((out, &d_n), win) in out_steady
                .iter_mut()
                .zip(in_steady.iter())
                .zip(noise.windows(window_size))
            {
                let y = NoiseEstimate(dot_reverse(&self.weights, win));
                let error = compute_error(InputSample(d_n), y);
                *out = *error;
                self.algorithm.update_step(
                    &mut self.weights,
                    *error,
                    NoiseWindowView::from_chronological(win),
                );
            }
        }
    }

    /// Block-mode adaptation loop (`block_size > 1`).
    #[allow(clippy::too_many_arguments, reason = "Internal loop helper")]
    fn adapt_block(
        &mut self,
        input: &[F],
        noise: &[F],
        prefix_buf: &[F],
        prefix_len: usize,
        window_size: usize,
        block_size: usize,
        cleaned_signal: &mut [F],
    ) {
        let n_samples = input.len();
        let pad = window_size - 1;
        for block_start in (0..n_samples).step_by(block_size) {
            let block_end = (block_start + block_size).min(n_samples);

            if block_start >= prefix_len {
                let steady_noise_start = block_start - pad;
                if let (Some(out_blk), Some(in_blk), Some(noise_blk)) = (
                    cleaned_signal.get_mut(block_start..block_end),
                    input.get(block_start..block_end),
                    noise.get(steady_noise_start..block_end),
                ) {
                    for ((out, &d_n), win) in out_blk
                        .iter_mut()
                        .zip(in_blk.iter())
                        .zip(noise_blk.windows(window_size))
                    {
                        let y = NoiseEstimate(dot_reverse(&self.weights, win));
                        let error = compute_error(InputSample(d_n), y);
                        *out = *error;
                    }
                }

                if let (Some(out_blk), Some(noise_blk)) = (
                    cleaned_signal.get(block_start..block_end),
                    noise.get(steady_noise_start..block_end),
                ) {
                    for (&err, win) in out_blk
                        .iter()
                        .rev()
                        .zip(noise_blk.windows(window_size).rev())
                    {
                        self.algorithm.update_step(
                            &mut self.weights,
                            err,
                            NoiseWindowView::from_chronological(win),
                        );
                    }
                }
            } else {
                for n in block_start..block_end {
                    if let (Some(out), Some(&d_n), Some(win)) = (
                        cleaned_signal.get_mut(n),
                        input.get(n),
                        window_for_sample(n, window_size, prefix_buf, noise),
                    ) {
                        let y = NoiseEstimate(dot_reverse(&self.weights, win));
                        let error = compute_error(InputSample(d_n), y);
                        *out = *error;
                    }
                }

                for n in (block_start..block_end).rev() {
                    if let (Some(&err), Some(win)) = (
                        cleaned_signal.get(n),
                        window_for_sample(n, window_size, prefix_buf, noise),
                    ) {
                        self.algorithm.update_step(
                            &mut self.weights,
                            err,
                            NoiseWindowView::from_chronological(win),
                        );
                    }
                }
            }
        }
    }

    /// Applies the filter to the input signal without updating its weights.
    /// This method should be called after adapting the filter to the inputs using `adapt()`.
    ///
    /// Like with `adapt()`, the noise reference must be at least as long as the
    /// input signal.
    ///
    /// # Errors
    ///
    /// Returns an error if the noise reference is shorter than the input signal,
    /// i.e.,`noise_ref.len() < input_signal.len()`.
    pub fn filter(
        &self,
        input_signal: &InputSignal<F>,
        noise_ref: &NoiseReference<F>,
    ) -> Result<Vec<F>> {
        filter_impl(&self.weights, input_signal, noise_ref)
    }

    /// Replaces the filter's current weights with the input `Vec`.
    /// This method is intended for loading previously adapted weights
    /// or for non-zero weight initialization, e.g. to initialize weights
    /// from a sampled distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of the input `Vec` doesn't match
    /// the filter's window size, i.e. `weights.len() != self.window_size()`.
    pub fn load_weights(&mut self, weights: Vec<F>) -> Result<()> {
        if weights.len() == self.window_size() {
            self.weights = FilterWeights::try_from(weights)?;
            Ok(())
        } else {
            Err(Error::WeightsDontMatchWindowSize {
                n_weights: weights.len(),
                window_size: self.window_size(),
            })
        }
    }

    /// Returns the filter's window size. This number is equal to the number of weights.
    pub fn window_size(&self) -> usize {
        *self.algorithm.window_size()
    }

    /// Returns the filter's block size.
    pub fn block_size(&self) -> usize {
        *self.block_size
    }

    /// Returns a shared reference to the filter's weights.
    pub fn weights(&self) -> &[F] {
        // Returning a slice so that FilterWeights doesn't have to part of the public API
        &self.weights
    }
}

/// Builds a zero-padded prefix buffer `[0; window_size - 1] ++ noise[..prefix_len]`
/// so that the first `window_size - 1` causal windows are contiguous slices.
fn build_prefix_buffer<F>(noise: &[F], window_size: usize) -> Vec<F>
where
    F: Float,
{
    let pad = window_size - 1;
    let prefix_len = noise.len().min(pad);
    if prefix_len == 0 {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity(pad + prefix_len);
    buf.resize(pad, F::zero());
    if let Some(prefix_noise) = noise.get(..prefix_len) {
        buf.extend_from_slice(prefix_noise);
    }
    buf
}

/// Returns the contiguous chronological noise window `[x(n - M + 1), ..., x(n)]`
/// for sample `n`, drawing from `prefix_buf` for `n < M - 1` and `noise` otherwise.
#[inline]
fn window_for_sample<'a, F>(
    n: usize,
    window_size: usize,
    prefix_buf: &'a [F],
    noise: &'a [F],
) -> Option<&'a [F]>
where
    F: Float,
{
    let pad = window_size - 1;
    if n < pad {
        prefix_buf.get(n..n + window_size)
    } else {
        noise.get(n - pad..=n)
    }
}

/// Computes the dot product of `weights` with a chronological window in reverse order.
#[inline]
fn dot_reverse<F>(weights: &[F], chronological_window: &[F]) -> F
where
    F: Float,
{
    weights
        .iter()
        .copied()
        .zip(chronological_window.iter().rev().copied())
        .map(|(w, x)| w * x)
        .sum()
}

/// Because of how monomorphization of generics works, the compiler generates a separate
/// version of `FilterBase` and its methods. Since `filter()` is part of an impl block
/// that is generic over Algorithm, but doesn't use the Algorithm object, this method
/// will be copied 1:1 for each version of `FilterBase` (i.e. `FilterBase<Lms>`,
/// `FilterBase<Nlms>`, etc.). We therefore factor out the (algorithm-independent) logic
/// into `filter_impl()` so that just the call to it will be monomorphized.
fn filter_impl<F>(
    weights: &FilterWeights<F>,
    input_signal: &InputSignal<F>,
    noise_ref: &NoiseReference<F>,
) -> Result<Vec<F>>
where
    F: Float,
{
    check_signal_lengths(input_signal, noise_ref)?;

    let input = input_signal.as_ref();
    let n_samples = input.len();
    let noise = noise_ref
        .as_ref()
        .get(..n_samples)
        .expect("noise_ref is at least as long as input_signal");

    let window_size = *weights.window_size();
    let prefix_len = n_samples.min(window_size - 1);
    let prefix_buf = build_prefix_buffer(noise, window_size);
    let mut cleaned_signal = OutputSignal::zeroed(n_samples);

    for ((out, &d_n), win) in cleaned_signal
        .as_mut_slice()
        .iter_mut()
        .take(prefix_len)
        .zip(input.iter())
        .zip(prefix_buf.windows(window_size))
    {
        let y = NoiseEstimate(dot_reverse(weights, win));
        let error = compute_error(InputSample(d_n), y);
        *out = *error;
    }

    if let (Some(out_steady), Some(in_steady)) = (
        cleaned_signal.as_mut_slice().get_mut(prefix_len..),
        input.get(prefix_len..),
    ) {
        for ((out, &d_n), win) in out_steady
            .iter_mut()
            .zip(in_steady.iter())
            .zip(noise.windows(window_size))
        {
            let y = NoiseEstimate(dot_reverse(weights, win));
            let error = compute_error(InputSample(d_n), y);
            *out = *error;
        }
    }

    Ok(cleaned_signal.into())
}

fn compute_error<F>(
    input_sample: InputSample<F>,
    noise_estimate: NoiseEstimate<F>,
) -> OutputSample<F>
where
    F: Float,
{
    OutputSample(*input_sample - *noise_estimate)
}

/// Compares the lengths of the input signal and the noise reference to ensure
/// that the latter is at least as long as the prior.
///
/// # Errors
///
/// Returns an error if `input_signal.len() > noise_ref.len()`.
fn check_signal_lengths<F>(
    input_signal: &InputSignal<F>,
    noise_ref: &NoiseReference<F>,
) -> Result<()>
where
    F: Float,
{
    if noise_ref.len() < input_signal.len() {
        Err(Error::NoiseRefTooShort {
            input_len: input_signal.len(),
            noise_len: noise_ref.len(),
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "Tests")]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::algorithms::Lms;
    use crate::error::Error;
    use crate::test_utils::{all_approx_equal, approx_equal};
    use crate::types::WindowSize;
    use crate::types::buffers::NoiseWindowView;
    use crate::types::signals::InputSample;

    struct UpdateCallCounter {
        call_count: RefCell<usize>,
        window_size: WindowSize,
    }
    impl UpdateCallCounter {
        pub fn new(window_size: WindowSize) -> Self {
            UpdateCallCounter {
                call_count: RefCell::new(0),
                window_size,
            }
        }

        pub fn call_count(&self) -> usize {
            *self.call_count.borrow()
        }
    }
    impl<F: Float> Algorithm<F> for UpdateCallCounter {
        fn update_step(
            &mut self,
            _weights: &mut [F],
            _error: F,
            _noise_window: NoiseWindowView<F>,
        ) {
            *self.call_count.borrow_mut() += 1;
        }

        fn window_size(&self) -> WindowSize {
            self.window_size
        }
    }

    fn testing_filter() -> FilterBase<f64, Lms<f64>> {
        let window_size = WindowSize::new(3).unwrap();
        let block_size = BlockSize::new(2).unwrap();
        let weights = [1.0, -2.0, 0.5];

        let mut filter = FilterBase::new(Lms::new(1.0, window_size).unwrap(), block_size);

        for (i, val) in weights.iter().enumerate() {
            filter.weights[i] = *val;
        }

        filter
    }

    #[test]
    fn new_works() {
        let window_size = WindowSize::new(3).unwrap();
        let block_size = BlockSize::new(4).unwrap();
        let filter = FilterBase::new(Lms::new(1.0, window_size).unwrap(), block_size);

        assert_eq!(filter.window_size(), *window_size);
        assert_eq!(filter.block_size, block_size);
        assert_eq!(filter.algorithm, Lms::new(1.0, window_size).unwrap());
        assert!(all_approx_equal(filter.weights.iter(), [0.0; 3].iter()));
    }

    #[test]
    fn window_size_works() {
        let window_size = WindowSize::new(3).unwrap();
        let block_size = BlockSize::new(2).unwrap();

        let filter = FilterBase::new(Lms::new(1.0, window_size).unwrap(), block_size);

        assert_eq!(filter.window_size(), *window_size);
    }

    #[test]
    fn block_size_works() {
        let filter = testing_filter();

        assert_eq!(filter.block_size(), *filter.block_size);
    }

    #[test]
    fn weights_works() {
        let filter = testing_filter();

        assert!(all_approx_equal(
            filter.weights().iter(),
            filter.weights.iter()
        ));
    }

    #[test]
    fn load_weights_works() {
        let weights = vec![1.0, 2.0, 3.0];
        let window_size = WindowSize::new(weights.len()).unwrap();

        let mut filter = FilterBase::new(
            Lms::new(0.1, window_size).unwrap(),
            BlockSize::new(2).unwrap(),
        );
        filter.load_weights(weights.clone()).unwrap();

        assert!(all_approx_equal(weights.iter(), filter.weights().iter()));
    }

    #[test]
    fn load_weights_reject_empty() {
        let empty_vec = vec![];

        let mut filter = testing_filter();

        assert!(matches!(
            filter.load_weights(empty_vec),
            Err(Error::WeightsDontMatchWindowSize { .. })
        ));
    }

    #[test]
    fn load_weights_reject_window_size_mismatch() {
        let vec_too_long = vec![1.0, 2.0, 3.0, 4.0];
        let vec_too_short = vec![1.0, 2.0];
        let window_size = WindowSize::new(3).unwrap();

        let mut filter = FilterBase::new(
            Lms::new(0.1, window_size).unwrap(),
            BlockSize::new(1).unwrap(),
        );

        assert!(matches!(
            filter.load_weights(vec_too_long),
            Err(Error::WeightsDontMatchWindowSize { .. })
        ));

        assert!(matches!(
            filter.load_weights(vec_too_short),
            Err(Error::WeightsDontMatchWindowSize { .. })
        ));
    }

    #[test]
    fn compute_error_works() {
        assert!(approx_equal(
            *compute_error(InputSample(5.0), NoiseEstimate(3.5)),
            1.5,
            1e-6
        ));
    }

    #[test]
    fn adapt_weights_update() {
        let mut filter = testing_filter();

        let weights_before = filter.weights.clone();

        let input = InputSignal::new(vec![5.0, 3.5, 2.6, -8.4]).unwrap();
        let noise = NoiseReference::new(vec![3.0, 2.8, -1.7, 2.24]).unwrap();

        filter.adapt(&input, &noise).unwrap();

        assert!(!all_approx_equal(
            filter.weights.iter(),
            weights_before.iter()
        ));
    }

    #[test]
    fn adapt_deterministic() {
        let mut filter_1 = testing_filter();
        let mut filter_2 = testing_filter();

        let input = InputSignal::new(vec![5.0, 3.5, 2.6, -8.4]).unwrap();
        let noise = NoiseReference::new(vec![3.0, 2.8, -1.7, 2.24]).unwrap();

        filter_1.adapt(&input, &noise).unwrap();
        filter_2.adapt(&input, &noise).unwrap();

        assert!(all_approx_equal(
            filter_1.weights.iter(),
            filter_2.weights.iter()
        ));
    }

    #[test]
    fn sample_and_block_processing_yield_different_weights() {
        let window_size = WindowSize::new(3).unwrap();

        let lms = Lms::new(1.0, window_size).unwrap();

        let mut sample_filter = FilterBase::new(lms.clone(), BlockSize::new(1).unwrap());
        let mut block_filter = FilterBase::new(lms, BlockSize::new(2).unwrap());

        let input = InputSignal::new(vec![5.0, 3.5, 2.6, -8.4]).unwrap();
        let noise = NoiseReference::new(vec![3.0, 2.8, -1.7, 2.24]).unwrap();

        sample_filter.adapt(&input, &noise).unwrap();
        block_filter.adapt(&input, &noise).unwrap();

        assert!(!all_approx_equal(
            sample_filter.weights.iter(),
            block_filter.weights.iter()
        ));
    }

    #[test]
    fn filter_weights_dont_update() {
        let filter = testing_filter();

        let weights_before = filter.weights.clone();

        let input = InputSignal::new(vec![5.0, 3.5, 2.6, -8.4]).unwrap();
        let noise = NoiseReference::new(vec![3.0, 2.8, -1.7, 2.24]).unwrap();

        filter.filter(&input, &noise).unwrap();

        assert!(all_approx_equal(
            filter.weights.iter(),
            weights_before.iter()
        ));
    }

    #[test]
    fn adapt_weights_len_invariant() {
        let mut filter = testing_filter();

        let before = filter.weights.len();

        let input = InputSignal::new(vec![1.0, 2.0, 3.0]).unwrap();
        let noise = NoiseReference::new(vec![4.0, 5.0, 6.0]).unwrap();

        filter.adapt(&input, &noise).unwrap();
        let after = filter.weights.len();

        assert_eq!(before, after);
    }

    #[test]
    fn reject_shorter_noise_ref() {
        let mut filter = testing_filter();

        let input = InputSignal::new(vec![1.0, 2.0, 3.0]).unwrap();
        let noise = NoiseReference::new(vec![4.0, 5.0]).unwrap();

        assert!(matches!(
            filter.adapt(&input, &noise),
            Err(Error::NoiseRefTooShort {
                input_len: 3,
                noise_len: 2
            })
        ));

        assert!(matches!(
            filter.filter(&input, &noise),
            Err(Error::NoiseRefTooShort {
                input_len: 3,
                noise_len: 2
            })
        ));
    }

    #[test]
    fn allow_longer_noise_ref() {
        let mut filter = testing_filter();

        let input = InputSignal::new(vec![1.0, 2.0]).unwrap();
        let noise = NoiseReference::new(vec![4.0, 5.0, 6.0]).unwrap();

        filter.adapt(&input, &noise).unwrap();
        filter.filter(&input, &noise).unwrap();
    }

    #[test]
    fn blocks_truncated_correctly() {
        let window_size = WindowSize::new(3).unwrap();
        let block_size = BlockSize::new(2).unwrap();

        // len not divisible by block_size -> final block truncated
        let input_1 = InputSignal::new(vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let noise_1 = NoiseReference::new(vec![4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        // len divisible by block_size -> no truncation
        let input_2 = InputSignal::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let noise_2 = NoiseReference::new(vec![4.0, 5.0, 6.0, 7.0]).unwrap();

        for (input, noise) in [(input_1, noise_1), (input_2, noise_2)] {
            let mut filter = FilterBase::new(UpdateCallCounter::new(window_size), block_size);

            filter.adapt(&input, &noise).unwrap();
            // update_step() should be called for every sample, even when block_size > 1
            assert_eq!(filter.algorithm.call_count(), input.len());

            filter.filter(&input, &noise).unwrap();
        }
    }
}
