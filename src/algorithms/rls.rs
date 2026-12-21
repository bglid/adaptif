use std::ops::{Deref, DerefMut};

use crate::types::buffers::NoiseWindowView;
use crate::types::{Float, WindowSize};
use crate::{Error, Result};

use crate::algorithms::Algorithm;

/// Recursive Least Squares (RLS) algorithm.
///
/// Updates the filter weights using the [recursive least squares] algorithm.
/// RLS recursively finds the coefficients that
/// minimize an exponentially weighted sum of
/// squared errors to adapt the filter weights.
///
/// Unlike [least mean squares], which uses stochastic gradient
/// descent, RLS uses a deterministic least-squares approach.
///
/// RLS has fast convergence, at the cost of high computational complexity.
/// For computationally constrained applications,
/// LMS-family algorithms may be preferable.
///
/// [recursive least squares]: https://en.wikipedia.org/wiki/Recursive_least_squares_filter
/// [least mean squares]: https://en.wikipedia.org/wiki/Least_mean_squares_filter
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rls<F: Float> {
    /// Forgetting factor, often denoted with $\lambda$, used for weight updates.
    forgetting_factor: F,
    /// Positive scalar value, often denoted with $\delta$, used for initalizing the inverse correlation matrix $P\[n\]$.
    p_init_scale: F,
    /// Window size of the filter.
    /// Determines the size of the inverse correlation matrix and the kalman gain vector.
    window_size: WindowSize,
    /// Inverse correlation matrix, referred to as $P\[n\]$, for RLS updates.
    /// Its dimensions are (M, M), where M is the filter's window size.
    inverse_corr_matrix: InverseCorrMatrix<F>,
    /// Kalman Gain vector used in updating the filter's weights.
    /// Its length is equal to the filter's window size.
    kalman_gain: KalmanGain<F>,
}

impl<F: Float> Rls<F> {
    /// # Errors
    ///
    /// Returns an error if forgetting factor <= 0.0 or > 1.0.
    /// Returns an error if init scale <= 0.0.
    pub fn new(forgetting_factor: F, p_init_scale: F, window_size: WindowSize) -> Result<Self> {
        if forgetting_factor <= F::zero() || forgetting_factor > F::one() {
            return Err(Error::InvalidForgettingFactorRange);
        }

        if p_init_scale <= F::zero() {
            return Err(Error::NonPositivePInitScale);
        }
        Ok(Rls {
            forgetting_factor,
            p_init_scale,
            window_size,
            inverse_corr_matrix: InverseCorrMatrix::new(window_size, p_init_scale),
            kalman_gain: KalmanGain::new(window_size),
        })
    }

    #[inline]
    fn update_step_with_scratch(
        &mut self,
        weights: &mut [F],
        error: F,
        noise_window: &NoiseWindowView<F>,
        x_rev: &mut [F],
        xt_p: &mut [F],
    ) {
        for (dst, x) in x_rev.iter_mut().zip(noise_window.iter()) {
            *dst = x;
        }

        self.kalman_gain.update_with_xt_p(
            &self.inverse_corr_matrix,
            x_rev,
            xt_p,
            self.forgetting_factor,
        );

        for (w, &k) in weights.iter_mut().zip(self.kalman_gain.iter()) {
            *w += k * error;
        }

        self.inverse_corr_matrix
            .update_from_xt_p(&self.kalman_gain, xt_p, self.forgetting_factor);
    }
}

#[allow(clippy::doc_paragraphs_missing_punctuation, reason = "maths")]
/// The weights are updated at every step according to:
///
/// $$\mathbf{w}(n) = \mathbf{w}(n-1) + \mathbf{k}(n)e(n)$$
///
/// The Kalman gain vector is calculated as:
///
/// $$\mathbf{k}(n) = \frac{\mathbf{P}(n-1)\mathbf{x}(n)}{\lambda + \mathbf{x}^{T}(n)\mathbf{P}(n-1)\mathbf{x}(n)}$$
///
/// The inverse correlation matrix is then updated as:
///
/// $$\mathbf{P}(n) = \frac{1}{\lambda}\left(\mathbf{P}(n-1) - \mathbf{k}(n)\mathbf{x}^{T}(n)\mathbf{P}(n-1)\right)$$
///
/// The inverse correlation matrix is initialized as:
///
/// $$\mathbf{P}(0) = \delta\mathbf{I}$$
///
/// Where:
/// - $\mathbf{w}(n)$ is the filter weight vector.
/// - $\mathbf{x}(n)$ is the reference input vector.
/// - $e(n)$ is the scalar error for the current sample.
/// - $\mathbf{k}(n)$ is the Kalman gain vector.
/// - $\mathbf{P}(n)$ is the inverse correlation matrix.
/// - $\lambda$ is the forgetting factor, with $0 < \lambda \leq 1$.
/// - $\delta$ is  a positive initialization scalar.
/// - $\mathbf{I}$ is the identity matrix.
impl<F: Float> Algorithm<F> for Rls<F> {
    #[inline]
    fn update_step(&mut self, weights: &mut [F], error: F, noise_window: NoiseWindowView<F>) {
        const SMALL_STACK: usize = 16;
        const LARGE_STACK: usize = 64;

        let m = *self.window_size;
        if m <= SMALL_STACK {
            let mut x_buf = [F::zero(); SMALL_STACK];
            let mut xt_p_buf = [F::zero(); SMALL_STACK];
            if let (Some(x_rev), Some(xt_p)) = (x_buf.get_mut(..m), xt_p_buf.get_mut(..m)) {
                self.update_step_with_scratch(weights, error, &noise_window, x_rev, xt_p);
            }
        } else if m <= LARGE_STACK {
            let mut x_buf = [F::zero(); LARGE_STACK];
            let mut xt_p_buf = [F::zero(); LARGE_STACK];
            if let (Some(x_rev), Some(xt_p)) = (x_buf.get_mut(..m), xt_p_buf.get_mut(..m)) {
                self.update_step_with_scratch(weights, error, &noise_window, x_rev, xt_p);
            }
        } else {
            let mut x_rev = vec![F::zero(); m];
            let mut xt_p = vec![F::zero(); m];
            self.update_step_with_scratch(weights, error, &noise_window, &mut x_rev, &mut xt_p);
        }
    }

    fn window_size(&self) -> WindowSize {
        self.window_size
    }
}

/// M-dimensional vector of Kalman gains, where M is the filter's window size.
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct KalmanGain<F: Float> {
    inner: Box<[F]>,
}
impl<F: Float> KalmanGain<F> {
    pub fn new(window_size: WindowSize) -> Self {
        KalmanGain {
            inner: vec![F::zero(); *window_size].into_boxed_slice(),
        }
    }

    /// Updates the Kalman gain vector and accumulates `xt_p = x^T P` in a single
    /// contiguous row-major pass over `inverse_corr_matrix`.
    #[inline]
    fn update_with_xt_p(
        &mut self,
        inverse_corr_matrix: &InverseCorrMatrix<F>,
        x_rev: &[F],
        xt_p: &mut [F],
        lambda: F,
    ) {
        let m = x_rev.len();
        for ((k_i, &x_r), row) in self
            .iter_mut()
            .zip(x_rev.iter())
            .zip(inverse_corr_matrix.chunks_exact(m))
        {
            let mut acc = F::zero();
            for ((&p_rc, &x_c), xt_p_c) in row.iter().zip(x_rev.iter()).zip(xt_p.iter_mut()) {
                acc += p_rc * x_c;
                *xt_p_c += x_r * p_rc;
            }
            *k_i = acc;
        }

        let denominator = lambda
            + x_rev
                .iter()
                .zip(self.iter())
                .map(|(&noise, &num)| noise * num)
                .sum::<F>();

        for k_i in self.iter_mut() {
            *k_i /= denominator;
        }
    }

    #[cfg(test)]
    fn update(
        &mut self,
        inverse_corr_matrix: &InverseCorrMatrix<F>,
        noise_ref: &NoiseWindowView<F>,
        lambda: F,
    ) {
        let x_rev: Vec<F> = noise_ref.iter().collect();
        let mut xt_p = vec![F::zero(); x_rev.len()];
        self.update_with_xt_p(inverse_corr_matrix, &x_rev, &mut xt_p, lambda);
    }
}
impl<F: Float> Deref for KalmanGain<F> {
    type Target = [F];
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<F: Float> DerefMut for KalmanGain<F> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// Inverse Correlation Matrix with shape M * M, where M is the filter's window size.
#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct InverseCorrMatrix<F: Float> {
    inner: Box<[F]>,
}
impl<F: Float> InverseCorrMatrix<F> {
    /// Creates an M x M-dimensional Identity matrix multiplied by a positive scalar `p_init_scale`.
    /// I.e. `p_init_scale` is the resulting value along main diagonal and all other values are initialized
    /// to zero.
    ///
    /// Serves as inverse correlation matrix in RLS algorithm, where M is the filter's window size.
    pub fn new(window_size: WindowSize, p_init_scale: F) -> Self {
        let mut p = vec![F::zero(); (*window_size) * (*window_size)].into_boxed_slice();

        for i in 0..(*window_size) {
            if let Some(elem) = p.get_mut(i * (*window_size) + i) {
                *elem = p_init_scale;
            }
        }
        InverseCorrMatrix { inner: p }
    }

    /// Updates the inverse correlation matrix row-major in place using precomputed `xt_p = x^T P`.
    ///
    /// Inverse correlation matrix update calculated as:
    ///
    /// $`P_n` = \frac{1}{\lambda}
    /// \left(P_{n-1} - `k_n` `x_n^T` P_{n-1}\right)$.
    #[inline]
    fn update_from_xt_p(&mut self, kalman_gain: &KalmanGain<F>, xt_p: &[F], lambda: F) {
        let m = xt_p.len();
        for (row, &k_r) in self.chunks_exact_mut(m).zip(kalman_gain.iter()) {
            for (p_rc, &xt_p_c) in row.iter_mut().zip(xt_p.iter()) {
                *p_rc = (*p_rc - k_r * xt_p_c) / lambda;
            }
        }
    }

    #[cfg(test)]
    fn update(&mut self, kalman_gain: &KalmanGain<F>, noise_ref: &NoiseWindowView<F>, lambda: F) {
        let m = noise_ref.len();
        let mut xt_p = vec![F::zero(); m];
        for (x_r, row) in noise_ref.iter().zip(self.chunks_exact(m)) {
            for (&p_rc, xt_p_c) in row.iter().zip(xt_p.iter_mut()) {
                *xt_p_c += x_r * p_rc;
            }
        }
        self.update_from_xt_p(kalman_gain, &xt_p, lambda);
    }
}
impl<F: Float> Deref for InverseCorrMatrix<F> {
    type Target = [F];
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<F: Float> DerefMut for InverseCorrMatrix<F> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "Tests")]
mod tests {
    use super::*;
    use crate::{
        test_utils::all_approx_equal,
        types::buffers::NoiseWindowView,
        types::{FilterWeights, WindowSize},
    };

    #[test]
    fn init_p_matrix_works() {
        let n = WindowSize::new(3).unwrap();
        let p_matrix = InverseCorrMatrix::new(n, 10.0);

        let expected = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];

        assert_eq!(*p_matrix, expected);
    }

    #[test]
    fn update_kalman_gain_works() {
        let mut k = KalmanGain {
            inner: vec![0.0; 2].into_boxed_slice(),
        };
        let p = InverseCorrMatrix {
            inner: vec![1.0, 0.0, 0.0, 1.0].into_boxed_slice(),
        };
        let x_n = [2.0, 1.0];

        k.update(&p, &NoiseWindowView::from_chronological(&x_n), 1.0);

        let expected = [1.0 / 6.0, 1.0 / 3.0];

        assert!(all_approx_equal(k.iter(), expected.iter()));
    }

    #[test]
    fn update_p_matrix_works() {
        let mut p = InverseCorrMatrix {
            inner: vec![1.0, 0.0, 0.0, 1.0].into_boxed_slice(),
        };
        let k = KalmanGain {
            inner: vec![1.0 / 6.0, 1.0 / 3.0].into_boxed_slice(),
        };
        let x_n = [2.0, 1.0];

        p.update(&k, &NoiseWindowView::from_chronological(&x_n), 1.0);

        let expected = InverseCorrMatrix {
            inner: vec![5.0 / 6.0, -1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0].into_boxed_slice(),
        };

        assert!(all_approx_equal(p.iter(), expected.iter()));
    }

    #[test]
    fn update_rls_1() {
        let window_size = WindowSize::new(2).unwrap();

        let mut rls = Rls::new(0.5, 1.0, window_size).unwrap();
        let e_n = 2.0;
        let x_n = [-1.0, 1.0];
        let expected = [0.8, -0.8];
        let mut weights = FilterWeights::new(window_size);

        rls.update_step(&mut weights, e_n, NoiseWindowView::from_chronological(&x_n));

        assert!(all_approx_equal(weights.iter(), expected.iter()));
    }

    #[test]
    fn update_rls_2() {
        let window_size = WindowSize::new(2).unwrap();

        let mut rls = Rls::new(1.0, 1.0, window_size).unwrap();
        let e_n = 1.0;
        let x_n = [2.0, 5.0];
        let expected = [5.0 / 30.0, 2.0 / 30.0];
        let mut weights = FilterWeights::new(WindowSize::new(2).unwrap());

        rls.update_step(&mut weights, e_n, NoiseWindowView::from_chronological(&x_n));

        assert!(all_approx_equal(weights.iter(), expected.iter()));
    }

    #[test]
    fn forgetting_factor_range() {
        let p_init_scale = 1.0;
        let window_size = WindowSize::new(8).unwrap();
        Rls::new(0.01, p_init_scale, window_size).unwrap();
        Rls::new(1.0, p_init_scale, window_size).unwrap();

        assert!(matches!(
            Rls::new(0.0, p_init_scale, window_size),
            Err(Error::InvalidForgettingFactorRange)
        ));
        assert!(matches!(
            Rls::new(-1.0, p_init_scale, window_size),
            Err(Error::InvalidForgettingFactorRange)
        ));

        assert!(matches!(
            Rls::new(2.0, p_init_scale, window_size),
            Err(Error::InvalidForgettingFactorRange)
        ));
    }

    #[test]
    fn p_init_scale_range() {
        let good_init_scale = 100.0;
        let window_size = WindowSize::new(8).unwrap();
        Rls::new(0.01, good_init_scale, window_size).unwrap();

        assert!(matches!(
            Rls::new(0.5, 0.0, window_size),
            Err(Error::NonPositivePInitScale)
        ));
        assert!(matches!(
            Rls::new(0.5, -1.0, window_size),
            Err(Error::NonPositivePInitScale)
        ));
    }

    #[test]
    fn window_size_works() {
        let window_size = WindowSize::new(16).unwrap();

        let rls = Rls::new(0.01, 1.0, window_size).unwrap();

        assert_eq!(rls.window_size(), window_size);
    }
}
