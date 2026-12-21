use std::ops::Deref;

use crate::types::Float;

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OutputSignal<F: Float> {
    samples: Vec<F>,
}
impl<F: Float> OutputSignal<F> {
    pub fn zeroed(len: usize) -> Self {
        OutputSignal {
            samples: vec![F::zero(); len],
        }
    }

    pub fn as_slice(&self) -> &[F] {
        &self.samples
    }

    pub fn as_mut_slice(&mut self) -> &mut [F] {
        &mut self.samples
    }
}
impl<F: Float> From<OutputSignal<F>> for Vec<F> {
    fn from(value: OutputSignal<F>) -> Self {
        value.samples
    }
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OutputSample<F: Float>(pub F);
impl<F: Float> Deref for OutputSample<F> {
    type Target = F;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
