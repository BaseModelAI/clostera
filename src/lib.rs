#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod autok;
mod error;
mod math;
mod pdx;
mod pq;
mod pq4;
mod pqkmeans;
mod simd;
pub use crate::pq::ProductQuantizer;
pub use crate::pqkmeans::{InitMethod, PqKMeans};

#[cfg(feature = "python")]
mod python_bindings;
