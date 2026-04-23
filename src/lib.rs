#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod autok;
mod error;
mod math;
mod pq;
mod pqkmeans;
mod simd;
pub use crate::pq::ProductQuantizer;
pub use crate::pqkmeans::PqKMeans;

#[cfg(feature = "python")]
mod python_bindings;
