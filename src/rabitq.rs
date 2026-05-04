#![allow(dead_code)]

use crate::error::{Result, invalid_argument};

#[derive(Clone, Debug)]
pub(crate) struct ExtendedRabitqPrototypeCodes {
    rows: usize,
    dim: usize,
    bits: u8,
    levels: u8,
    packed: Vec<u8>,
    norms: Vec<f32>,
}

impl ExtendedRabitqPrototypeCodes {
    pub(crate) fn encode(data: &[f32], rows: usize, dim: usize, bits: u8) -> Result<Self> {
        if rows == 0 {
            return Err(invalid_argument("RaBitQ prototype input must contain rows"));
        }
        if dim == 0 {
            return Err(invalid_argument(
                "RaBitQ prototype dimensionality must be positive",
            ));
        }
        if data.len() != rows * dim {
            return Err(invalid_argument(
                "RaBitQ prototype input length does not match shape",
            ));
        }
        if !(1..=7).contains(&bits) {
            return Err(invalid_argument(
                "RaBitQ prototype bits must be in the range [1, 7]",
            ));
        }

        let levels = ((1u16 << bits) - 1) as u8;
        let total_codes = rows * dim;
        let packed_len = (total_codes * bits as usize).div_ceil(8);
        let mut packed = vec![0u8; packed_len];
        let mut norms = vec![0.0f32; rows];

        for row in 0..rows {
            let vector = &data[row * dim..(row + 1) * dim];
            let norm_sq = vector.iter().map(|value| value * value).sum::<f32>();
            let norm = norm_sq.sqrt();
            norms[row] = norm;
            let inv_norm = if norm > f32::EPSILON {
                norm.recip()
            } else {
                0.0
            };
            for d in 0..dim {
                let unit = (vector[d] * inv_norm).clamp(-1.0, 1.0);
                let quantized = (((unit + 1.0) * 0.5) * levels as f32).round() as u32;
                pack_bits(&mut packed, row * dim + d, bits, quantized);
            }
        }

        Ok(Self {
            rows,
            dim,
            bits,
            levels,
            packed,
            norms,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn bits(&self) -> u8 {
        self.bits
    }

    pub(crate) fn decoded_unit_value(&self, row: usize, dim: usize) -> f32 {
        let quantized = unpack_bits(&self.packed, row * self.dim + dim, self.bits);
        (quantized as f32 / self.levels as f32) * 2.0 - 1.0
    }

    pub(crate) fn decode_row_into(&self, row: usize, output: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(invalid_argument("RaBitQ prototype row is out of range"));
        }
        if output.len() != self.dim {
            return Err(invalid_argument(
                "RaBitQ prototype decode output length does not match dim",
            ));
        }
        let norm = self.norms[row];
        for (d, value) in output.iter_mut().enumerate() {
            *value = self.decoded_unit_value(row, d) * norm;
        }
        Ok(())
    }

    pub(crate) fn approximate_dot_with_unit_query(&self, row: usize, query_unit: &[f32]) -> f32 {
        debug_assert_eq!(query_unit.len(), self.dim);
        let mut dot = 0.0f32;
        for (d, &query_value) in query_unit.iter().enumerate() {
            dot += self.decoded_unit_value(row, d) * query_value;
        }
        dot * self.norms[row]
    }

    pub(crate) fn approximate_l2_distance(&self, row: usize, query: &[f32]) -> f32 {
        debug_assert_eq!(query.len(), self.dim);
        let query_norm_sq = query.iter().map(|value| value * value).sum::<f32>();
        let query_norm = query_norm_sq.sqrt();
        if query_norm <= f32::EPSILON {
            return self.norms[row] * self.norms[row];
        }
        let mut dot_unit = 0.0f32;
        for (d, &query_value) in query.iter().enumerate() {
            dot_unit += self.decoded_unit_value(row, d) * (query_value / query_norm);
        }
        let dot = dot_unit * self.norms[row] * query_norm;
        (self.norms[row] * self.norms[row] + query_norm_sq - 2.0 * dot).max(0.0)
    }
}

fn pack_bits(output: &mut [u8], index: usize, bits: u8, value: u32) {
    let bit_offset = index * bits as usize;
    let byte_offset = bit_offset / 8;
    let shift = bit_offset % 8;
    let mask = (1u32 << bits) - 1;
    let value = value & mask;
    let combined = value << shift;
    output[byte_offset] |= combined as u8;
    if shift + bits as usize > 8 {
        output[byte_offset + 1] |= (combined >> 8) as u8;
    }
}

fn unpack_bits(input: &[u8], index: usize, bits: u8) -> u32 {
    let bit_offset = index * bits as usize;
    let byte_offset = bit_offset / 8;
    let shift = bit_offset % 8;
    let mut combined = input[byte_offset] as u32;
    if shift + bits as usize > 8 {
        combined |= (input[byte_offset + 1] as u32) << 8;
    }
    (combined >> shift) & ((1u32 << bits) - 1)
}

#[cfg(test)]
mod tests {
    use super::ExtendedRabitqPrototypeCodes;

    #[test]
    fn prototype_round_trips_shape_and_bit_width() {
        let rows = 11;
        let dim = 9;
        let values: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 17 + 3) % 101) as f32 / 23.0 - 2.0)
            .collect();
        let codes = ExtendedRabitqPrototypeCodes::encode(&values, rows, dim, 4).unwrap();
        assert_eq!(codes.rows(), rows);
        assert_eq!(codes.dim(), dim);
        assert_eq!(codes.bits(), 4);

        let mut decoded = vec![0.0f32; dim];
        codes.decode_row_into(3, &mut decoded).unwrap();
        assert!(decoded.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn prototype_more_bits_reduce_reconstruction_error() {
        let rows = 31;
        let dim = 13;
        let values: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 29 + 7) % 127) as f32 / 17.0 - 3.0)
            .collect();
        let one_bit = ExtendedRabitqPrototypeCodes::encode(&values, rows, dim, 1).unwrap();
        let four_bit = ExtendedRabitqPrototypeCodes::encode(&values, rows, dim, 4).unwrap();
        let mut decoded = vec![0.0f32; dim];
        let mut one_bit_error = 0.0f32;
        let mut four_bit_error = 0.0f32;

        for row in 0..rows {
            one_bit.decode_row_into(row, &mut decoded).unwrap();
            for d in 0..dim {
                let diff = decoded[d] - values[row * dim + d];
                one_bit_error += diff * diff;
            }
            four_bit.decode_row_into(row, &mut decoded).unwrap();
            for d in 0..dim {
                let diff = decoded[d] - values[row * dim + d];
                four_bit_error += diff * diff;
            }
        }

        assert!(four_bit_error < one_bit_error);
    }

    #[test]
    fn prototype_approximate_l2_is_finite() {
        let rows = 7;
        let dim = 8;
        let values: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 11 + 5) % 71) as f32 / 19.0 - 1.5)
            .collect();
        let query: Vec<f32> = (0..dim)
            .map(|idx| ((idx * 13 + 2) % 37) as f32 / 11.0 - 1.0)
            .collect();
        let codes = ExtendedRabitqPrototypeCodes::encode(&values, rows, dim, 4).unwrap();
        for row in 0..rows {
            assert!(codes.approximate_l2_distance(row, &query).is_finite());
        }
    }
}
