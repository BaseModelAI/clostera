use rayon::prelude::*;

use crate::error::{Result, invalid_argument};

pub(crate) const PQ4_BLOCK_ROWS: usize = 32;

#[derive(Clone, Debug)]
pub(crate) struct PackedPq4Codes {
    rows: usize,
    num_subquantizers: usize,
    pair_count: usize,
    data: Vec<u8>,
}

impl PackedPq4Codes {
    pub(crate) fn pack(codes: &[u8], rows: usize, num_subquantizers: usize) -> Result<Self> {
        let expected = rows
            .checked_mul(num_subquantizers)
            .ok_or_else(|| invalid_argument("PQ4 code shape overflows usize"))?;
        if codes.len() != expected {
            return Err(invalid_argument(
                "PQ4 code matrix length does not match shape",
            ));
        }
        let pair_count = num_subquantizers.div_ceil(2);
        let blocks = rows.div_ceil(PQ4_BLOCK_ROWS);
        let mut data = vec![0u8; blocks * pair_count * PQ4_BLOCK_ROWS];

        for row in 0..rows {
            let source = &codes[row * num_subquantizers..(row + 1) * num_subquantizers];
            let block = row / PQ4_BLOCK_ROWS;
            let lane = row % PQ4_BLOCK_ROWS;
            for pair in 0..pair_count {
                let left_idx = pair * 2;
                let left = source[left_idx];
                if left >= 16 {
                    return Err(invalid_argument("PQ4 packing requires codebook_size <= 16"));
                }
                let right = if left_idx + 1 < num_subquantizers {
                    let value = source[left_idx + 1];
                    if value >= 16 {
                        return Err(invalid_argument("PQ4 packing requires codebook_size <= 16"));
                    }
                    value
                } else {
                    0
                };
                data[Self::offset(pair_count, block, pair, lane)] = left | (right << 4);
            }
        }

        Ok(Self {
            rows,
            num_subquantizers,
            pair_count,
            data,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn num_subquantizers(&self) -> usize {
        self.num_subquantizers
    }

    pub(crate) fn pair_count(&self) -> usize {
        self.pair_count
    }

    #[inline]
    fn offset(pair_count: usize, block: usize, pair: usize, lane: usize) -> usize {
        (block * pair_count + pair) * PQ4_BLOCK_ROWS + lane
    }

    #[inline]
    pub(crate) fn byte(&self, block: usize, pair: usize, lane: usize) -> u8 {
        self.data[Self::offset(self.pair_count, block, pair, lane)]
    }

    #[cfg(test)]
    fn code_at(&self, row: usize, subquantizer: usize) -> u8 {
        let block = row / PQ4_BLOCK_ROWS;
        let lane = row % PQ4_BLOCK_ROWS;
        let byte = self.byte(block, subquantizer / 2, lane);
        if subquantizer % 2 == 0 {
            byte & 0x0f
        } else {
            byte >> 4
        }
    }
}

pub(crate) fn assign_pq4_lookup(
    packed: &PackedPq4Codes,
    lookup_tables: &[f32],
    k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let rows = packed.rows;
    let num_subquantizers = packed.num_subquantizers;
    let pair_count = packed.pair_count;
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];

    labels
        .par_chunks_mut(PQ4_BLOCK_ROWS)
        .zip(distances.par_chunks_mut(PQ4_BLOCK_ROWS))
        .enumerate()
        .for_each(|(block, (label_block, distance_block))| {
            for lane in 0..label_block.len() {
                let mut best_cluster = 0usize;
                let mut best_distance = f32::INFINITY;
                for cluster in 0..k {
                    let mut distance = 0.0f32;
                    for pair in 0..pair_count {
                        let byte = packed.byte(block, pair, lane);
                        let left_subspace = pair * 2;
                        let left_code = (byte & 0x0f) as usize;
                        let left_offset = (left_subspace * 16 + left_code) * k + cluster;
                        distance += lookup_tables[left_offset];

                        let right_subspace = left_subspace + 1;
                        if right_subspace < num_subquantizers {
                            let right_code = (byte >> 4) as usize;
                            let right_offset = (right_subspace * 16 + right_code) * k + cluster;
                            distance += lookup_tables[right_offset];
                        }
                    }
                    if distance < best_distance {
                        best_distance = distance;
                        best_cluster = cluster;
                    }
                }
                label_block[lane] = best_cluster;
                distance_block[lane] = best_distance;
            }
        });

    (labels, distances)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_assign(
        codes: &[u8],
        lookup_tables: &[f32],
        rows: usize,
        num_subquantizers: usize,
        k: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut labels = vec![0usize; rows];
        let mut distances = vec![0.0f32; rows];
        for row in 0..rows {
            let code_row = &codes[row * num_subquantizers..(row + 1) * num_subquantizers];
            let mut best_cluster = 0usize;
            let mut best_distance = f32::INFINITY;
            for cluster in 0..k {
                let mut distance = 0.0f32;
                for subspace in 0..num_subquantizers {
                    let code = code_row[subspace] as usize;
                    distance += lookup_tables[(subspace * 16 + code) * k + cluster];
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }
            labels[row] = best_cluster;
            distances[row] = best_distance;
        }
        (labels, distances)
    }

    #[test]
    fn pack_round_trips_odd_and_partial_blocks() {
        let rows = 35;
        let num_subquantizers = 5;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| (idx % 16) as u8)
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        assert_eq!(packed.rows(), rows);
        assert_eq!(packed.num_subquantizers(), num_subquantizers);
        for row in 0..rows {
            for subspace in 0..num_subquantizers {
                assert_eq!(
                    packed.code_at(row, subspace),
                    codes[row * num_subquantizers + subspace]
                );
            }
        }
    }

    #[test]
    fn pack_rejects_non_pq4_codes() {
        let error = PackedPq4Codes::pack(&[0, 1, 16, 3], 2, 2).unwrap_err();
        assert!(error.to_string().contains("PQ4"));
    }

    #[test]
    fn packed_lookup_assignment_matches_scalar_reference() {
        let rows = 43;
        let num_subquantizers = 7;
        let k = 6;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 7 + 3) % 16) as u8)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| ((idx * 13 + 5) % 97) as f32 * 0.25)
            .collect();

        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        assert_eq!(
            assign_pq4_lookup(&packed, &lookup_tables, k),
            scalar_assign(&codes, &lookup_tables, rows, num_subquantizers, k)
        );
    }
}
