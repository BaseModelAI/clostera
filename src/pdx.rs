use std::sync::OnceLock;

use rayon::prelude::*;

use crate::error::{Result, invalid_argument};

pub(crate) const PDX_BLOCK_ROWS: usize = 64;

#[derive(Clone, Debug)]
pub(crate) struct PdxMatrix {
    rows: usize,
    dim: usize,
    blocks: Vec<f32>,
}

impl PdxMatrix {
    pub(crate) fn from_row_major(row_major: &[f32], rows: usize, dim: usize) -> Result<Self> {
        if rows == 0 {
            return Err(invalid_argument("PDX matrix must contain at least one row"));
        }
        if dim == 0 {
            return Err(invalid_argument(
                "PDX matrix dimensionality must be positive",
            ));
        }
        if row_major.len() != rows * dim {
            return Err(invalid_argument(
                "row-major matrix length does not match shape",
            ));
        }

        let block_count = rows.div_ceil(PDX_BLOCK_ROWS);
        let block_len = dim * PDX_BLOCK_ROWS;
        let mut blocks = vec![0.0f32; block_count * block_len];
        blocks
            .par_chunks_mut(block_len)
            .enumerate()
            .for_each(|(block_idx, block)| {
                let first_row = block_idx * PDX_BLOCK_ROWS;
                let block_rows = (rows - first_row).min(PDX_BLOCK_ROWS);
                for d in 0..dim {
                    let target = &mut block[d * PDX_BLOCK_ROWS..(d + 1) * PDX_BLOCK_ROWS];
                    for lane in 0..block_rows {
                        target[lane] = row_major[(first_row + lane) * dim + d];
                    }
                }
            });

        Ok(Self { rows, dim, blocks })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn assign_l2_into(
        &self,
        centers: &[f32],
        k: usize,
        labels: &mut [usize],
        distances: &mut [f32],
    ) -> Result<()> {
        if k == 0 {
            return Err(invalid_argument("k must be greater than zero"));
        }
        if centers.len() != k * self.dim {
            return Err(invalid_argument(
                "center matrix length does not match PDX shape",
            ));
        }
        if labels.len() != self.rows || distances.len() != self.rows {
            return Err(invalid_argument(
                "assignment output length does not match PDX rows",
            ));
        }

        let block_len = self.dim * PDX_BLOCK_ROWS;
        labels
            .par_chunks_mut(PDX_BLOCK_ROWS)
            .zip(distances.par_chunks_mut(PDX_BLOCK_ROWS))
            .enumerate()
            .try_for_each(|(block_idx, (label_block, distance_block))| -> Result<()> {
                let block = &self.blocks[block_idx * block_len..(block_idx + 1) * block_len];
                let rows = label_block.len();
                let mut best_labels = [0usize; PDX_BLOCK_ROWS];
                let mut best_distances = [f32::INFINITY; PDX_BLOCK_ROWS];
                let mut current_distances = [0.0f32; PDX_BLOCK_ROWS];

                for cluster in 0..k {
                    current_distances[..rows].fill(0.0);
                    let center = &centers[cluster * self.dim..(cluster + 1) * self.dim];
                    for d in 0..self.dim {
                        let center_value = center[d];
                        let values = &block[d * PDX_BLOCK_ROWS..d * PDX_BLOCK_ROWS + rows];
                        for lane in 0..rows {
                            let diff = values[lane] - center_value;
                            current_distances[lane] += diff * diff;
                        }
                    }

                    for lane in 0..rows {
                        let distance = current_distances[lane];
                        if distance < best_distances[lane] {
                            best_distances[lane] = distance;
                            best_labels[lane] = cluster;
                        }
                    }
                }

                label_block.copy_from_slice(&best_labels[..rows]);
                distance_block.copy_from_slice(&best_distances[..rows]);
                Ok(())
            })?;
        Ok(())
    }

    pub(crate) fn assign_l2_pruned_into(
        &self,
        centers: &[f32],
        k: usize,
        labels: &mut [usize],
        distances: &mut [f32],
    ) -> Result<()> {
        if k == 0 {
            return Err(invalid_argument("k must be greater than zero"));
        }
        if centers.len() != k * self.dim {
            return Err(invalid_argument(
                "center matrix length does not match PDX shape",
            ));
        }
        if labels.len() != self.rows || distances.len() != self.rows {
            return Err(invalid_argument(
                "assignment output length does not match PDX rows",
            ));
        }

        let block_len = self.dim * PDX_BLOCK_ROWS;
        labels
            .par_chunks_mut(PDX_BLOCK_ROWS)
            .zip(distances.par_chunks_mut(PDX_BLOCK_ROWS))
            .enumerate()
            .try_for_each(|(block_idx, (label_block, distance_block))| -> Result<()> {
                let block = &self.blocks[block_idx * block_len..(block_idx + 1) * block_len];
                let rows = label_block.len();
                let mut best_labels = [0usize; PDX_BLOCK_ROWS];
                let mut best_distances = [f32::INFINITY; PDX_BLOCK_ROWS];
                let mut current_distances = [0.0f32; PDX_BLOCK_ROWS];
                let mut active = [false; PDX_BLOCK_ROWS];

                for cluster in 0..k {
                    current_distances[..rows].fill(0.0);
                    active[..rows].fill(true);
                    let mut active_count = rows;
                    let center = &centers[cluster * self.dim..(cluster + 1) * self.dim];
                    for d in 0..self.dim {
                        let center_value = center[d];
                        let values = &block[d * PDX_BLOCK_ROWS..d * PDX_BLOCK_ROWS + rows];
                        for lane in 0..rows {
                            if !active[lane] {
                                continue;
                            }
                            let diff = values[lane] - center_value;
                            let distance = current_distances[lane] + diff * diff;
                            current_distances[lane] = distance;
                            if distance >= best_distances[lane] {
                                active[lane] = false;
                                active_count -= 1;
                            }
                        }
                        if active_count == 0 {
                            break;
                        }
                    }

                    for lane in 0..rows {
                        let distance = current_distances[lane];
                        if distance < best_distances[lane] {
                            best_distances[lane] = distance;
                            best_labels[lane] = cluster;
                        }
                    }
                }

                label_block.copy_from_slice(&best_labels[..rows]);
                distance_block.copy_from_slice(&best_distances[..rows]);
                Ok(())
            })?;
        Ok(())
    }
}

pub(crate) fn pdx_exact_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CLOSTERA_PDX_EXACT")
            .map(|value| {
                matches!(
                    value
                        .to_ascii_lowercase()
                        .replace('-', "")
                        .replace('_', "")
                        .as_str(),
                    "1" | "true" | "yes" | "on" | "auto"
                )
            })
            .unwrap_or(false)
    })
}

pub(crate) fn pdx_pruning_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CLOSTERA_PDX_PRUNE")
            .or_else(|_| std::env::var("CLOSTERA_DIM_PRUNE"))
            .map(|value| {
                matches!(
                    value
                        .to_ascii_lowercase()
                        .replace('-', "")
                        .replace('_', "")
                        .as_str(),
                    "1" | "true" | "yes" | "on" | "auto" | "pdx"
                )
            })
            .unwrap_or(false)
    })
}

#[cfg(test)]
mod tests {
    use super::PdxMatrix;

    fn row_major_assign(
        vectors: &[f32],
        centers: &[f32],
        rows: usize,
        dim: usize,
        k: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut labels = vec![0usize; rows];
        let mut distances = vec![0.0f32; rows];
        for row in 0..rows {
            let vector = &vectors[row * dim..(row + 1) * dim];
            let mut best_label = 0usize;
            let mut best_distance = f32::INFINITY;
            for cluster in 0..k {
                let center = &centers[cluster * dim..(cluster + 1) * dim];
                let mut distance = 0.0f32;
                for d in 0..dim {
                    let diff = vector[d] - center[d];
                    distance += diff * diff;
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_label = cluster;
                }
            }
            labels[row] = best_label;
            distances[row] = best_distance;
        }
        (labels, distances)
    }

    #[test]
    fn pdx_exact_assignment_matches_row_major_reference() {
        let rows = 149;
        let dim = 17;
        let k = 11;
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 13 + 7) % 97) as f32 / 19.0)
            .collect();
        let centers: Vec<f32> = (0..k * dim)
            .map(|idx| ((idx * 11 + 3) % 89) as f32 / 23.0)
            .collect();
        let pdx = PdxMatrix::from_row_major(&vectors, rows, dim).unwrap();
        assert_eq!(pdx.rows(), rows);
        assert_eq!(pdx.dim(), dim);

        let mut pdx_labels = vec![0usize; rows];
        let mut pdx_distances = vec![0.0f32; rows];
        pdx.assign_l2_into(&centers, k, &mut pdx_labels, &mut pdx_distances)
            .unwrap();

        let (labels, distances) = row_major_assign(&vectors, &centers, rows, dim, k);
        assert_eq!(pdx_labels, labels);
        for (left, right) in pdx_distances.iter().zip(distances.iter()) {
            assert!((left - right).abs() < 1.0e-5);
        }
    }

    #[test]
    fn pdx_pruned_assignment_matches_unpruned_assignment() {
        let rows = 141;
        let dim = 23;
        let k = 13;
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 19 + 11) % 109) as f32 / 17.0)
            .collect();
        let centers: Vec<f32> = (0..k * dim)
            .map(|idx| ((idx * 23 + 7) % 103) as f32 / 13.0)
            .collect();
        let pdx = PdxMatrix::from_row_major(&vectors, rows, dim).unwrap();

        let mut labels = vec![0usize; rows];
        let mut distances = vec![0.0f32; rows];
        pdx.assign_l2_into(&centers, k, &mut labels, &mut distances)
            .unwrap();

        let mut pruned_labels = vec![0usize; rows];
        let mut pruned_distances = vec![0.0f32; rows];
        pdx.assign_l2_pruned_into(&centers, k, &mut pruned_labels, &mut pruned_distances)
            .unwrap();

        assert_eq!(pruned_labels, labels);
        for (left, right) in pruned_distances.iter().zip(distances.iter()) {
            assert!((left - right).abs() < 1.0e-5);
        }
    }
}
