use std::sync::OnceLock;

use rayon::prelude::*;

use crate::error::{Result, invalid_argument};

const FLASH_ASSIGN_CHUNK_ROWS: usize = 128;
const FLASH_ASSIGN_CLUSTER_TILE: usize = 8;

pub(crate) fn flash_exact_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CLOSTERA_FLASH_EXACT")
            .or_else(|_| std::env::var("CLOSTERA_EXACT_ASSIGNMENT"))
            .map(|value| {
                matches!(
                    value
                        .to_ascii_lowercase()
                        .replace('-', "")
                        .replace('_', "")
                        .as_str(),
                    "1" | "true" | "yes" | "on" | "auto" | "flash" | "flashassign"
                )
            })
            .unwrap_or(false)
    })
}

pub(crate) fn assign_l2_flash_into(
    vectors: &[f32],
    centers: &[f32],
    rows: usize,
    dim: usize,
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) -> Result<()> {
    if dim == 0 {
        return Err(invalid_argument("vector dimensionality must be positive"));
    }
    if k == 0 {
        return Err(invalid_argument("k must be greater than zero"));
    }
    if vectors.len() != rows * dim {
        return Err(invalid_argument(
            "input vector matrix length does not match shape",
        ));
    }
    if centers.len() != k * dim {
        return Err(invalid_argument(
            "center matrix length does not match shape",
        ));
    }
    if labels.len() != rows || distances.len() != rows {
        return Err(invalid_argument(
            "assignment output length does not match rows",
        ));
    }

    labels
        .par_chunks_mut(FLASH_ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(FLASH_ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let row_start = chunk_idx * FLASH_ASSIGN_CHUNK_ROWS;
            for lane in 0..label_chunk.len() {
                let row = &vectors[(row_start + lane) * dim..(row_start + lane + 1) * dim];
                let (label, distance) = assign_one(row, centers, dim, k);
                label_chunk[lane] = label;
                distance_chunk[lane] = distance;
            }
        });
    Ok(())
}

#[inline]
fn assign_one(row: &[f32], centers: &[f32], dim: usize, k: usize) -> (usize, f32) {
    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let mut accum = [0.0f32; FLASH_ASSIGN_CLUSTER_TILE];

    for cluster_base in (0..k).step_by(FLASH_ASSIGN_CLUSTER_TILE) {
        let active = (k - cluster_base).min(FLASH_ASSIGN_CLUSTER_TILE);
        accum[..active].fill(0.0);

        for d in 0..dim {
            let value = row[d];
            for local in 0..active {
                let center_value = centers[(cluster_base + local) * dim + d];
                let diff = value - center_value;
                accum[local] += diff * diff;
            }
        }

        for (local, &distance) in accum[..active].iter().enumerate() {
            let cluster = cluster_base + local;
            if distance < best_distance || (distance == best_distance && cluster < best_label) {
                best_distance = distance;
                best_label = cluster;
            }
        }
    }

    (best_label, best_distance)
}

#[cfg(test)]
mod tests {
    use super::assign_l2_flash_into;

    #[test]
    fn flash_assign_matches_scalar_reference() {
        let rows = 131;
        let dim = 19;
        let k = 17;
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 17 + 5) % 101) as f32 / 29.0)
            .collect();
        let centers: Vec<f32> = (0..k * dim)
            .map(|idx| ((idx * 11 + 3) % 89) as f32 / 31.0)
            .collect();
        let mut labels = vec![0usize; rows];
        let mut distances = vec![0.0f32; rows];
        assign_l2_flash_into(
            &vectors,
            &centers,
            rows,
            dim,
            k,
            &mut labels,
            &mut distances,
        )
        .unwrap();

        for row_idx in 0..rows {
            let row = &vectors[row_idx * dim..(row_idx + 1) * dim];
            let mut best_label = 0usize;
            let mut best_distance = f32::INFINITY;
            for cluster in 0..k {
                let center = &centers[cluster * dim..(cluster + 1) * dim];
                let mut distance = 0.0;
                for d in 0..dim {
                    let diff = row[d] - center[d];
                    distance += diff * diff;
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_label = cluster;
                }
            }
            assert_eq!(labels[row_idx], best_label);
            assert!((distances[row_idx] - best_distance).abs() < 1.0e-5);
        }
    }
}
