use std::cmp::Ordering;
use std::sync::OnceLock;

use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};
use ndarray_linalg::SVD;

use crate::error::{Result, invalid_argument};
use crate::simd::argmin_f32;

pub fn mean_axis0(data: ArrayView2<'_, f32>) -> Array1<f32> {
    let mut mean = Array1::<f32>::zeros(data.ncols());
    for row in data.outer_iter() {
        mean += &row;
    }
    mean /= data.nrows() as f32;
    mean
}

pub fn argmin_slice(values: &[f32]) -> (usize, f32) {
    argmin_f32(values)
}

pub fn pca_quantile_indices(data: ArrayView2<'_, f32>, k: usize) -> Result<Vec<usize>> {
    if data.nrows() < k {
        return Err(invalid_argument(
            "cannot initialize more centers than samples",
        ));
    }

    let mean = mean_axis0(data);
    let mut centered = data.to_owned();
    for mut row in centered.outer_iter_mut() {
        row -= &mean;
    }

    let (_, _, vt_opt) = centered.svd(false, true)?;
    let vt = vt_opt.ok_or_else(|| invalid_argument("svd did not return right singular vectors"))?;
    let principal_axis = vt.row(0).to_owned();
    let scores = centered.dot(&principal_axis);

    let mut order: Vec<usize> = (0..data.nrows()).collect();
    order.sort_by(|&left, &right| {
        scores[left]
            .partial_cmp(&scores[right])
            .unwrap_or(Ordering::Equal)
    });

    let mut used = vec![false; data.nrows()];
    let mut selected = Vec::with_capacity(k);

    for center_idx in 0..k {
        let target_pos = (((center_idx as f64 + 0.5) * data.nrows() as f64 / k as f64).floor()
            as usize)
            .min(data.nrows() - 1);

        let mut cursor = target_pos;
        while cursor < order.len() && used[order[cursor]] {
            cursor += 1;
        }
        if cursor == order.len() {
            cursor = target_pos;
            while used[order[cursor]] && cursor > 0 {
                cursor -= 1;
            }
        }

        let choice = order[cursor];
        used[choice] = true;
        selected.push(choice);
    }

    Ok(selected)
}

pub fn variance_quantile_indices(data: ArrayView2<'_, f32>, k: usize) -> Result<Vec<usize>> {
    if data.nrows() < k {
        return Err(invalid_argument(
            "cannot initialize more centers than samples",
        ));
    }
    if data.ncols() == 0 {
        return Err(invalid_argument("data must have at least one column"));
    }

    let mut means = vec![0.0f64; data.ncols()];
    let mut squared = vec![0.0f64; data.ncols()];
    for row in data.outer_iter() {
        for (feature, &value) in row.iter().enumerate() {
            let value = value as f64;
            means[feature] += value;
            squared[feature] += value * value;
        }
    }
    let inv_rows = 1.0 / data.nrows() as f64;
    let axis = (0..data.ncols())
        .max_by(|&left, &right| {
            let left_mean = means[left] * inv_rows;
            let right_mean = means[right] * inv_rows;
            let left_var = squared[left] * inv_rows - left_mean * left_mean;
            let right_var = squared[right] * inv_rows - right_mean * right_mean;
            left_var.total_cmp(&right_var)
        })
        .unwrap_or(0);

    let mut order: Vec<usize> = (0..data.nrows()).collect();
    order.sort_unstable_by(|&left, &right| data[[left, axis]].total_cmp(&data[[right, axis]]));
    quantile_selection_from_order(order, k, data.nrows())
}

fn quantile_selection_from_order(order: Vec<usize>, k: usize, rows: usize) -> Result<Vec<usize>> {
    let mut used = vec![false; rows];
    let mut selected = Vec::with_capacity(k);

    for center_idx in 0..k {
        let target_pos =
            (((center_idx as f64 + 0.5) * rows as f64 / k as f64).floor() as usize).min(rows - 1);

        let mut cursor = target_pos;
        while cursor < order.len() && used[order[cursor]] {
            cursor += 1;
        }
        if cursor == order.len() {
            cursor = target_pos;
            while used[order[cursor]] && cursor > 0 {
                cursor -= 1;
            }
        }

        let choice = order[cursor];
        used[choice] = true;
        selected.push(choice);
    }

    Ok(selected)
}

pub fn identity(size: usize) -> Array2<f32> {
    let mut matrix = Array2::<f32>::zeros((size, size));
    for idx in 0..size {
        matrix[[idx, idx]] = 1.0;
    }
    matrix
}

pub fn apply_rotation_into(
    data: ArrayView2<'_, f32>,
    rotation: ArrayView2<'_, f32>,
    mut output: ArrayViewMut2<'_, f32>,
) -> Result<()> {
    if data.ncols() != rotation.nrows() || rotation.nrows() != rotation.ncols() {
        return Err(invalid_argument(
            "rotation must be square and match the input dimensionality",
        ));
    }
    if output.nrows() != data.nrows() || output.ncols() != rotation.ncols() {
        return Err(invalid_argument(
            "rotation output must match the rotated matrix shape",
        ));
    }
    general_mat_mul(1.0, &data, &rotation, 0.0, &mut output);
    Ok(())
}

pub fn apply_rotation(
    data: ArrayView2<'_, f32>,
    rotation: ArrayView2<'_, f32>,
) -> Result<Array2<f32>> {
    let mut output = Array2::<f32>::zeros((data.nrows(), rotation.ncols()));
    apply_rotation_into(data, rotation, output.view_mut())?;
    Ok(output)
}

pub fn orthogonal_procrustes(
    source: ArrayView2<'_, f32>,
    target: ArrayView2<'_, f32>,
) -> Result<Array2<f32>> {
    if source.nrows() != target.nrows() || source.ncols() != target.ncols() {
        return Err(invalid_argument(
            "orthogonal procrustes inputs must have matching shapes",
        ));
    }
    let cross = source.t().dot(&target);
    let (u_opt, _, vt_opt) = cross.svd(true, true)?;
    let u = u_opt.ok_or_else(|| invalid_argument("svd did not return left singular vectors"))?;
    let vt = vt_opt.ok_or_else(|| invalid_argument("svd did not return right singular vectors"))?;
    Ok(u.dot(&vt))
}

pub fn recommended_batch_rows(dim: usize, target_mebibytes: usize) -> usize {
    let bytes_per_row = dim.saturating_mul(std::mem::size_of::<f32>());
    if bytes_per_row == 0 {
        return 256;
    }
    let target_bytes = target_mebibytes.saturating_mul(1024 * 1024);
    (target_bytes / bytes_per_row).clamp(256, 32_768)
}

pub fn rotation_batch_mib(default_target: usize) -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    OVERRIDE
        .get_or_init(|| {
            std::env::var("CLOSTERA_ROTATION_BATCH_MIB")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&value| value > 0)
        })
        .unwrap_or(default_target)
}
