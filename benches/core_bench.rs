use _clostera::{PqKMeans, ProductQuantizer};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use ndarray::Array2;

fn synthetic_vectors(clusters: usize, points_per_cluster: usize, dim: usize) -> Array2<f32> {
    let mut data = Vec::with_capacity(clusters * points_per_cluster * dim);
    for cluster in 0..clusters {
        for point in 0..points_per_cluster {
            for feature in 0..dim {
                let base = cluster as f32 * 4.0;
                let pattern = ((point * 11 + feature * 7 + cluster * 13) % 100) as f32 / 500.0;
                data.push(base + feature as f32 * 0.01 + pattern);
            }
        }
    }
    Array2::from_shape_vec((clusters * points_per_cluster, dim), data).unwrap()
}

fn mixed_vectors(
    clusters: usize,
    points_per_cluster: usize,
    dim: usize,
    block_size: usize,
) -> Array2<f32> {
    let mut centers = vec![0.0f32; clusters * dim];
    let num_blocks = dim / block_size;
    for cluster in 0..clusters {
        for block in 0..num_blocks {
            if (cluster * 17 + block * 11) % 5 == 0 {
                let start = cluster * dim + block * block_size;
                for offset in 0..block_size {
                    centers[start + offset] =
                        (((cluster + 3) * (block + 5) * (offset + 7)) % 23) as f32 / 4.0;
                }
            }
        }
    }

    let mut data = Vec::with_capacity(clusters * points_per_cluster * dim);
    for cluster in 0..clusters {
        let center = &centers[cluster * dim..(cluster + 1) * dim];
        for point in 0..points_per_cluster {
            for feature in 0..dim {
                let noise = ((point * 13 + feature * 7 + cluster * 19) % 100) as f32 / 600.0;
                data.push(center[feature] + noise);
            }
        }
    }

    let mut matrix = Array2::from_shape_vec((clusters * points_per_cluster, dim), data).unwrap();
    let scale = std::f32::consts::FRAC_1_SQRT_2;
    let mut step = 1;
    while step < dim {
        let rows = matrix.nrows();
        let groups = dim / (2 * step);
        let raw = matrix.as_slice_mut().unwrap();
        for row in 0..rows {
            let row_offset = row * dim;
            for group in 0..groups {
                let base = row_offset + group * 2 * step;
                for offset in 0..step {
                    let left_idx = base + offset;
                    let right_idx = base + step + offset;
                    let left = raw[left_idx];
                    let right = raw[right_idx];
                    raw[left_idx] = (left + right) * scale;
                    raw[right_idx] = (left - right) * scale;
                }
            }
        }
        step *= 2;
    }

    matrix
}

fn criterion_benchmark(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("clostera");
    for rows in [8_000usize, 20_000usize] {
        let vectors = synthetic_vectors(8, rows / 8, 64);
        let train = vectors.slice(ndarray::s![..4_096, ..]).to_owned();

        let mut encoder = ProductQuantizer::new(8, 32, 8, 0, 0).unwrap();
        encoder.fit(train.view()).unwrap();
        let codes = encoder.encode(vectors.view()).unwrap();

        group.bench_with_input(BenchmarkId::new("encode", rows), &rows, |bench, _| {
            bench.iter(|| {
                encoder.encode(vectors.view()).unwrap();
            });
        });

        group.bench_with_input(BenchmarkId::new("cluster", rows), &rows, |bench, _| {
            bench.iter(|| {
                let mut clusterer = PqKMeans::new(
                    encoder.codewords().unwrap().to_owned(),
                    8,
                    8,
                    0,
                    false,
                    1 << 26,
                )
                .unwrap();
                clusterer.fit(codes.view()).unwrap();
            });
        });
    }

    let opq_vectors = mixed_vectors(8, 1_500, 256, 8);
    let opq_train = opq_vectors.slice(ndarray::s![..4_096, ..]).to_owned();
    let mut opq_encoder = ProductQuantizer::new(16, 32, 6, 0, 3).unwrap();
    opq_encoder.fit(opq_train.view()).unwrap();

    group.bench_function("opq_encode/12000", |bench| {
        bench.iter(|| {
            opq_encoder.encode(opq_vectors.view()).unwrap();
        });
    });

    group.bench_function("opq_fit/4096", |bench| {
        bench.iter(|| {
            let mut encoder = ProductQuantizer::new(16, 32, 6, 0, 3).unwrap();
            encoder.fit(opq_train.view()).unwrap();
        });
    });
    group.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
