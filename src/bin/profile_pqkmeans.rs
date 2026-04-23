use std::env;
use std::time::Instant;

use _clostera::{PqKMeans, ProductQuantizer};
use ndarray::Array2;

struct Config {
    rows: usize,
    dim: usize,
    dataset_clusters: usize,
    k: usize,
    train_rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    pq_iterations: usize,
    cluster_iterations: usize,
    cluster_repeats: usize,
    seed: u64,
    lookup_table_bytes: usize,
    block_size: usize,
    noise_scale: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            rows: 200_000,
            dim: 2_048,
            dataset_clusters: 64,
            k: 64,
            train_rows: 32_768,
            num_subquantizers: 64,
            codebook_size: 64,
            pq_iterations: 6,
            cluster_iterations: 4,
            cluster_repeats: 3,
            seed: 11,
            lookup_table_bytes: 1 << 30,
            block_size: 32,
            noise_scale: 0.18,
        }
    }
}

fn parse_args() -> Result<Config, String> {
    let mut config = Config::default();
    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--rows" => {
                config.rows = value
                    .parse()
                    .map_err(|_| format!("invalid rows: {value}"))?
            }
            "--dim" => config.dim = value.parse().map_err(|_| format!("invalid dim: {value}"))?,
            "--dataset-clusters" => {
                config.dataset_clusters = value
                    .parse()
                    .map_err(|_| format!("invalid dataset clusters: {value}"))?
            }
            "--k" => config.k = value.parse().map_err(|_| format!("invalid k: {value}"))?,
            "--train-rows" => {
                config.train_rows = value
                    .parse()
                    .map_err(|_| format!("invalid train rows: {value}"))?
            }
            "--num-subquantizers" => {
                config.num_subquantizers = value
                    .parse()
                    .map_err(|_| format!("invalid num_subquantizers: {value}"))?
            }
            "--codebook-size" => {
                config.codebook_size = value
                    .parse()
                    .map_err(|_| format!("invalid codebook_size: {value}"))?
            }
            "--pq-iterations" => {
                config.pq_iterations = value
                    .parse()
                    .map_err(|_| format!("invalid pq_iterations: {value}"))?
            }
            "--cluster-iterations" => {
                config.cluster_iterations = value
                    .parse()
                    .map_err(|_| format!("invalid cluster_iterations: {value}"))?
            }
            "--cluster-repeats" => {
                config.cluster_repeats = value
                    .parse()
                    .map_err(|_| format!("invalid cluster_repeats: {value}"))?
            }
            "--seed" => {
                config.seed = value
                    .parse()
                    .map_err(|_| format!("invalid seed: {value}"))?
            }
            "--lookup-table-bytes" => {
                config.lookup_table_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid lookup table bytes: {value}"))?
            }
            "--block-size" => {
                config.block_size = value
                    .parse()
                    .map_err(|_| format!("invalid block size: {value}"))?
            }
            "--noise-scale" => {
                config.noise_scale = value
                    .parse()
                    .map_err(|_| format!("invalid noise scale: {value}"))?
            }
            _ => return Err(format!("unknown flag: {flag}")),
        }
    }
    Ok(config)
}

fn build_block_mixed_vectors(config: &Config) -> Array2<f32> {
    let mut centers = vec![0.0f32; config.dataset_clusters * config.dim];
    let num_blocks = config.dim / config.block_size;
    let active_modulus = 8usize;
    for cluster in 0..config.dataset_clusters {
        for block in 0..num_blocks {
            if (cluster * 17 + block * 11 + config.seed as usize) % active_modulus == 0 {
                let start = cluster * config.dim + block * config.block_size;
                for offset in 0..config.block_size {
                    centers[start + offset] =
                        (((cluster + 3) * (block + 5) * (offset + 7)) % 23) as f32 / 4.0;
                }
            }
        }
    }

    let mut data = Vec::with_capacity(config.rows * config.dim);
    for row in 0..config.rows {
        let cluster =
            ((row * 1_103 + config.seed as usize * 97) % config.dataset_clusters) as usize;
        let center = &centers[cluster * config.dim..(cluster + 1) * config.dim];
        for feature in 0..config.dim {
            let raw = ((row * 13 + feature * 7 + cluster * 19 + config.seed as usize * 23) % 100)
                as f32
                / 100.0;
            let noise = (raw - 0.5) * (2.0 * config.noise_scale);
            data.push(center[feature] + noise);
        }
    }

    Array2::from_shape_vec((config.rows, config.dim), data).unwrap()
}

fn main() {
    let config = parse_args().unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    assert_eq!(config.dim % config.num_subquantizers, 0);
    assert!(config.rows >= config.train_rows);
    assert!(config.cluster_repeats > 0);

    let vectors = build_block_mixed_vectors(&config);
    let train = vectors
        .slice(ndarray::s![..config.train_rows, ..])
        .to_owned();

    let mut encoder = ProductQuantizer::new(
        config.num_subquantizers,
        config.codebook_size,
        config.pq_iterations,
        config.seed,
        0,
    )
    .unwrap();

    let start = Instant::now();
    encoder.fit(train.view()).unwrap();
    let fit_seconds = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let codes = encoder.encode(vectors.view()).unwrap();
    let encode_seconds = start.elapsed().as_secs_f64();

    println!(
        "rows={} dim={} k={} fit_s={fit_seconds:.6} encode_s={encode_seconds:.6}",
        config.rows, config.dim, config.k
    );

    for repeat in 0..config.cluster_repeats {
        let mut clusterer = PqKMeans::new(
            encoder.codewords().unwrap().to_owned(),
            config.k,
            config.cluster_iterations,
            config.seed,
            false,
            config.lookup_table_bytes,
        )
        .unwrap();
        let start = Instant::now();
        clusterer.fit(codes.view()).unwrap();
        let cluster_seconds = start.elapsed().as_secs_f64();
        println!(
            "cluster_repeat={} cluster_s={cluster_seconds:.6} inertia_last={:.6}",
            repeat,
            clusterer
                .inertia_history()
                .last()
                .copied()
                .unwrap_or_default()
        );
    }
}
