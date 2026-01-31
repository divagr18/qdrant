#[cfg(not(target_os = "windows"))]
mod prof;

use std::time::Instant;


use common::counter::hardware_counter::HardwareCounterCell;
use common::types::PointOffsetType;
use criterion::{criterion_group, criterion_main, Criterion};
use rand::prelude::*;
use segment::fixtures::payload_context_fixture::create_struct_payload_index;
use segment::fixtures::payload_fixtures::random_must_filter;
use segment::index::query_optimization::batch_filter::check_optimized_batch_filter;
use segment::index::query_optimization::optimized_filter::check_optimized_filter;
use segment::index::query_optimization::payload_provider::PayloadProvider;
use tempfile::Builder;

const NUM_POINTS: usize = 100_000;
const BATCH_SIZE: usize = 256;

fn batch_filter_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch-filter-real");

    let seed = 42;
    let mut rng = StdRng::seed_from_u64(seed);
    let dir = Builder::new().prefix("storage_dir").tempdir().unwrap();
    let index = create_struct_payload_index(dir.path(), NUM_POINTS, seed);
    let hw_counter = HardwareCounterCell::new();

    let filter_simple = random_must_filter(&mut rng, 2);
    
    // Use the public getter we just added
    let payload_provider = PayloadProvider::new(index.payload());
    let (optimized_simple, _) = index.optimize_filter(
        &filter_simple,
        payload_provider.clone(),
        index.available_point_count(),
        &hw_counter,
    );
    
    // Use the new proper optimization pipeline
    let (batch_simple, _) = index.optimize_batch_filter(
        &filter_simple,
        payload_provider.clone(),
        index.available_point_count(),
        &hw_counter,
    );

    let points: Vec<PointOffsetType> = (0..NUM_POINTS)
        .take(10000)
        .map(|_| rng.random_range(0..NUM_POINTS as PointOffsetType))
        .collect();

    eprintln!("\n{:-^60}", " Real Batch Filter Benchmark ");
    eprintln!("{:<30} | {:<12}", "Scenario", "Avg Time (µs)");
    eprintln!("{:-^60}", "");

    // BENCH 1: Simple Sequential
    {
        let bench_id = "simple-sequential";
        group.bench_function(bench_id, |b| {
             b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    let mut count = 0;
                    for &pid in &points {
                        if check_optimized_filter(&optimized_simple, pid) {
                            count += 1;
                        }
                    }
                    std::hint::black_box(count);
                }
                start.elapsed()
            })
        });
    }

    // BENCH 2: Simple Batch
    {
        let bench_id = "simple-batch";
        group.bench_function(bench_id, |b| {
            b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    let mut count = 0;
                    for chunk in points.chunks(BATCH_SIZE) {
                        let mask = check_optimized_batch_filter(&batch_simple, chunk);
                        count += mask.count_ones();
                    }
                    std::hint::black_box(count);
                }
                start.elapsed()
            })
        });
    }

    group.finish();

    // Rough manual measurement to print percentage for user
    eprintln!("{:-^60}", " Improvement Calculation ");
    let mut rng = StdRng::seed_from_u64(42);
    // Simple warm up and measure
    let points: Vec<PointOffsetType> = (0..NUM_POINTS)
        .take(10000)
        .map(|_| rng.random_range(0..NUM_POINTS as PointOffsetType))
        .collect();

    // Warm up runs
    for _ in 0..10 {
        for &pid in &points {
            std::hint::black_box(check_optimized_filter(&optimized_simple, pid));
        }
        for chunk in points.chunks(BATCH_SIZE) {
            std::hint::black_box(check_optimized_batch_filter(&batch_simple, chunk));
        }
    }

    let iterations = 100;
    let start_seq = Instant::now();
    let mut count_seq = 0usize;
    for _ in 0..iterations {
        for &pid in &points {
            if check_optimized_filter(&optimized_simple, pid) {
                count_seq += 1;
            }
        }
    }
    let dur_seq = start_seq.elapsed();
    std::hint::black_box(count_seq);

    let start_batch = Instant::now();
    let mut count_batch = 0usize;
    for _ in 0..iterations {
        for chunk in points.chunks(BATCH_SIZE) {
            let mask = check_optimized_batch_filter(&batch_simple, chunk);
            count_batch += mask.count_ones();
        }
    }
    let dur_batch = start_batch.elapsed();
    std::hint::black_box(count_batch);
    
    let seq_per_iter = dur_seq.as_secs_f64() / iterations as f64 * 1_000_000.0;
    let batch_per_iter = dur_batch.as_secs_f64() / iterations as f64 * 1_000_000.0;
    let improvement = 100.0 * (1.0 - (dur_batch.as_secs_f64() / dur_seq.as_secs_f64()));
    
    eprintln!("Sequential: {:.2} µs/iter ({} iters)", seq_per_iter, iterations);
    eprintln!("Batch:      {:.2} µs/iter ({} iters)", batch_per_iter, iterations);
    eprintln!("Improvement: {:.2}%", improvement);
    eprintln!("{:-^60}", "");
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = Criterion::default().with_profiler(prof::FlamegraphProfiler::new(100));
    targets = batch_filter_benchmark
}

#[cfg(target_os = "windows")]
criterion_group! {
    name = benches;
    config = Criterion::default();
    targets = batch_filter_benchmark
}

criterion_main!(benches);
