//! Decoder costs, separate from optimizer quality and evolution time.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
use nevo::indirect::{
    AttentionSelector, EsHyperneatConfig, HyperneatConfig, LayerMapping, Substrate,
    decode_es_hyperneat,
};
use nevo::neat::{FeedForwardNetwork, InnovationTracker, NodeActivation};

fn cppn() -> FeedForwardNetwork {
    let tracker = InnovationTracker::new(4, 1).unwrap();
    let mut genome = tracker
        .initial_genome(vec![2.0, 0.0, 1.0, 0.0, 0.0])
        .unwrap();
    genome.set_activation(5, NodeActivation::Tanh).unwrap();
    genome.compile().unwrap()
}

fn main() {
    let mut criterion = Criterion::default().configure_from_args();
    let network = cppn();
    let mut group = criterion.benchmark_group("cppn_grid");
    for side in [8usize, 32] {
        let queries: Vec<_> = (0..side)
            .flat_map(|i| {
                (0..side).map(move |j| [i as f64 / side as f64, 0.0, j as f64 / side as f64, 1.0])
            })
            .collect();
        group.bench_with_input(BenchmarkId::from_parameter(side), &queries, |b, queries| {
            b.iter(|| {
                for query in queries {
                    black_box(network.forward(black_box(query)).unwrap());
                }
            });
        });
    }
    group.finish();

    let mut group = criterion.benchmark_group("hyperneat_decode");
    for size in [8usize, 32] {
        let layer = |y| {
            (0..size)
                .map(|i| [2.0 * i as f64 / (size - 1) as f64 - 1.0, y])
                .collect()
        };
        let substrate = Substrate::new(vec![layer(-1.0), layer(1.0)]).unwrap();
        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            &substrate,
            |b, substrate| {
                b.iter(|| {
                    black_box(substrate)
                        .decode(
                            black_box(&network),
                            &[LayerMapping::default()],
                            &HyperneatConfig::default(),
                        )
                        .unwrap()
                });
            },
        );
    }
    group.finish();

    criterion.bench_function("es_hyperneat_decode", |b| {
        let config = EsHyperneatConfig {
            initial_depth: 2,
            max_depth: 3,
            iterations: 0,
            ..EsHyperneatConfig::default()
        };
        b.iter(|| {
            decode_es_hyperneat(black_box(&network), &[[0.0, -1.0]], &[[0.0, 1.0]], &config)
                .unwrap()
        });
    });

    let selector = AttentionSelector::new(4, 2, vec![0.1; 16]).unwrap();
    let mut group = criterion.benchmark_group("attention_selection");
    for count in [16usize, 64] {
        let tokens: Vec<_> = (0..count)
            .map(|i| vec![i as f64 / count as f64; 4])
            .collect();
        group.bench_with_input(BenchmarkId::from_parameter(count), &tokens, |b, tokens| {
            b.iter(|| selector.select(black_box(tokens), 4).unwrap());
        });
    }
    group.finish();
    criterion.final_summary();
}
