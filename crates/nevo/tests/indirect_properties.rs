//! Invariants across generated indirect encodings and spatial fields.

use nevo::indirect::{AttentionSelector, inverse_dct2, reaction_diffusion_step};
use proptest::prelude::*;
use proptest::test_runner::FileFailurePersistence;

fn property_config() -> ProptestConfig {
    let mut config = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        config.cases = 64;
    }
    config.failure_persistence = Some(Box::new(FileFailurePersistence::WithSource(
        "proptest-regressions",
    )));
    config
}

proptest! {
    #![proptest_config(property_config())]

    #[test]
    fn orthonormal_dct_preserves_energy(
        coefficients in prop::collection::vec(-16i16..=16, 16),
        rows in 4usize..9,
        columns in 4usize..9,
    ) {
        let coefficients: Vec<Vec<_>> = coefficients.chunks(4).map(|row| row.iter().map(|&x| f64::from(x) / 8.0).collect()).collect();
        let decoded = inverse_dct2(&coefficients, rows, columns).unwrap();
        let energy = |matrix: &[Vec<f64>]| matrix.iter().flatten().map(|x| x * x).sum::<f64>();
        prop_assert!((energy(&coefficients) - energy(&decoded)).abs() < 1e-10);
    }

    #[test]
    fn attention_votes_follow_token_permutations(
        tokens in prop::collection::vec(prop::array::uniform3(-8i16..=8), 1..17),
        parameters in prop::collection::vec(-8i16..=8, 12),
    ) {
        let tokens: Vec<Vec<_>> = tokens.iter().map(|row| row.iter().map(|&x| f64::from(x) / 8.0).collect()).collect();
        let selector = AttentionSelector::new(3, 2, parameters.into_iter().map(|x| f64::from(x) / 8.0).collect()).unwrap();
        let reversed: Vec<_> = tokens.iter().rev().cloned().collect();
        let original = selector.select(&tokens, 1).unwrap();
        let permuted = selector.select(&reversed, 1).unwrap();
        for (a, b) in original.importance.iter().zip(permuted.importance.iter().rev()) {
            prop_assert!((a - b).abs() < 1e-12);
        }
        prop_assert!((original.importance.iter().sum::<f64>() - tokens.len() as f64).abs() < 1e-12);
    }

    #[test]
    fn periodic_diffusion_preserves_total_mass(
        values in prop::collection::vec(-64i16..=64, 20),
        diffusion in 0.0f64..1.0,
    ) {
        let field: Vec<_> = values.into_iter().map(|x| [f64::from(x) / 8.0]).collect();
        let next = reaction_diffusion_step(&field, 4, 5, [diffusion], 0.125, |_| [0.0]).unwrap();
        let mass = |field: &[[f64; 1]]| field.iter().map(|x| x[0]).sum::<f64>();
        prop_assert!((mass(&field) - mass(&next)).abs() < 1e-10);
    }
}
