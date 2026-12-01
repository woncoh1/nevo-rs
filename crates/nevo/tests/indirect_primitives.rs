//! Known values, shapes, finite arithmetic, and atomic developmental updates.

use nevo::indirect::{
    AttentionSelector, LSystemError, hebbian_step, hebbian_update, image_patches, inverse_dct2,
    reaction_diffusion_step, rewrite_lsystem,
};
use nevo::nn::NnError;

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn lsystem_rewrites_simultaneously_and_preserves_unmatched_symbols() {
    let rules = [('A', "AB"), ('B', "A")];
    assert_eq!(rewrite_lsystem("A", &rules, 0, 3).unwrap(), "A");
    assert_eq!(rewrite_lsystem("A", &rules, 2, 3).unwrap(), "ABA");
    assert_eq!(
        rewrite_lsystem("A+λ", &[('A', "B"), ('B', "C")], 1, 3).unwrap(),
        "B+λ"
    );
    assert_eq!(rewrite_lsystem("λ", &[('λ', "")], 1, 1).unwrap(), "");
}

#[test]
fn lsystem_rejects_ambiguity_and_checks_each_generation_limit() {
    assert_eq!(
        rewrite_lsystem("A", &[('A', "B"), ('A', "C")], 1, 8),
        Err(LSystemError::DuplicateRule('A'))
    );
    assert_eq!(
        rewrite_lsystem("λλ", &[], 0, 1),
        Err(LSystemError::ExpansionLimit(1))
    );
    // A later deletion cannot hide an oversized intermediate generation.
    assert_eq!(
        rewrite_lsystem("A", &[('A', "BBB"), ('B', "")], 2, 2),
        Err(LSystemError::ExpansionLimit(2))
    );
    assert_eq!(rewrite_lsystem("", &[], 3, 0).unwrap(), "");
}

#[test]
fn hebbian_update_matches_the_equation_and_commits_together() {
    close(hebbian_step(2.0, 3.0, 4.0, 0.1, 0.05).unwrap(), 3.1);
    let mut weights = [1.0, 2.0];
    hebbian_update(
        &mut weights,
        &[2.0, 3.0],
        &[4.0, -2.0],
        &[1.0, 0.5],
        &[0.5, 0.25],
    )
    .unwrap();
    assert_eq!(weights, [8.5, -1.5]);
    assert!(hebbian_step(1.0, 2.0, 3.0, -0.5, -0.25).is_ok());
    hebbian_update(&mut [], &[], &[], &[], &[]).unwrap();
}

#[test]
fn invalid_hebbian_inputs_and_late_overflow_leave_weights_unchanged() {
    let mut weights = [1.0, f64::MAX];
    let original = weights;
    assert!(matches!(
        hebbian_update(
            &mut weights,
            &[1.0, f64::MAX],
            &[1.0, f64::MAX],
            &[1.0, 1.0],
            &[0.0, 0.0],
        ),
        Err(NnError::Overflow(_))
    ));
    assert_eq!(weights, original);
    assert!(hebbian_update(&mut weights, &[1.0], &[1.0; 2], &[1.0; 2], &[0.0; 2]).is_err());
    assert_eq!(weights, original);
    for position in 0..5 {
        let mut values = [1.0; 5];
        values[position] = f64::NAN;
        assert!(hebbian_step(values[0], values[1], values[2], values[3], values[4]).is_err());
    }
}

#[test]
fn inverse_dct_has_known_dc_and_two_by_two_values() {
    let constant = inverse_dct2(&[vec![6.0_f64.sqrt()]], 2, 3).unwrap();
    for value in constant.iter().flatten() {
        close(*value, 1.0);
    }
    let decoded = inverse_dct2(&[vec![1.0, 2.0], vec![3.0, 4.0]], 2, 2).unwrap();
    for (&value, expected) in decoded.iter().flatten().zip([5.0, -1.0, -2.0, 0.0]) {
        close(value, expected);
    }
}

#[test]
fn inverse_dct_preserves_energy_and_frequency_axis_order() {
    let coefficients = [vec![1.0, 2.0], vec![3.0, -4.0]];
    let decoded = inverse_dct2(&coefficients, 3, 5).unwrap();
    let energy: f64 = decoded.iter().flatten().map(|x| x * x).sum();
    close(energy, 30.0);
    let horizontal = inverse_dct2(&[vec![0.0, 2.0]], 2, 2).unwrap();
    for row in horizontal {
        close(row[0], 1.0);
        close(row[1], -1.0);
    }
}

#[test]
fn inverse_dct_rejects_invalid_shapes_and_values() {
    assert!(inverse_dct2(&[], 2, 2).is_err());
    assert!(inverse_dct2(&[vec![1.0]], 0, 2).is_err());
    assert!(inverse_dct2(&[vec![1.0, 2.0]], 2, 1).is_err());
    assert!(inverse_dct2(&[vec![1.0], vec![]], 2, 2).is_err());
    assert!(inverse_dct2(&[vec![f64::INFINITY]], 1, 1).is_err());
    assert!(inverse_dct2(&[vec![1.0]], usize::MAX, 2).is_err());
    assert!(inverse_dct2(&vec![vec![f64::MAX; 4]; 4], 4, 4).is_err());
}

#[test]
fn patches_preserve_hwc_order_and_centers() {
    let image: Vec<_> = (0..12).map(f64::from).collect();
    let patches = image_patches(&image, 2, 3, 2, 2, 1).unwrap();
    assert_eq!(
        patches.values,
        [
            vec![0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0],
            vec![2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0]
        ]
    );
    assert_eq!(patches.centers, [[0.5, 0.5], [0.5, 1.5]]);
    assert_eq!(
        patches.selected_centers(&[1, 0]).unwrap(),
        [0.0, 0.5, 0.0, -0.5]
    );
    assert!(patches.selected_centers(&[2]).is_err());
    let single = image_patches(&[1.0, 2.0, 3.0], 1, 1, 3, 1, 1).unwrap();
    assert_eq!(single.selected_centers(&[0]).unwrap(), [0.0, 0.0]);
}

#[test]
fn patches_use_valid_windows_at_the_requested_stride() {
    let image: Vec<_> = (0..12).map(f64::from).collect();
    let patches = image_patches(&image, 3, 4, 1, 2, 2).unwrap();
    assert_eq!(
        patches.values,
        [vec![0.0, 1.0, 4.0, 5.0], vec![2.0, 3.0, 6.0, 7.0]]
    );
    assert!(image_patches(&image, 3, 4, 1, 2, 0).is_err());
    assert!(image_patches(&image, 3, 4, 1, 4, 1).is_err());
    assert!(image_patches(&image, 3, 4, 0, 2, 1).is_err());
    assert!(image_patches(&image[..11], 3, 4, 1, 2, 1).is_err());
    assert!(image_patches(&[f64::NAN], 1, 1, 1, 1, 1).is_err());
    assert!(image_patches(&[], usize::MAX, 2, 1, 1, 1).is_err());
}

#[test]
fn attention_votes_by_column_not_row() {
    let selector = AttentionSelector::new(1, 1, vec![1.0, 1.0]).unwrap();
    let result = selector.select(&[vec![1.0], vec![2.0]], 1).unwrap();
    let first = 1.0 / (1.0 + 1.0_f64.exp());
    let second = 1.0 / (1.0 + 2.0_f64.exp());
    close(result.importance[0], first + second);
    close(result.importance[1], 2.0 - first - second);
    assert_eq!(result.indices, [1]);
    for row in result.attention {
        close(row.iter().sum(), 1.0);
    }
    close(result.importance.iter().sum(), 2.0);
}

#[test]
fn attention_uses_row_major_projections_and_projected_width_scale() {
    let parameters = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let selector = AttentionSelector::new(2, 2, parameters.clone()).unwrap();
    assert_eq!(selector.parameters(), parameters);
    let result = selector
        .select(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2)
        .unwrap();
    close(
        result.attention[0][0],
        1.0 / (1.0 + (6.0 / 2.0_f64.sqrt()).exp()),
    );
    close(
        result.attention[1][0],
        1.0 / (1.0 + (14.0 / 2.0_f64.sqrt()).exp()),
    );
    let doubled = AttentionSelector::new(1, 2, vec![1.0; 4]).unwrap();
    let result = doubled.select(&[vec![1.0], vec![2.0]], 1).unwrap();
    close(result.attention[0][0], 1.0 / (1.0 + 2.0_f64.sqrt().exp()));
}

#[test]
fn attention_breaks_ties_by_input_index_and_rejects_invalid_data() {
    let selector = AttentionSelector::new(1, 1, vec![0.0; 2]).unwrap();
    let result = selector
        .select(&[vec![3.0], vec![1.0], vec![-2.0]], 2)
        .unwrap();
    assert_eq!(result.indices, [0, 1]);
    for importance in result.importance {
        close(importance, 1.0);
    }
    assert!(selector.select(&[], 1).is_err());
    assert!(selector.select(&[vec![1.0]], 0).is_err());
    assert!(selector.select(&[vec![1.0]], 2).is_err());
    assert!(selector.select(&[vec![1.0, 2.0]], 1).is_err());
    assert!(selector.select(&[vec![1.0], vec![]], 1).is_err());
    assert!(selector.select(&[vec![f64::NAN]], 1).is_err());
    assert!(AttentionSelector::new(1, 1, vec![f64::INFINITY; 2]).is_err());
    assert!(AttentionSelector::new(1, 1, vec![1.0]).is_err());
    assert!(AttentionSelector::parameter_count(0, 1).is_err());
    assert!(AttentionSelector::parameter_count(usize::MAX, 2).is_err());
    let overflow = AttentionSelector::new(1, 1, vec![f64::MAX; 2]).unwrap();
    assert!(overflow.select(&[vec![2.0]], 1).is_err());
    let overflow = AttentionSelector::new(1, 1, vec![1.0; 2]).unwrap();
    assert!(overflow.select(&[vec![f64::MAX]], 1).is_err());
}

#[test]
fn reaction_diffusion_keeps_constants_and_uses_synchronous_local_reactions() {
    let field = [[2.0, 3.0]; 6];
    assert_eq!(
        reaction_diffusion_step(&field, 2, 3, [0.2, 0.7], 0.1, |_| [0.0; 2]).unwrap(),
        field
    );
    let field = [[1.0, 2.0], [3.0, 4.0]];
    let next =
        reaction_diffusion_step(&field, 1, 2, [0.0; 2], 0.5, |cell| [cell[1], -cell[0]]).unwrap();
    assert_eq!(next, [[2.0, 1.5], [5.0, 2.5]]);
    assert_eq!(field, [[1.0, 2.0], [3.0, 4.0]]);
}

#[test]
fn reaction_diffusion_conserves_mass_and_wraps_at_edges() {
    let mut field = [[0.0]; 9];
    field[0][0] = 1.0;
    let next = reaction_diffusion_step(&field, 3, 3, [1.0], 0.1, |_| [0.0]).unwrap();
    for (cell, expected) in next
        .iter()
        .zip([0.6, 0.1, 0.1, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0])
    {
        close(cell[0], expected);
    }
    close(next.iter().map(|cell| cell[0]).sum(), 1.0);
}

#[test]
fn reaction_diffusion_rejects_bad_shapes_rates_and_overflow() {
    assert!(reaction_diffusion_step(&[[1.0]], 0, 1, [0.0], 0.1, |_| [0.0]).is_err());
    assert!(reaction_diffusion_step(&[[1.0]], 1, 2, [0.0], 0.1, |_| [0.0]).is_err());
    assert!(reaction_diffusion_step(&[[]], 1, 1, [], 0.1, |_| []).is_err());
    assert!(reaction_diffusion_step(&[[1.0]], 1, 1, [-1.0], 0.1, |_| [0.0]).is_err());
    assert!(reaction_diffusion_step(&[[1.0]], 1, 1, [1.0], 0.0, |_| [0.0]).is_err());
    assert!(reaction_diffusion_step(&[[f64::NAN]], 1, 1, [1.0], 0.1, |_| [0.0]).is_err());
    assert!(reaction_diffusion_step(&[[1.0]], 1, 1, [1.0], 0.1, |_| [f64::INFINITY]).is_err());
    assert!(reaction_diffusion_step(&[[f64::MAX]], 1, 1, [0.0], 2.0, |_| [f64::MAX]).is_err());
}
