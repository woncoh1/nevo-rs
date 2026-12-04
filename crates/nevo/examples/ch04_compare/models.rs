//! Concrete encodings and matrix tasks for the Chapter 4 comparison.
//!
//! Matrices use source-major order: `weights[source * size + target]`.
//! All grids include both endpoints of `[-1, 1]` and have at least two nodes.

use nevo::indirect::{HyperneatConfig, LayerMapping, Substrate};
use nevo::neat::{ConnectionGene, Genome, NodeActivation, NodeGene, NodeKind};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Four hidden rows of five weights, then four output weights and its bias.
pub(super) const FIXED_PARAMETERS: usize = 25;

#[derive(Clone, Copy, Debug)]
pub(super) enum Target {
    Regular,
    Oscillatory,
}

impl Target {
    pub(super) fn id(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::Oscillatory => "oscillatory",
        }
    }

    /// Both rules have range within `[0, 0.8]`; their variances differ.
    pub(super) fn value(self, source: f64, target: f64) -> f64 {
        match self {
            Self::Regular => 0.8 * (-3.0 * (source - target).powi(2)).exp(),
            Self::Oscillatory => {
                0.4 + 0.4
                    * (7.0 * source + 3.0 * target).sin()
                    * (5.0 * target - 2.0 * source).cos()
            }
        }
    }

    pub(super) fn weights(self, size: usize) -> Vec<f64> {
        (0..size)
            .flat_map(|source| {
                (0..size).map(move |target| {
                    self.value(coordinate(source, size), coordinate(target, size))
                })
            })
            .collect()
    }
}

pub(super) fn coordinate(index: usize, size: usize) -> f64 {
    assert!(size >= 2 && index < size, "invalid grid coordinate");
    -1.0 + 2.0 * index as f64 / (size - 1) as f64
}

/// Construct the fixed, fully connected `4 -> 4 -> 1` CPPN.
///
/// Hidden functions are Gaussian, sine, linear, and absolute value, in that
/// order. Each hidden row stores the four input coefficients followed by bias.
/// The final row stores the four hidden coefficients followed by output bias.
pub(super) fn fixed_cppn(parameters: &[f64]) -> Result<Genome> {
    if parameters.len() != FIXED_PARAMETERS || parameters.iter().any(|x| !x.is_finite()) {
        return Err("fixed CPPN needs 25 finite parameters".into());
    }
    let mut nodes: Vec<_> = (0..4)
        .map(|id| NodeGene {
            id,
            kind: NodeKind::Input,
        })
        .collect();
    nodes.push(NodeGene {
        id: 4,
        kind: NodeKind::Bias,
    });
    nodes.push(NodeGene {
        id: 5,
        kind: NodeKind::Output,
    });
    nodes.extend((6..10).map(|id| NodeGene {
        id,
        kind: NodeKind::Hidden,
    }));

    let mut connections = Vec::with_capacity(FIXED_PARAMETERS);
    for hidden in 0..4 {
        for source in 0..5 {
            let index = hidden * 5 + source;
            connections.push(ConnectionGene {
                innovation: index as u64,
                from: source as u64,
                to: (6 + hidden) as u64,
                weight: parameters[index],
                enabled: true,
            });
        }
    }
    for (index, &weight) in parameters[20..].iter().enumerate() {
        connections.push(ConnectionGene {
            innovation: (20 + index) as u64,
            from: if index == 4 { 4 } else { (6 + index) as u64 },
            to: 5,
            weight,
            enabled: true,
        });
    }
    let mut genome = Genome::new(nodes, connections)?;
    genome.set_activation(5, NodeActivation::Tanh)?;
    for (index, activation) in [
        NodeActivation::Gaussian,
        NodeActivation::Sine,
        NodeActivation::Linear,
        NodeActivation::Absolute,
    ]
    .into_iter()
    .enumerate()
    {
        genome.set_activation((6 + index) as u64, activation)?;
    }
    Ok(genome)
}

/// Use the public HyperNEAT decoder, including CPPN compilation and graph work.
///
/// The two layers have y coordinates -1 and +1. Controller activation is linear,
/// weight scale is one, and threshold zero omits only exact zero weights.
pub(super) fn decode_cppn(genome: &Genome, size: usize) -> Result<Vec<f64>> {
    if size < 2 {
        return Err("substrate size must be at least two".into());
    }
    let layers = [-1.0, 1.0]
        .into_iter()
        .map(|y| (0..size).map(|i| [coordinate(i, size), y]).collect())
        .collect();
    let decoded = Substrate::new(layers)?.decode(
        &genome.compile()?,
        &[LayerMapping::default()],
        &HyperneatConfig {
            weight_threshold: 0.0,
            weight_scale: 1.0,
            activation: NodeActivation::Linear,
            ..HyperneatConfig::default()
        },
    )?;
    let mut weights = vec![0.0; size * size];
    for connection in decoded.genome.connections() {
        let source = connection.from as usize;
        // The decoder inserts the disconnected bias between the two layers.
        let target = connection.to as usize - size - 1;
        weights[source * size + target] = connection.weight;
    }
    Ok(weights)
}

/// Bound direct weights to the same output range as the CPPN's tanh output.
pub(super) fn direct_weights(parameters: &[f64]) -> Vec<f64> {
    parameters.iter().map(|x| x.tanh()).collect()
}

/// Bilinearly resample the learned weight matrix, without consulting the target.
pub(super) fn interpolate(weights: &[f64], source_size: usize, target_size: usize) -> Vec<f64> {
    assert!(source_size >= 2 && target_size >= 2, "invalid grid size");
    assert_eq!(weights.len(), source_size * source_size);
    let position = |index: usize| {
        let value = index as f64 * (source_size - 1) as f64 / (target_size - 1) as f64;
        let lower = (value.floor() as usize).min(source_size - 2);
        (lower, value - lower as f64)
    };
    let mut result = Vec::with_capacity(target_size * target_size);
    for source in 0..target_size {
        let (row, row_fraction) = position(source);
        for target in 0..target_size {
            let (column, column_fraction) = position(target);
            let lower = (1.0 - column_fraction) * weights[row * source_size + column]
                + column_fraction * weights[row * source_size + column + 1];
            let upper = (1.0 - column_fraction) * weights[(row + 1) * source_size + column]
                + column_fraction * weights[(row + 1) * source_size + column + 1];
            result.push((1.0 - row_fraction) * lower + row_fraction * upper);
        }
    }
    result
}

pub(super) fn mse(expected: &[f64], actual: &[f64]) -> f64 {
    assert!(!expected.is_empty(), "MSE needs observations");
    assert_eq!(expected.len(), actual.len());
    expected
        .iter()
        .zip(actual)
        .map(|(expected, actual)| (expected - actual).powi(2))
        .sum::<f64>()
        / expected.len() as f64
}

/// Population variance; the constant predictor's best possible MSE on this grid.
pub(super) fn variance(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "variance needs observations");
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64
}

/// MSE only where at least one endpoint was absent from the training grid.
///
/// Integer arithmetic identifies coincident coordinates, avoiding float equality.
/// Returns `None` when no new connection-coordinate pair exists.
pub(super) fn novel_mse(
    expected: &[f64],
    actual: &[f64],
    train_size: usize,
    test_size: usize,
) -> Option<f64> {
    assert!(train_size >= 2 && test_size >= 2, "invalid grid size");
    assert_eq!(expected.len(), test_size * test_size);
    assert_eq!(expected.len(), actual.len());
    let seen = |index: usize| (index * (train_size - 1)) % (test_size - 1) == 0;
    let mut total = 0.0;
    let mut count = 0;
    for source in 0..test_size {
        for target in 0..test_size {
            if !(seen(source) && seen(target)) {
                let index = source * test_size + target;
                total += (expected[index] - actual[index]).powi(2);
                count += 1;
            }
        }
    }
    (count > 0).then(|| total / count as f64)
}

/// Execute the same dense linear controller after either encoding is decoded.
pub(super) fn forward(weights: &[f64], size: usize, inputs: &[f64]) -> Vec<f64> {
    assert_eq!(weights.len(), size * size);
    assert_eq!(inputs.len(), size);
    (0..size)
        .map(|target| {
            (0..size)
                .map(|source| inputs[source] * weights[source * size + target])
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn fixed_cppn_parameter_order_and_functions_match_known_formula() {
        let mut parameters = [0.0; FIXED_PARAMETERS];
        parameters[0] = 1.0; // Gaussian(source_x).
        parameters[5 + 2] = 2.0; // Sine(2 * target_x).
        parameters[10 + 1] = 3.0; // Linear(3 * source_y + 0.5).
        parameters[10 + 4] = 0.5;
        parameters[15 + 3] = -1.0; // Absolute(-target_y).
        parameters[20..].copy_from_slice(&[0.2, 0.3, 0.4, 0.5, 0.6]);
        let genome = fixed_cppn(&parameters).unwrap();
        let network = genome.compile().unwrap();
        let inputs: [f64; 4] = [0.25, -1.0, -0.5, 1.0];
        let expected = (0.2 * (-inputs[0].powi(2)).exp()
            + 0.3 * (2.0 * inputs[2]).sin()
            + 0.4 * (3.0 * inputs[1] + 0.5)
            + 0.5 * (-inputs[3]).abs()
            + 0.6)
            .tanh();
        near(network.forward(&inputs).unwrap()[0], expected);
        assert_eq!(genome.connections().len(), FIXED_PARAMETERS);
        assert_eq!(genome.hidden_node_count(), 4);
        assert_eq!(Target::Regular.id(), "regular");
        assert_eq!(Target::Oscillatory.id(), "oscillatory");
    }

    #[test]
    fn cppn_decode_preserves_source_target_order_and_zero_connections() {
        let mut parameters = [0.0; FIXED_PARAMETERS];
        parameters[10] = 0.25;
        parameters[12] = -0.5;
        parameters[22] = 1.0;
        let genome = fixed_cppn(&parameters).unwrap();
        let weights = decode_cppn(&genome, 3).unwrap();
        for source in 0..3 {
            for target in 0..3 {
                near(
                    weights[source * 3 + target],
                    (0.25 * coordinate(source, 3) - 0.5 * coordinate(target, 3)).tanh(),
                );
            }
        }
        assert_eq!(weights[4], 0.0);
        assert_eq!(
            decode_cppn(&fixed_cppn(&[0.0; 25]).unwrap(), 3).unwrap(),
            vec![0.0; 9]
        );
        assert!(fixed_cppn(&[0.0; 24]).is_err());
        parameters[0] = f64::NAN;
        assert!(fixed_cppn(&parameters).is_err());
        assert!(decode_cppn(&genome, 1).is_err());
    }

    #[test]
    fn bilinear_interpolation_reproduces_affine_and_product_terms() {
        // f(s,t) = 1 + 2s - 3t + 4st is exactly bilinear.
        let value = |s: f64, t: f64| 1.0 + 2.0 * s - 3.0 * t + 4.0 * s * t;
        let original: Vec<_> = (0..2)
            .flat_map(|s| (0..2).map(move |t| value(coordinate(s, 2), coordinate(t, 2))))
            .collect();
        let interpolated = interpolate(&original, 2, 9);
        for source in 0..9 {
            for target in 0..9 {
                near(
                    interpolated[source * 9 + target],
                    value(coordinate(source, 9), coordinate(target, 9)),
                );
            }
        }
    }

    #[test]
    fn interpolation_preserves_training_nodes_and_decoded_weight_bounds() {
        let original = direct_weights(&(0..25).map(|i| i as f64 - 12.0).collect::<Vec<_>>());
        assert_eq!(interpolate(&original, 5, 5), original);
        for size in [9, 17, 33] {
            let larger = interpolate(&original, 5, size);
            let stride = (size - 1) / 4;
            for source in 0..5 {
                for target in 0..5 {
                    assert_eq!(
                        larger[source * stride * size + target * stride],
                        original[source * 5 + target]
                    );
                }
            }
            assert!(larger.iter().all(|x| (-1.0..=1.0).contains(x)));
        }
    }

    #[test]
    fn novel_error_excludes_exactly_the_old_coordinate_pairs() {
        let expected = vec![0.0; 25];
        let mut actual = vec![1.0; 25];
        for source in (0..5).step_by(2) {
            for target in (0..5).step_by(2) {
                actual[source * 5 + target] = 100.0;
            }
        }
        assert_eq!(novel_mse(&expected, &actual, 3, 5), Some(1.0));
        // Nine old pairs are excluded, sixteen new pairs remain.
        actual[1] = 5.0;
        assert_eq!(novel_mse(&expected, &actual, 3, 5), Some(40.0 / 16.0));
        assert_eq!(novel_mse(&expected, &actual, 5, 5), None);
    }

    #[test]
    fn matrix_loss_equals_linear_controller_basis_probe_loss() {
        let expected = Target::Regular.weights(5);
        let actual = Target::Oscillatory.weights(5);
        let mut squared_error = 0.0;
        for source in 0..5 {
            let mut basis = vec![0.0; 5];
            basis[source] = 1.0;
            let outputs = forward(&actual, 5, &basis);
            for target in 0..5 {
                squared_error += (expected[source * 5 + target] - outputs[target]).powi(2);
            }
        }
        near(squared_error / 25.0, mse(&expected, &actual));
        near(variance(&[1.0, 2.0, 3.0]), 2.0 / 3.0);
        for target in [Target::Regular, Target::Oscillatory] {
            assert!(target.weights(33).iter().all(|x| (0.0..=0.8).contains(x)));
        }
    }
}
