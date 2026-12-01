//! Exact weight fields, layer channels, role coordinates, and decoder bounds.

use nevo::indirect::{HyperneatConfig, LayerMapping, Substrate};
use nevo::neat::{FeedForwardNetwork, InnovationTracker, NetworkMode, NodeActivation, NodeKind};

// Rows contain input coefficients followed by a bias coefficient.
fn linear_cppn(rows: &[&[f64]]) -> FeedForwardNetwork {
    let inputs = rows[0].len() - 1;
    let tracker = InnovationTracker::new(inputs, rows.len()).unwrap();
    let mut genome = tracker
        .initial_genome(rows.iter().flat_map(|row| row.iter().copied()).collect())
        .unwrap();
    for output in 0..rows.len() {
        genome
            .set_activation((inputs + 1 + output) as u64, NodeActivation::Linear)
            .unwrap();
    }
    genome.compile().unwrap()
}

fn linear_config() -> HyperneatConfig {
    HyperneatConfig {
        weight_threshold: 0.0,
        weight_scale: 1.0,
        activation: NodeActivation::Linear,
        ..HyperneatConfig::default()
    }
}

#[test]
fn geometric_weights_decode_to_an_exact_linear_controller() {
    // w = 2 * source_x - target_x + 3, followed by a scale of two.
    let cppn = linear_cppn(&[&[2.0, 0.0, -1.0, 0.0, 3.0]]);
    let substrate = Substrate::new(vec![
        vec![[-1.0, 0.0], [1.0, 0.0]],
        vec![[-0.5, 1.0], [0.5, 1.0]],
    ])
    .unwrap();
    let decoded = substrate
        .decode(
            &cppn,
            &[LayerMapping::default()],
            &HyperneatConfig {
                weight_scale: 2.0,
                ..linear_config()
            },
        )
        .unwrap();
    assert_eq!(decoded.cppn_queries, 4);
    assert_eq!(decoded.genome.mode(), NetworkMode::FeedForward);
    assert_eq!(
        decoded
            .genome
            .connections()
            .iter()
            .map(|edge| edge.weight)
            .collect::<Vec<_>>(),
        [3.0, 1.0, 11.0, 9.0]
    );
    assert_eq!(
        decoded
            .genome
            .compile()
            .unwrap()
            .forward(&[2.0, -1.0])
            .unwrap(),
        [-5.0, -7.0]
    );
    assert_eq!(
        decoded.positions,
        [
            (0, [-1.0, 0.0]),
            (1, [1.0, 0.0]),
            (3, [-0.5, 1.0]),
            (4, [0.5, 1.0])
        ]
    );
    assert!(
        decoded
            .genome
            .connections()
            .iter()
            .all(|edge| edge.from != 2)
    );
    assert_eq!(substrate.layers().len(), 2);
    assert_eq!(
        decoded,
        substrate
            .decode(
                &cppn,
                &[LayerMapping::default()],
                &HyperneatConfig {
                    weight_scale: 2.0,
                    ..linear_config()
                }
            )
            .unwrap()
    );
}

#[test]
fn equal_coordinates_keep_layer_identity_and_separate_output_channels() {
    let cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 2.0], &[0.0, 0.0, 0.0, 0.0, 3.0]]);
    let substrate = Substrate::new(vec![vec![[0.0, 0.0]]; 3]).unwrap();
    let decoded = substrate
        .decode(
            &cppn,
            &[
                LayerMapping::default(),
                LayerMapping {
                    weight_output: 1,
                    expression_output: None,
                },
            ],
            &linear_config(),
        )
        .unwrap();
    assert_eq!(decoded.genome.nodes().len(), 4);
    assert_eq!(decoded.genome.hidden_node_count(), 1);
    assert_eq!(decoded.positions.len(), 3);
    assert_eq!(decoded.genome.connections()[0].from, 0);
    assert_eq!(decoded.genome.connections()[0].to, 2);
    assert_eq!(decoded.genome.connections()[1].from, 2);
    assert_eq!(decoded.genome.connections()[1].to, 3);
    assert_eq!(
        decoded.genome.compile().unwrap().forward(&[5.0]).unwrap(),
        [30.0]
    );
}

#[test]
fn magnitude_gate_is_strict_symmetric_and_preserves_negative_weights() {
    let cppn = linear_cppn(&[&[0.0, 0.0, 1.0, 0.0, 0.0]]);
    let substrate = Substrate::new(vec![
        vec![[0.0, 0.0]],
        vec![[-0.5, 1.0], [-0.6, 1.0], [0.5, 1.0], [0.6, 1.0]],
    ])
    .unwrap();
    let decoded = substrate
        .decode(
            &cppn,
            &[LayerMapping::default()],
            &HyperneatConfig {
                weight_threshold: 0.5,
                weight_scale: 2.0,
                ..linear_config()
            },
        )
        .unwrap();
    assert_eq!(decoded.genome.enabled_connection_count(), 2);
    assert_eq!(decoded.genome.connections()[0].weight, -1.2);
    assert_eq!(decoded.genome.connections()[1].weight, 1.2);
    assert_eq!(
        decoded.genome.compile().unwrap().forward(&[1.0]).unwrap(),
        [0.0, -1.2, 0.0, 1.2]
    );
}

#[test]
fn link_expression_replaces_magnitude_gate_and_can_express_a_zero_weight() {
    let cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 1.0, 0.0, 0.0]]);
    let substrate = Substrate::new(vec![
        vec![[0.0, 0.0]],
        vec![[0.5, 1.0], [0.6, 1.0], [-0.6, 1.0]],
    ])
    .unwrap();
    let decoded = substrate
        .decode(
            &cppn,
            &[LayerMapping {
                weight_output: 0,
                expression_output: Some(1),
            }],
            &HyperneatConfig {
                weight_threshold: 100.0,
                expression_threshold: 0.5,
                ..linear_config()
            },
        )
        .unwrap();
    assert_eq!(decoded.genome.enabled_connection_count(), 1);
    assert_eq!(decoded.genome.connections()[0].weight, 0.0);
    assert_eq!(decoded.genome.connections()[0].to, 3);
}

#[test]
fn distance_then_role_are_explicit_inputs_for_multiagent_geometry() {
    // w = 2 * distance + 3 * role; the same CPPN supplies each agent.
    let cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0]]);
    let substrate = Substrate::new(vec![vec![[0.0, 0.0]], vec![[3.0, 4.0]]]).unwrap();
    for (role, expected) in [(-2.0, 4.0), (0.0, 10.0), (2.0, 16.0)] {
        let decoded = substrate
            .decode(
                &cppn,
                &[LayerMapping::default()],
                &HyperneatConfig {
                    include_distance: true,
                    agent_coordinate: Some(role),
                    ..linear_config()
                },
            )
            .unwrap();
        assert_eq!(decoded.genome.connections()[0].weight, expected);
        assert_eq!(
            decoded.genome.compile().unwrap().forward(&[1.0]).unwrap(),
            [expected]
        );
    }
    // Role-only CPPNs have five inputs and append the role immediately after y2.
    let role_cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]]);
    let decoded = substrate
        .decode(
            &role_cppn,
            &[LayerMapping::default()],
            &HyperneatConfig {
                agent_coordinate: Some(-2.0),
                ..linear_config()
            },
        )
        .unwrap();
    assert_eq!(decoded.genome.connections()[0].weight, -2.0);
}

#[test]
fn dimensions_nonfinite_settings_and_resource_excess_are_errors() {
    for layers in [
        vec![],
        vec![vec![[0.0, 0.0]]],
        vec![vec![], vec![[0.0, 0.0]]],
        vec![vec![[f64::NAN, 0.0]], vec![[0.0, 0.0]]],
    ] {
        assert!(Substrate::new(layers).is_err());
    }
    let cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 1.0]]);
    let substrate = Substrate::new(vec![vec![[0.0, 0.0]; 2]; 2]).unwrap();
    for config in [
        HyperneatConfig {
            weight_threshold: -0.1,
            ..linear_config()
        },
        HyperneatConfig {
            expression_threshold: f64::NAN,
            ..linear_config()
        },
        HyperneatConfig {
            weight_scale: f64::INFINITY,
            ..linear_config()
        },
        HyperneatConfig {
            include_distance: true,
            ..linear_config()
        },
        HyperneatConfig {
            agent_coordinate: Some(f64::NAN),
            ..linear_config()
        },
        HyperneatConfig {
            max_nodes: 4,
            ..linear_config()
        },
        HyperneatConfig {
            max_queries: 3,
            ..linear_config()
        },
        HyperneatConfig {
            max_connections: 3,
            ..linear_config()
        },
    ] {
        assert!(
            substrate
                .decode(&cppn, &[LayerMapping::default()], &config)
                .is_err()
        );
    }
    assert!(substrate.decode(&cppn, &[], &linear_config()).is_err());
    for mapping in [
        LayerMapping {
            weight_output: 1,
            expression_output: None,
        },
        LayerMapping {
            weight_output: 0,
            expression_output: Some(1),
        },
    ] {
        assert!(
            substrate
                .decode(&cppn, &[mapping], &linear_config())
                .is_err()
        );
    }
    let decoded = substrate
        .decode(
            &cppn,
            &[LayerMapping::default()],
            &HyperneatConfig {
                weight_threshold: 1.0,
                max_connections: 0,
                ..linear_config()
            },
        )
        .unwrap();
    assert_eq!(decoded.genome.connections().len(), 0);
    assert_eq!(decoded.genome.nodes()[2].kind, NodeKind::Bias);
}

#[test]
fn overflowing_scaled_weights_distances_and_cppn_outputs_are_errors() {
    let substrate = Substrate::new(vec![vec![[2.0, 0.0]], vec![[0.0, 0.0]]]).unwrap();
    let constant = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 2.0]]);
    assert!(
        substrate
            .decode(
                &constant,
                &[LayerMapping::default()],
                &HyperneatConfig {
                    weight_scale: f64::MAX,
                    ..linear_config()
                }
            )
            .is_err()
    );
    let overflow = linear_cppn(&[&[f64::MAX, 0.0, 0.0, 0.0, 0.0]]);
    assert!(
        substrate
            .decode(&overflow, &[LayerMapping::default()], &linear_config())
            .is_err()
    );
    let distance = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]]);
    let huge = Substrate::new(vec![vec![[f64::MAX, 0.0]], vec![[-f64::MAX, 0.0]]]).unwrap();
    assert!(
        huge.decode(
            &distance,
            &[LayerMapping::default()],
            &HyperneatConfig {
                include_distance: true,
                ..linear_config()
            }
        )
        .is_err()
    );
}
