//! Adaptive ES sampling, leaf variance, band tests, discovery, and recurrent timing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nevo::indirect::{DecodedSubstrate, EsHyperneatConfig, decode_es_hyperneat};
use nevo::neat::{FeedForwardNetwork, InnovationTracker, NetworkMode, NodeActivation, NodeKind};

fn linear_cppn(coefficients: [f64; 5]) -> FeedForwardNetwork {
    let tracker = InnovationTracker::new(4, 1).unwrap();
    let mut genome = tracker.initial_genome(coefficients.to_vec()).unwrap();
    genome.set_activation(5, NodeActivation::Linear).unwrap();
    genome.compile().unwrap()
}

fn coarse_config() -> EsHyperneatConfig {
    EsHyperneatConfig {
        initial_depth: 1,
        max_depth: 1,
        division_threshold: 0.0,
        variance_threshold: 0.0,
        band_threshold: 0.75,
        iterations: 0,
        weight_scale: 1.0,
        activation: NodeActivation::Linear,
        ..EsHyperneatConfig::default()
    }
}

fn decode(cppn: &FeedForwardNetwork, config: &EsHyperneatConfig) -> DecodedSubstrate {
    decode_es_hyperneat(cppn, &[[0.0, -1.0]], &[[0.0, 1.0]], config).unwrap()
}

fn assert_hidden_paths(decoded: &DecodedSubstrate) {
    let mut outgoing = BTreeMap::<_, Vec<_>>::new();
    let mut incoming = BTreeMap::<_, Vec<_>>::new();
    for edge in decoded.genome.connections() {
        outgoing.entry(edge.from).or_default().push(edge.to);
        incoming.entry(edge.to).or_default().push(edge.from);
    }
    let reachable = |start, adjacency: &BTreeMap<u64, Vec<u64>>| {
        let mut queue: VecDeque<_> = decoded
            .genome
            .nodes()
            .iter()
            .filter(|node| node.kind == start)
            .map(|node| node.id)
            .collect();
        let mut visited = BTreeSet::new();
        while let Some(node) = queue.pop_front() {
            if visited.insert(node) {
                if let Some(next) = adjacency.get(&node) {
                    queue.extend(next);
                }
            }
        }
        visited
    };
    let from_inputs = reachable(NodeKind::Input, &outgoing);
    let to_outputs = reachable(NodeKind::Output, &incoming);
    for node in decoded.genome.nodes() {
        if node.kind == NodeKind::Hidden {
            assert!(from_inputs.contains(&node.id));
            assert!(to_outputs.contains(&node.id));
        }
    }
}

#[test]
fn asymmetric_weight_field_has_known_weights_and_explicit_tick_delay() {
    // w(source,target) = 2 * source_x + target_x. At input x=0, outgoing
    // weights are +/-0.5. At output x=0, incoming weights are +/-1.
    let cppn = linear_cppn([2.0, 0.0, 1.0, 0.0, 0.0]);
    let decoded = decode(&cppn, &coarse_config());
    assert_eq!(decoded.genome.mode(), NetworkMode::Recurrent);
    assert_eq!(decoded.genome.hidden_node_count(), 4);
    assert_eq!(decoded.genome.enabled_connection_count(), 8);
    assert_eq!(decoded.cppn_queries, 40);
    let positions: BTreeMap<_, _> = decoded.positions.iter().copied().collect();
    for edge in decoded.genome.connections() {
        assert_eq!(
            edge.weight,
            2.0 * positions[&edge.from][0] + positions[&edge.to][0]
        );
    }
    assert!(decoded.genome.compile().is_err());
    let mut controller = decoded.genome.compile_recurrent().unwrap();
    assert_eq!(controller.step(&[1.0]).unwrap(), [0.0]);
    assert_eq!(controller.step(&[0.0]).unwrap(), [2.0]);
    assert_eq!(controller.step(&[0.0]).unwrap(), [0.0]);
    controller.reset();
    assert_eq!(controller.step(&[1.0]).unwrap(), [0.0]);
    assert_hidden_paths(&decoded);
    assert_eq!(decoded, decode(&cppn, &coarse_config()));
}

#[test]
fn band_gate_uses_parent_half_width_and_a_strict_threshold() {
    // The candidate centers have x=+/-0.5 and parent half-width=1, so
    // both horizontal neighbor differences are exactly one, not 0.5.
    let cppn = linear_cppn([1.0, 0.0, 1.0, 0.0, 0.0]);
    let expressed = decode(&cppn, &coarse_config());
    assert_eq!(expressed.genome.hidden_node_count(), 4);
    let pruned = decode(
        &cppn,
        &EsHyperneatConfig {
            band_threshold: 1.0,
            ..coarse_config()
        },
    );
    assert_eq!(pruned.genome.hidden_node_count(), 0);
    assert_eq!(pruned.genome.enabled_connection_count(), 0);
}

#[test]
fn constant_fields_have_zero_variance_and_express_no_hidden_nodes() {
    let cppn = linear_cppn([0.0, 0.0, 0.0, 0.0, 0.7]);
    let decoded = decode(
        &cppn,
        &EsHyperneatConfig {
            initial_depth: 2,
            max_depth: 5,
            division_threshold: 0.0,
            variance_threshold: 0.0,
            band_threshold: 0.0,
            iterations: 5,
            ..coarse_config()
        },
    );
    assert_eq!(decoded.genome.hidden_node_count(), 0);
    assert!(decoded.genome.connections().is_empty());
    assert_eq!(decoded.genome.nodes().len(), 3);
    assert_eq!(decoded.positions, [(0, [0.0, -1.0]), (2, [0.0, 1.0])]);
    // Per slice: 4 + 16 division queries, then 4 * 4 coarse band queries.
    // A constant field must not expand to max_depth through rounding noise.
    assert_eq!(decoded.cppn_queries, 72);
}

#[test]
fn variation_and_division_threshold_control_adaptive_resolution() {
    let cppn = linear_cppn([1.0, 0.0, 1.0, 0.0, 0.0]);
    let settings = EsHyperneatConfig {
        max_depth: 3,
        division_threshold: 0.1,
        band_threshold: 0.1,
        ..coarse_config()
    };
    let coarser = decode(&cppn, &settings);
    let finer = decode(
        &cppn,
        &EsHyperneatConfig {
            division_threshold: 0.02,
            ..settings
        },
    );
    // Immediate-child variances are 1/4 at the root, 1/16 in its
    // children, and 1/64 one level deeper. These thresholds separate them.
    assert_eq!(coarser.genome.hidden_node_count(), 16);
    assert_eq!(finer.genome.hidden_node_count(), 64);
    assert!(finer.cppn_queries > coarser.cppn_queries);
    assert_hidden_paths(&coarser);
    assert_hidden_paths(&finer);
}

#[test]
fn extraction_uses_population_variance_of_all_descendant_leaves() {
    let cppn = linear_cppn([1.0, 0.0, 1.0, 0.0, 0.0]);
    let settings = EsHyperneatConfig {
        initial_depth: 3,
        max_depth: 3,
        variance_threshold: 0.07,
        band_threshold: 0.1,
        ..coarse_config()
    };
    let decoded = decode(&cppn, &settings);
    // A root child's four x-values are -0.875,-0.625,-0.375,-0.125
    // (or their positive counterparts), each repeated four times. Their
    // population variance is 0.078125. Using only immediate child centers
    // would give 0.0625 and incorrectly extract only four hidden nodes.
    assert_eq!(decoded.genome.hidden_node_count(), 16);
    assert_eq!(decoded.cppn_queries, 296);
    let coarser = decode(
        &cppn,
        &EsHyperneatConfig {
            variance_threshold: 0.08,
            ..settings
        },
    );
    assert_eq!(coarser.genome.hidden_node_count(), 4);
}

#[test]
fn discovery_explores_new_hidden_nodes_once_and_can_express_recurrence() {
    let cppn = linear_cppn([2.0, 0.0, 1.0, 0.0, 0.0]);
    let one_round = decode(
        &cppn,
        &EsHyperneatConfig {
            iterations: 1,
            ..coarse_config()
        },
    );
    assert_eq!(one_round.genome.hidden_node_count(), 4);
    assert_eq!(one_round.genome.enabled_connection_count(), 24);
    assert_eq!(
        one_round
            .genome
            .connections()
            .iter()
            .filter(|edge| edge.from == edge.to)
            .count(),
        4
    );
    let until_stable = decode(
        &cppn,
        &EsHyperneatConfig {
            iterations: usize::MAX,
            ..coarse_config()
        },
    );
    assert_eq!(one_round, until_stable);
    assert_hidden_paths(&one_round);
}

#[test]
fn pruning_removes_hidden_branches_without_an_output_path() {
    // Outgoing input slices vary, but incoming output slices are constant.
    let cppn = linear_cppn([0.0, 0.0, 1.0, 0.0, 0.0]);
    let decoded = decode(&cppn, &coarse_config());
    assert_eq!(decoded.genome.nodes().len(), 3);
    assert!(decoded.genome.connections().is_empty());
    // Budgets apply before pruning: the four discarded hidden nodes still
    // count against the discovery budget.
    assert!(
        decode_es_hyperneat(
            &cppn,
            &[[0.0, -1.0]],
            &[[0.0, 1.0]],
            &EsHyperneatConfig {
                max_nodes: 6,
                ..coarse_config()
            }
        )
        .is_err()
    );
}

#[test]
fn incoming_output_slices_do_not_create_hidden_nodes() {
    // Outgoing input slice is constant; incoming output slice varies.
    let cppn = linear_cppn([1.0, 0.0, 0.0, 0.0, 0.0]);
    let decoded = decode(
        &cppn,
        &EsHyperneatConfig {
            max_nodes: 3,
            ..coarse_config()
        },
    );
    assert_eq!(decoded.genome.nodes().len(), 3);
    assert_eq!(decoded.genome.enabled_connection_count(), 0);
}

#[test]
fn tree_query_node_and_edge_limits_are_enforced_before_returning_a_graph() {
    let cppn = linear_cppn([2.0, 0.0, 1.0, 0.0, 0.0]);
    for settings in [
        EsHyperneatConfig {
            max_tree_nodes: 4,
            ..coarse_config()
        },
        EsHyperneatConfig {
            initial_depth: 2,
            max_depth: 2,
            max_tree_nodes: 20,
            ..coarse_config()
        },
        EsHyperneatConfig {
            max_queries: 39,
            ..coarse_config()
        },
        EsHyperneatConfig {
            max_nodes: 6,
            ..coarse_config()
        },
        EsHyperneatConfig {
            max_connections: 7,
            ..coarse_config()
        },
    ] {
        assert!(decode_es_hyperneat(&cppn, &[[0.0, -1.0]], &[[0.0, 1.0]], &settings).is_err());
    }
    let exact_budget = decode(
        &cppn,
        &EsHyperneatConfig {
            max_tree_nodes: 5,
            max_queries: 40,
            max_nodes: 7,
            max_connections: 8,
            ..coarse_config()
        },
    );
    assert_eq!(exact_budget.genome.hidden_node_count(), 4);
}

#[test]
fn invalid_settings_coordinates_and_nonfinite_arithmetic_are_rejected() {
    let cppn = linear_cppn([2.0, 0.0, 1.0, 0.0, 0.0]);
    for settings in [
        EsHyperneatConfig {
            initial_depth: 0,
            ..coarse_config()
        },
        EsHyperneatConfig {
            max_depth: 0,
            ..coarse_config()
        },
        EsHyperneatConfig {
            max_depth: 31,
            ..coarse_config()
        },
        EsHyperneatConfig {
            division_threshold: f64::NAN,
            ..coarse_config()
        },
        EsHyperneatConfig {
            variance_threshold: f64::INFINITY,
            ..coarse_config()
        },
        EsHyperneatConfig {
            band_threshold: -1.0,
            ..coarse_config()
        },
        EsHyperneatConfig {
            weight_output: 1,
            ..coarse_config()
        },
        EsHyperneatConfig {
            weight_scale: 0.0,
            ..coarse_config()
        },
        EsHyperneatConfig {
            agent_coordinate: Some(1.0),
            ..coarse_config()
        },
    ] {
        assert!(decode_es_hyperneat(&cppn, &[[0.0, -1.0]], &[[0.0, 1.0]], &settings).is_err());
    }
    assert!(decode_es_hyperneat(&cppn, &[], &[[0.0, 1.0]], &coarse_config()).is_err());
    assert!(
        decode_es_hyperneat(&cppn, &[[f64::NAN, 0.0]], &[[0.0, 1.0]], &coarse_config()).is_err()
    );
    let enormous_variance = linear_cppn([0.0, 0.0, f64::MAX, 0.0, 0.0]);
    assert!(
        decode_es_hyperneat(
            &enormous_variance,
            &[[0.0, -1.0]],
            &[[0.0, 1.0]],
            &coarse_config()
        )
        .is_err()
    );
    let overflowing_scale = linear_cppn([2.0, 0.0, 1.0, 0.0, 2.0]);
    assert!(
        decode_es_hyperneat(
            &overflowing_scale,
            &[[0.0, -1.0]],
            &[[0.0, 1.0]],
            &EsHyperneatConfig {
                weight_scale: f64::MAX,
                ..coarse_config()
            }
        )
        .is_err()
    );
}
