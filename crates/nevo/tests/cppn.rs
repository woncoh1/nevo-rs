//! CPPN functions, historical inheritance, numerical errors, and GES identity.

use nevo::algorithms::{Neat, NeatConfig, SearchError};
use nevo::neat::{
    CompatibilityConfig, ConnectionGene, Genome, InnovationTracker, MutationConfig, NeatError,
    NodeActivation, NodeGene, NodeKind, add_connection, compatibility_distance, crossover, mutate,
    split_connection,
};
use nevo::{Algorithm, Evaluated};
use rand_chacha::rand_core::RngCore;

fn node(id: u64, kind: NodeKind) -> NodeGene {
    NodeGene { id, kind }
}

fn link(innovation: u64, from: u64, to: u64, weight: f64) -> ConnectionGene {
    ConnectionGene {
        innovation,
        from,
        to,
        weight,
        enabled: true,
    }
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

struct FixedDraws {
    value: u64,
    calls: usize,
}

impl FixedDraws {
    fn new(value: u64) -> Self {
        Self { value, calls: 0 }
    }
}

impl RngCore for FixedDraws {
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u64(&mut self) -> u64 {
        self.calls += 1;
        self.value
    }

    fn fill_bytes(&mut self, destination: &mut [u8]) {
        for chunk in destination.chunks_mut(8) {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes()[..chunk.len()]);
        }
    }
}

#[test]
fn functions_match_known_values_and_reject_nonfinite_results() {
    use NodeActivation::{Absolute, Gaussian, Linear, Sigmoid, Sine, Square, Tanh};
    close(Sigmoid.apply(0.0).unwrap(), 0.5);
    close(Sigmoid.apply(-1.0).unwrap(), 1.0 / (1.0 + 4.9_f64.exp()));
    close(Tanh.apply(0.0).unwrap(), 0.0);
    close(Gaussian.apply(-2.0).unwrap(), (-4.0_f64).exp());
    close(Sine.apply(std::f64::consts::FRAC_PI_2).unwrap(), 1.0);
    assert_eq!(Linear.apply(-3.0), Ok(-3.0));
    assert_eq!(Absolute.apply(-3.0), Ok(3.0));
    assert_eq!(Square.apply(-3.0), Ok(9.0));
    assert_eq!(Sigmoid.apply(f64::MAX), Ok(1.0));
    assert_eq!(Sigmoid.apply(-f64::MAX), Ok(0.0));
    assert_eq!(Gaussian.apply(f64::MAX), Ok(0.0));
    assert_eq!(Gaussian.apply(-f64::MAX), Ok(0.0));
    assert!(matches!(
        Square.apply(f64::MAX),
        Err(NeatError::Numerical(_))
    ));
    for function in [Sigmoid, Tanh, Gaussian, Sine, Linear, Absolute, Square] {
        for input in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(function.apply(input).is_err());
        }
    }
}

#[test]
fn feedforward_cppn_composes_square_and_sine_in_topological_order() {
    // Output ID precedes hidden ID: execution must follow edges, not storage order.
    let mut genome = Genome::new(
        vec![
            node(0, NodeKind::Input),
            node(1, NodeKind::Bias),
            node(2, NodeKind::Output),
            node(3, NodeKind::Hidden),
        ],
        vec![link(0, 0, 3, 1.0), link(1, 3, 2, 1.0)],
    )
    .unwrap();
    genome.set_activation(3, NodeActivation::Square).unwrap();
    genome.set_activation(2, NodeActivation::Sine).unwrap();
    let network = genome.compile().unwrap();
    for x in [-2.0_f64, -0.7, 0.0, 0.7, 2.0] {
        close(network.forward(&[x]).unwrap()[0], (x * x).sin());
    }
    assert!(matches!(
        network.forward(&[f64::MAX]),
        Err(NeatError::Numerical(_))
    ));
}

#[test]
fn function_overrides_are_canonical_and_apply_only_to_neurons() {
    let tracker = InnovationTracker::new(1, 1).unwrap();
    let original = tracker.initial_genome(vec![1.0, 0.0]).unwrap();
    let mut genome = original.clone();
    assert_eq!(genome.activation(2), Ok(NodeActivation::Sigmoid));
    for id in [0, 1, 99] {
        assert!(genome.activation(id).is_err());
        assert!(genome.set_activation(id, NodeActivation::Sine).is_err());
        assert_eq!(genome, original);
    }
    genome.set_activation(2, NodeActivation::Linear).unwrap();
    assert_ne!(genome, original);
    tracker.validate_genome(&genome).unwrap();
    assert_eq!(
        compatibility_distance(&genome, &original, &CompatibilityConfig::default()),
        Ok(0.0)
    );
    genome.set_activation(2, NodeActivation::Sigmoid).unwrap();
    assert_eq!(genome, original);
}

#[test]
fn structural_changes_preserve_functions_and_crossover_inherits_unique_nodes() {
    let mut tracker = InnovationTracker::new(1, 1).unwrap();
    let mut parent = tracker.initial_genome(vec![0.4, 0.2]).unwrap();
    parent.set_activation(2, NodeActivation::Tanh).unwrap();
    let mut child = parent.clone();
    assert!(split_connection(&mut child, &mut tracker, 0).unwrap());
    let hidden = child
        .nodes()
        .iter()
        .find(|node| node.kind == NodeKind::Hidden)
        .unwrap()
        .id;
    assert_eq!(child.activation(hidden), Ok(NodeActivation::Sigmoid));
    assert_eq!(child.activation(2), Ok(NodeActivation::Tanh));
    child
        .set_activation(hidden, NodeActivation::Gaussian)
        .unwrap();
    assert!(add_connection(&mut child, &mut tracker, 1, hidden, -0.3).unwrap());
    assert_eq!(child.activation(hidden), Ok(NodeActivation::Gaussian));
    assert_eq!(child.activation(2), Ok(NodeActivation::Tanh));
    let crossed = crossover(&child, 2.0, &parent, 1.0, 0.75, &mut FixedDraws::new(0)).unwrap();
    assert_eq!(crossed.activation(hidden), Ok(NodeActivation::Gaussian));
    assert_eq!(crossed.activation(2), Ok(NodeActivation::Tanh));
    tracker.validate_genome(&crossed).unwrap();
}

#[test]
fn crossover_samples_different_functions_but_never_draws_for_equal_functions() {
    let tracker = InnovationTracker::new(1, 1).unwrap();
    let mut left = tracker.initial_genome(vec![0.4, 0.2]).unwrap();
    let mut right = left.clone();
    left.set_activation(2, NodeActivation::Linear).unwrap();
    right.set_activation(2, NodeActivation::Sine).unwrap();
    for (draw, expected) in [
        (0, NodeActivation::Linear),
        (u64::MAX, NodeActivation::Sine),
    ] {
        let mut rng = FixedDraws::new(draw);
        let child = crossover(&left, 1.0, &right, 1.0, 0.75, &mut rng).unwrap();
        assert_eq!(child.activation(2), Ok(expected));
        assert_eq!(rng.calls, 3); // Two matching connections and one differing function.
        let mut rng = FixedDraws::new(draw);
        let identical = crossover(&left, 1.0, &left, 1.0, 0.75, &mut rng).unwrap();
        assert_eq!(identical, left);
        assert_eq!(rng.calls, 2);
    }
}

#[test]
fn mutation_samples_functions_only_when_adding_nodes() {
    let config = MutationConfig {
        weight_probability: 0.0,
        add_node_probability: 1.0,
        add_connection_probability: 0.0,
        new_node_activations: vec![NodeActivation::Gaussian, NodeActivation::Sine],
        ..MutationConfig::default()
    };
    let mut tracker = InnovationTracker::new(1, 1).unwrap();
    let original = tracker.initial_genome(vec![1.0, 0.0]).unwrap();
    let mut genome = original.clone();
    let mut rng = FixedDraws::new(u64::MAX);
    mutate(&mut genome, &mut tracker, &config, &mut rng).unwrap();
    let hidden = genome
        .nodes()
        .iter()
        .find(|node| node.kind == NodeKind::Hidden)
        .unwrap()
        .id;
    assert_eq!(genome.activation(hidden), Ok(NodeActivation::Sine));
    assert_eq!(rng.calls, 5);

    let mut singleton = original.clone();
    let mut rng = FixedDraws::new(u64::MAX);
    let singleton_config = MutationConfig {
        new_node_activations: vec![NodeActivation::Gaussian],
        ..config.clone()
    };
    mutate(&mut singleton, &mut tracker, &singleton_config, &mut rng).unwrap();
    assert_eq!(singleton.activation(hidden), Ok(NodeActivation::Gaussian));
    assert_eq!(rng.calls, 4);

    let mut empty = Genome::new(original.nodes().to_vec(), vec![]).unwrap();
    let mut rng = FixedDraws::new(u64::MAX);
    mutate(&mut empty, &mut tracker, &config, &mut rng).unwrap();
    assert_eq!(empty.hidden_node_count(), 0);
    assert_eq!(rng.calls, 3);

    let mut invalid = config;
    invalid.new_node_activations.clear();
    let before = genome.clone();
    assert!(matches!(
        mutate(&mut genome, &mut tracker, &invalid, &mut rng),
        Err(NeatError::InvalidConfig(_))
    ));
    assert_eq!(genome, before);
}

#[test]
fn recurrent_function_failure_preserves_committed_state_and_reset_replays() {
    let mut genome = Genome::new_recurrent(
        vec![
            node(0, NodeKind::Input),
            node(1, NodeKind::Bias),
            node(2, NodeKind::Output),
        ],
        vec![link(0, 0, 2, 1.0), link(1, 2, 2, 1.0)],
    )
    .unwrap();
    genome.set_activation(2, NodeActivation::Square).unwrap();
    let mut network = genome.compile_recurrent().unwrap();
    assert_eq!(network.step(&[2.0]).unwrap(), [4.0]);
    let mut control = network.clone();
    assert!(matches!(
        network.step(&[f64::MAX]),
        Err(NeatError::Numerical(_))
    ));
    assert_eq!(network.step(&[0.0]), control.step(&[0.0]));
    network.reset();
    assert_eq!(network.step(&[2.0]).unwrap(), [4.0]);
}

#[test]
fn cppn_uses_existing_ges_and_rejects_function_tampering() {
    let mut config = NeatConfig::cppn(1, 1, 79);
    config.population = 6;
    config.mutation.add_node_probability = 1.0;
    config.champion_min_offspring = 100;
    let choices = config.mutation.new_node_activations.clone();
    let mut search = Neat::new(config.clone()).unwrap();
    let mut control = Neat::new(config).unwrap();
    let jobs = search.generate().unwrap();
    assert_eq!(jobs, control.generate().unwrap());
    for job in &jobs {
        assert_eq!(job.input.activation(2), Ok(NodeActivation::Tanh));
        let expected =
            (0.5 * job.input.connections()[0].weight + job.input.connections()[1].weight).tanh();
        close(
            job.input.compile().unwrap().forward(&[0.5]).unwrap()[0],
            expected,
        );
    }
    let valid: Vec<_> = jobs
        .into_iter()
        .map(|job| Evaluated { job, output: 1.0 })
        .collect();
    let mut changed = valid.clone();
    changed[0]
        .job
        .input
        .set_activation(2, NodeActivation::Linear)
        .unwrap();
    assert!(matches!(
        search.select(changed),
        Err(NeatError::Protocol(SearchError::InvalidResults(_)))
    ));
    assert!(search.parents().is_empty());
    assert_eq!(search.batches(), 0);
    search.select(valid.clone()).unwrap();
    control.select(valid).unwrap();
    let next = search.generate().unwrap();
    assert_eq!(next, control.generate().unwrap());
    for job in next {
        assert_eq!(job.input.hidden_node_count(), 1);
        assert_eq!(job.input.activation(2), Ok(NodeActivation::Tanh));
        for node in job
            .input
            .nodes()
            .iter()
            .filter(|node| node.kind == NodeKind::Hidden)
        {
            assert!(choices.contains(&job.input.activation(node.id).unwrap()));
        }
    }
}
