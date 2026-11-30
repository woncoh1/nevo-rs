//! Deterministic Chapter 4 building blocks, using only the public API.
//!
//! These small known cases illustrate encodings and execution conventions.
//! They run no evolutionary search or published research experiment.

use std::error::Error;

use nevo::indirect::{
    EsHyperneatConfig, HyperneatConfig, LayerMapping, Material, Substrate, decode_es_hyperneat,
    decode_voxels, hebbian_step, inverse_dct2, reaction_diffusion_step, rewrite_lsystem,
};
use nevo::neat::{FeedForwardNetwork, InnovationTracker, NeatError, NodeActivation};
use nevo::nn::{Activation, Mlp, RnnCell, TrainingExample};

fn main() -> Result<(), Box<dyn Error>> {
    println!("Chapter 4: deterministic encoding walkthrough");
    developmental_rules()?;
    local_learning()?;
    compressed_weights()?;
    hypernetworks()?;
    voxel_morphology()?;
    multiagent_controllers()?;
    adaptive_substrate()?;
    Ok(())
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12);
}

// Rows are input weights followed by bias. These deliberately simple CPPNs
// use linear outputs, making their geometric fields independently checkable.
fn linear_cppn(rows: &[&[f64]]) -> Result<FeedForwardNetwork, NeatError> {
    let inputs = rows[0].len() - 1;
    let tracker = InnovationTracker::new(inputs, rows.len())?;
    let mut genome =
        tracker.initial_genome(rows.iter().flat_map(|row| row.iter().copied()).collect())?;
    for output in 0..rows.len() {
        genome.set_activation((inputs + 1 + output) as u64, NodeActivation::Linear)?;
    }
    genome.compile()
}

fn developmental_rules() -> Result<(), Box<dyn Error>> {
    // Each rewrite reads the previous generation; the bound counts symbols.
    let word = rewrite_lsystem("A", &[('A', "AB"), ('B', "A")], 4, 32)?;
    assert_eq!(word, "ABAABABA");
    println!("L-system: A after four rewrites = {word}");

    // One chemical on a periodic 3x3 grid. At D*dt=0.25, one center pulse
    // spreads equally to its four neighbors. The chosen reaction rate is zero.
    let mut field = vec![[0.0]; 9];
    field[4] = [1.0];
    let next = reaction_diffusion_step(&field, 3, 3, [0.25], 1.0, |_| [0.0])?;
    assert_eq!(next[4], [0.0]);
    for neighbor in [1, 3, 5, 7] {
        assert_eq!(next[neighbor], [0.25]);
    }
    let mass: f64 = next.iter().map(|cell| cell[0]).sum();
    close(mass, 1.0);
    println!(
        "Reaction-diffusion: center {:.2}, mass {mass:.2} (zero reaction)",
        next[4][0]
    );
    Ok(())
}

fn local_learning() -> Result<(), Box<dyn Error>> {
    let weight = hebbian_step(0.5, 2.0, 3.0, 0.1, 0.2)?;
    close(weight, 1.0); // 0.5 + 0.1*2*3 - 0.2*0.5.
    println!("Hebbian update: weight 0.50 -> {weight:.2}");

    // Baldwinian-style evaluation: adapt a copy, then evaluate its learned
    // behavior. Inherited weights remain unchanged; no write-back is hidden.
    let inherited = Mlp::new(&[1, 1], &[Activation::Identity], vec![0.0, 0.0])?;
    let examples = [TrainingExample {
        input: vec![1.0],
        target: vec![1.0],
    }];
    let mut learned = inherited.clone();
    let before = learned.train_step(&examples, 0.25)?;
    let after = learned.mse(&examples)?;
    assert_eq!(inherited.parameters(), [0.0, 0.0]);
    assert_eq!(learned.parameters(), [0.5, 0.5]);
    close(before, 1.0);
    close(after, 0.0);
    println!(
        "Local learning: inherited {:?}, learned {:?}, loss {before:.2} -> {after:.2}",
        inherited.parameters(),
        learned.parameters()
    );
    Ok(())
}

fn compressed_weights() -> Result<(), Box<dyn Error>> {
    // An orthonormal 2x2 inverse DCT maps a DC coefficient of two to four
    // unit weights. Higher frequencies are omitted, so they are zero.
    let weights = inverse_dct2(&[vec![2.0]], 2, 2)?;
    for &value in weights.iter().flatten() {
        close(value, 1.0);
    }
    println!(
        "DCT: one coefficient produces four weights, each {:.2}",
        weights[0][0]
    );
    Ok(())
}

fn hypernetworks() -> Result<(), Box<dyn Error>> {
    // A hypernetwork outputs the target model's flat [weight, bias] vector.
    // At context=0.5, [2*context, 1-context] gives target y=x+0.5.
    let generator = Mlp::new(&[1, 2], &[Activation::Identity], vec![2.0, 0.0, -1.0, 1.0])?;
    let parameters = generator.forward(&[0.5])?;
    let target = Mlp::new(&[1, 1], &[Activation::Identity], parameters)?;
    let prediction = target.forward(&[2.0])?[0];
    close(prediction, 2.5);
    println!(
        "Hypernetwork: target parameters {:?}, output {prediction:.2}",
        target.parameters()
    );

    // A dynamic hypernetwork regenerates RNN weights before each tick, using
    // the previous state as context. RNN state is carried explicitly.
    let dynamic = Mlp::new(
        &[1, 3],
        &[Activation::Identity],
        vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    )?; // RNN parameter order: input weight, recurrent weight, bias.
    let mut state = vec![0.0];
    let mut states = Vec::new();
    for input in [1.0, 0.0] {
        let cell = RnnCell::new(1, 1, dynamic.forward(&state)?)?;
        state = cell.step(&[input], &state)?;
        states.push(state[0]);
    }
    close(states[0], 1.0_f64.tanh());
    close(states[1], (1.0_f64.tanh().powi(2)).tanh());
    println!(
        "Dynamic hypernetwork: states {:.6}, {:.6}",
        states[0], states[1]
    );
    Ok(())
}

fn voxel_morphology() -> Result<(), Box<dyn Error>> {
    // Inputs are x,y,z,r. Occupancy is 1.1-r, so a 3x3x3 grid contains
    // the center and its six axial neighbors. Material channels encode phase.
    let cppn = linear_cppn(&[
        &[0.0, 0.0, 0.0, -1.0, 1.1], // Occupancy.
        &[0.0, 0.0, 0.0, 0.0, 0.0],  // Soft.
        &[0.0, 0.0, 0.0, 0.0, 0.0],  // Rigid.
        &[1.0, 0.0, 0.0, 0.0, 1.0],  // Active.
        &[-1.0, 0.0, 0.0, 0.0, 1.0], // Counterphase.
    ])?;
    let grid = decode_voxels(&cppn, [3, 3, 3], 0.0)?;
    let active = grid
        .materials
        .iter()
        .filter(|&&m| m == Some(Material::Active))
        .count();
    let counterphase = grid
        .materials
        .iter()
        .filter(|&&m| m == Some(Material::Counterphase))
        .count();
    assert_eq!(
        (grid.occupied_before_pruning, active, counterphase),
        (7, 6, 1)
    );
    println!("Voxel morphology: 7/27 occupied, {active} active and {counterphase} counterphase");
    // Material labels describe morphology; this example runs no physics.
    Ok(())
}

fn multiagent_controllers() -> Result<(), Box<dyn Error>> {
    // Inputs are x1,y1,x2,y2,role. One shared CPPN produces weight=2+role.
    let cppn = linear_cppn(&[&[0.0, 0.0, 0.0, 0.0, 1.0, 2.0]])?;
    let substrate = Substrate::new(vec![vec![[-1.0, 0.0]], vec![[1.0, 0.0]]])?;
    let roles = [-1.0, 0.0, 1.0];
    let mut outputs = Vec::new();
    for role in roles {
        let controller = substrate.decode(
            &cppn,
            &[LayerMapping::default()],
            &HyperneatConfig {
                weight_threshold: 0.0,
                weight_scale: 1.0,
                activation: NodeActivation::Linear,
                agent_coordinate: Some(role),
                ..HyperneatConfig::default()
            },
        )?;
        outputs.push(controller.genome.compile()?.forward(&[2.0])?[0]);
    }
    assert_eq!(outputs, [2.0, 4.0, 6.0]);
    println!("Multiagent HyperNEAT: roles {roles:?}, controller outputs {outputs:?}");
    Ok(())
}

fn adaptive_substrate() -> Result<(), Box<dyn Error>> {
    // w=2*x1+x2: four hidden positions at (+/-0.5,+/-0.5) survive band
    // extraction. Fixed depth one keeps this particular example hand-checkable.
    let cppn = linear_cppn(&[&[2.0, 0.0, 1.0, 0.0, 0.0]])?;
    let decoded = decode_es_hyperneat(
        &cppn,
        &[[0.0, -1.0]],
        &[[0.0, 1.0]],
        &EsHyperneatConfig {
            initial_depth: 1,
            max_depth: 1,
            band_threshold: 0.75,
            iterations: 0,
            weight_scale: 1.0,
            activation: NodeActivation::Linear,
            max_tree_nodes: 5,
            max_nodes: 7,
            max_connections: 8,
            max_queries: 40,
            ..EsHyperneatConfig::default()
        },
    )?;
    assert_eq!(decoded.genome.hidden_node_count(), 4);
    assert_eq!(decoded.genome.enabled_connection_count(), 8);
    println!(
        "ES-HyperNEAT: 4 hidden nodes, 8 links, {} CPPN queries",
        decoded.cppn_queries
    );
    // Every neuron-source edge has a one-tick delay, even in this acyclic case.
    let mut controller = decoded.genome.compile_recurrent()?;
    let ticks = [controller.step(&[1.0])?[0], controller.step(&[0.0])?[0]];
    assert_eq!(ticks, [0.0, 2.0]);
    controller.reset();
    assert_eq!(controller.step(&[1.0])?, [0.0]);
    println!("ES timing: pulse outputs {ticks:?}; reset starts at 0.0");
    Ok(())
}
