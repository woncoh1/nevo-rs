//! Fixed-budget Chapter 4 toy experiments with complete winner exports.
//!
//! `cargo run --release -p nevo --example ch04_indirect -- OUTPUT`
//! Add `--smoke` for one seed and three small batches. Existing nonempty output
//! directories are rejected. The manifest is written before any evolution.

mod ch04_support;

use ch04_support::{Logs, csv, manifest, save_genome};
use nevo::algorithms::{CmaEs, CmaEsConfig, Neat, NeatConfig};
use nevo::indirect::{
    AttentionSelector, DecodedSubstrate, HyperneatConfig, ImagePatches, LayerMapping, Substrate,
    image_patches,
};
use nevo::neat::{Genome, NodeActivation};
use nevo::nn::{Activation, Mlp};
use nevo::{Algorithm, Evaluated};
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Protocol {
    smoke: bool,
    seeds: Vec<u64>,
    batches: usize,
    neat_population: usize,
    attention_population: usize,
}

impl Protocol {
    fn neat(&self, inputs: usize, seed: u64) -> NeatConfig {
        let mut config = NeatConfig::cppn(inputs, 1, seed);
        config.population = self.neat_population;
        config
    }

    fn cma(&self, seed: u64) -> CmaEsConfig {
        let mut config = CmaEsConfig::new(vec![0.0; 14], seed);
        config.population = self.attention_population;
        config
    }
}

#[derive(Clone, Copy)]
enum Experiment {
    Regular,
    LessRegular,
    Hyperneat,
}

impl Experiment {
    fn id(self) -> &'static str {
        match self {
            Self::Regular => "cppn_regular",
            Self::LessRegular => "cppn_less_regular",
            Self::Hyperneat => "hyperneat",
        }
    }

    fn inputs(self) -> usize {
        if matches!(self, Self::Hyperneat) {
            4
        } else {
            2
        }
    }
}

fn hyper_config() -> HyperneatConfig {
    HyperneatConfig {
        weight_threshold: 0.0,
        weight_scale: 1.0,
        activation: NodeActivation::Linear,
        ..HyperneatConfig::default()
    }
}

fn mse(pairs: impl IntoIterator<Item = (f64, f64)>) -> Result<f64> {
    let mut sum = 0.0;
    let mut count = 0;
    for (expected, actual) in pairs {
        sum += (expected - actual).powi(2);
        count += 1;
    }
    if count == 0 || !sum.is_finite() {
        return Err("MSE needs nonempty finite observations".into());
    }
    Ok(sum / count as f64)
}

fn image_values(genome: &Genome, side: usize, experiment: Experiment) -> Result<Vec<(f64, f64)>> {
    let network = genome.compile()?;
    let mut values = Vec::with_capacity(side * side);
    for row in 0..side {
        for column in 0..side {
            let x = -1.0 + 2.0 * (column as f64 + 0.5) / side as f64;
            let y = -1.0 + 2.0 * (row as f64 + 0.5) / side as f64;
            let regular = (1.5 * (4.0 * x.hypot(y)).sin()).tanh();
            let target = if matches!(experiment, Experiment::LessRegular) {
                0.65 * regular + 0.35 * (13.0 * x + 7.0 * y).sin()
            } else {
                regular
            };
            values.push((target, network.forward(&[x, y])?[0]));
        }
    }
    Ok(values)
}

fn coordinate(index: usize, size: usize) -> f64 {
    -1.0 + 2.0 * index as f64 / (size - 1) as f64
}

fn expected_weight(source: usize, target: usize, size: usize) -> f64 {
    0.8 * (-3.0 * (coordinate(source, size) - coordinate(target, size)).powi(2)).exp()
}

fn decode(genome: &Genome, size: usize) -> Result<DecodedSubstrate> {
    let layers = [-1.0, 1.0]
        .into_iter()
        .map(|y| (0..size).map(|i| [coordinate(i, size), y]).collect())
        .collect();
    Ok(Substrate::new(layers)?.decode(
        &genome.compile()?,
        &[LayerMapping::default()],
        &hyper_config(),
    )?)
}

fn substrate_mse(decoded: &DecodedSubstrate, size: usize) -> Result<f64> {
    let controller = decoded.genome.compile()?;
    let mut pairs = Vec::with_capacity(size * size);
    for source in 0..size {
        let mut basis = vec![0.0; size];
        basis[source] = 1.0;
        for (target, actual) in controller.forward(&basis)?.into_iter().enumerate() {
            pairs.push((expected_weight(source, target, size), actual));
        }
    }
    mse(pairs)
}

fn save_substrate(
    logs: &mut Logs,
    seed: u64,
    size: usize,
    decoded: &DecodedSubstrate,
) -> Result<()> {
    for source in 0..size {
        for target in 0..size {
            let weight = decoded
                .genome
                .connections()
                .iter()
                .find(|gene| gene.from == source as u64 && gene.to == (size + 1 + target) as u64)
                .map_or(0.0, |gene| gene.weight);
            writeln!(
                logs.substrate,
                "hyperneat,{seed},{size},{source},{target},{},{weight}",
                expected_weight(source, target, size)
            )?;
        }
    }
    Ok(())
}

fn run_neat(
    directory: &Path,
    logs: &mut Logs,
    protocol: &Protocol,
    experiment: Experiment,
    seed: u64,
) -> Result<()> {
    let id = experiment.id();
    let mut search = Neat::new(protocol.neat(experiment.inputs(), seed))?;
    let mut initial = 0.0;
    for batch in 1..=protocol.batches {
        let mut evaluated = Vec::new();
        for job in search.generate()? {
            let loss = match experiment {
                Experiment::Hyperneat => substrate_mse(&decode(&job.input, 5)?, 5)?,
                _ => mse(image_values(&job.input, 12, experiment)?)?,
            };
            evaluated.push(Evaluated {
                job,
                output: 1.0 / (1.0 + loss),
            });
        }
        search.select(evaluated)?;
        let loss = 1.0 / search.best().expect("evaluated population").output - 1.0;
        if batch == 1 {
            initial = loss;
        }
        writeln!(
            logs.curves,
            "{id},{seed},{batch},{},{loss}",
            search.evaluations()
        )?;
    }
    let winner = search.best().expect("evaluated population");
    let train = 1.0 / winner.output - 1.0;
    let test = match experiment {
        Experiment::Hyperneat => {
            let training = decode(&winner.job.input, 5)?;
            save_substrate(logs, seed, 5, &training)?;
            writeln!(
                logs.diagnostics,
                "{id},{seed},training_weights,{},0,0",
                training.cppn_queries
            )?;
            let transfer = decode(&winner.job.input, 9)?;
            save_substrate(logs, seed, 9, &transfer)?;
            writeln!(
                logs.diagnostics,
                "{id},{seed},resolution_transfer,{},9,0",
                transfer.cppn_queries
            )?;
            substrate_mse(&transfer, 9)?
        }
        _ => {
            let values = image_values(&winner.job.input, 25, experiment)?;
            for (index, &(target, prediction)) in values.iter().enumerate() {
                writeln!(
                    logs.images,
                    "{id},{seed},25,{},{},{target},{prediction}",
                    index / 25,
                    index % 25
                )?;
            }
            writeln!(logs.diagnostics, "{id},{seed},held_out_grid,625,0,0")?;
            mse(values)?
        }
    };
    save_genome(
        directory,
        &format!("{id}_seed{seed}"),
        winner,
        protocol.neat_population,
    )?;
    writeln!(
        logs.runs,
        "{id},{seed},{},{initial},{train},{test},{},{}",
        search.evaluations(),
        winner.job.input.hidden_node_count(),
        winner.job.input.enabled_connection_count()
    )?;
    logs.flush()?;
    println!("{id} seed {seed}: train MSE {initial:.6} -> {train:.6}; test {test:.6}");
    Ok(())
}

struct AttentionCase {
    patches: ImagePatches,
    target: [f64; 2],
}

fn attention_cases(changed: bool) -> Result<Vec<AttentionCase>> {
    let nuisance = if changed {
        [
            [0.65; 4],
            [0.75, 0.75, 0.45, 0.45],
            [0.75, 0.45, 0.75, 0.45],
            [0.45, 0.75, 0.75, 0.45],
        ]
    } else {
        [
            [0.15; 4],
            [0.4, 0.4, 0.1, 0.1],
            [0.4, 0.1, 0.4, 0.1],
            [0.1, 0.4, 0.4, 0.1],
        ]
    };
    let mut cases = Vec::new();
    for sample in 0..16 {
        let mut image = vec![0.0; 64];
        for patch in 0..16 {
            let pattern = if patch == sample {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                nuisance[(sample + 3 * patch) % 4]
            };
            for (pixel, value) in pattern.into_iter().enumerate() {
                image[(2 * (patch / 4) + pixel / 2) * 8 + 2 * (patch % 4) + pixel % 2] = value;
            }
        }
        let patches = image_patches(&image, 8, 8, 1, 2, 2)?;
        let center = patches.selected_centers(&[sample])?;
        cases.push(AttentionCase {
            patches,
            target: [center[0], center[1]],
        });
    }
    Ok(cases)
}

fn attention_predictions(
    parameters: &[f64],
    cases: &[AttentionCase],
) -> Result<Vec<(Vec<f64>, usize)>> {
    let selector = AttentionSelector::new(4, 1, parameters[..8].to_vec())?;
    let controller = Mlp::new(&[2, 2], &[Activation::Identity], parameters[8..].to_vec())?;
    cases
        .iter()
        .map(|case| {
            let selected = selector.select(&case.patches.values, 1)?;
            let output = controller.forward(&case.patches.selected_centers(&selected.indices)?)?;
            Ok((output, selected.indices[0]))
        })
        .collect()
}

fn attention_mse(cases: &[AttentionCase], predictions: &[(Vec<f64>, usize)]) -> Result<f64> {
    mse(cases
        .iter()
        .zip(predictions)
        .flat_map(|(case, (prediction, _))| {
            case.target.into_iter().zip(prediction.iter().copied())
        }))
}

fn run_attention(directory: &Path, logs: &mut Logs, protocol: &Protocol, seed: u64) -> Result<()> {
    let cases = attention_cases(false)?;
    let mut search = CmaEs::new(protocol.cma(seed))?;
    let mut initial = 0.0;
    for batch in 1..=protocol.batches {
        let mut evaluated = Vec::new();
        for job in search.generate()? {
            let output = attention_mse(&cases, &attention_predictions(&job.input, &cases)?)?;
            evaluated.push(Evaluated { job, output });
        }
        search.select(evaluated)?;
        let loss = search.best().expect("evaluated population").output;
        if batch == 1 {
            initial = loss;
        }
        writeln!(
            logs.curves,
            "attention,{seed},{batch},{},{loss}",
            search.evaluations()
        )?;
    }
    let winner = search.best().expect("evaluated population");
    let mut test = 0.0;
    for (condition, cases) in [
        ("train", cases),
        ("changed_background", attention_cases(true)?),
    ] {
        let predictions = attention_predictions(&winner.job.input, &cases)?;
        if condition == "changed_background" {
            test = attention_mse(&cases, &predictions)?;
        }
        for (sample, (case, (prediction, selected))) in cases.iter().zip(predictions).enumerate() {
            writeln!(
                logs.attention,
                "{seed},{condition},{sample},{},{},{},{},{selected}",
                case.target[0], case.target[1], prediction[0], prediction[1]
            )?;
        }
        writeln!(logs.diagnostics, "attention,{seed},{condition},0,16,16")?;
    }
    let mut parameters = csv(
        directory,
        &format!("attention_seed{seed}.parameters.csv"),
        "index,value",
    )?;
    for (index, value) in winner.job.input.iter().enumerate() {
        writeln!(parameters, "{index},{value}")?;
    }
    parameters.flush()?;
    fs::write(
        directory.join(format!("attention_seed{seed}.metadata.txt")),
        format!(
            "encoding=AttentionSelector+Mlp\nparameters=Q[4,1],K[4,1],Mlp[2,2]\nselector_order=row-major Q then K; no biases\ncontroller_order=output neuron, input weights, bias\ncontroller_activation=Identity\nretrieval=top-1 normalized row,column center\nselected_job_id={}\nselected_batch={}\ntrain_mse={}\n",
            winner.job.id.0,
            winner.job.id.0 as usize / protocol.attention_population + 1,
            winner.output
        ),
    )?;
    writeln!(
        logs.runs,
        "attention,{seed},{},{initial},{},{test},,",
        search.evaluations(),
        winner.output
    )?;
    logs.flush()?;
    println!(
        "attention seed {seed}: train MSE {initial:.6} -> {:.6}; changed background {test:.6}",
        winner.output
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut smoke = false;
    let mut directory = None;
    for argument in std::env::args().skip(1) {
        if argument == "--smoke" {
            smoke = true;
        } else if argument.starts_with('-') || directory.is_some() {
            return Err("usage: ch04_indirect [OUTPUT] [--smoke]".into());
        } else {
            directory = Some(PathBuf::from(argument));
        }
    }
    let directory = directory.unwrap_or_else(|| PathBuf::from("results/ch04"));
    if directory.exists() && fs::read_dir(&directory)?.next().is_some() {
        return Err("output directory is nonempty; choose a new directory".into());
    }
    fs::create_dir_all(&directory)?;
    let protocol = Protocol {
        smoke,
        seeds: if smoke { vec![0] } else { (0..5).collect() },
        batches: if smoke { 3 } else { 64 },
        neat_population: if smoke { 8 } else { 64 },
        attention_population: if smoke { 8 } else { 24 },
    };
    manifest(&directory, &protocol)?;
    let mut logs = Logs::new(&directory)?;
    for &seed in &protocol.seeds {
        for experiment in [
            Experiment::Regular,
            Experiment::LessRegular,
            Experiment::Hyperneat,
        ] {
            run_neat(&directory, &mut logs, &protocol, experiment, seed)?;
        }
        run_attention(&directory, &mut logs, &protocol, seed)?;
    }
    logs.flush()
}
