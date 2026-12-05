//! Matched direct/indirect matrix fitting and zero-training resolution transfer.
//!
//! `cargo run -p nevo --example ch04_compare --release --locked -- OUTPUT`
//! Add `--smoke` to check the complete pipeline with small budgets.

#[path = "ch04_compare/models.rs"]
mod models;

use models::{FIXED_PARAMETERS, Target};
use nevo::algorithms::{CmaEs, CmaEsConfig, Neat, NeatConfig};
use nevo::neat::{Genome, NodeKind};
use nevo::{Algorithm, Evaluated};
use std::error::Error;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Csv = BufWriter<File>;

const TRAIN_SIZES: [usize; 2] = [5, 9];
const TEST_SIZES: [usize; 4] = [5, 9, 17, 33];
const THRESHOLD_NMSE: f64 = 0.01;

struct Protocol {
    smoke: bool,
    seeds: Vec<u64>,
    population: usize,
    batches: usize,
    timing_repeats: usize,
    decode_iterations: usize,
    inference_iterations: usize,
}

impl Protocol {
    fn new(smoke: bool) -> Self {
        Self {
            smoke,
            seeds: if smoke { vec![0] } else { (0..5).collect() },
            population: if smoke { 8 } else { 64 },
            batches: if smoke { 3 } else { 64 },
            timing_repeats: if smoke { 3 } else { 5 },
            decode_iterations: if smoke { 1 } else { 10 },
            inference_iterations: if smoke { 5 } else { 100 },
        }
    }

    fn cma(&self, dimensions: usize, seed: u64) -> CmaEsConfig {
        let mut config = CmaEsConfig::new(vec![0.0; dimensions], seed);
        config.population = self.population;
        config
    }

    fn neat(&self, seed: u64) -> NeatConfig {
        let mut config = NeatConfig::cppn(4, 1, seed);
        config.population = self.population;
        config
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    DirectCma,
    CppnCma,
    CppnNeat,
}

impl Method {
    fn id(self) -> &'static str {
        match self {
            Self::DirectCma => "direct_cma",
            Self::CppnCma => "cppn_cma",
            Self::CppnNeat => "cppn_neat",
        }
    }
}

enum Model {
    Direct(Vec<f64>),
    Fixed(Vec<f64>),
    Evolved(Genome),
}

impl Model {
    fn decode(&self, train_size: usize, test_size: usize) -> Result<Vec<f64>> {
        match self {
            Self::Direct(parameters) => {
                let weights = models::direct_weights(parameters);
                Ok(if train_size == test_size {
                    weights
                } else {
                    models::interpolate(&weights, train_size, test_size)
                })
            }
            Self::Fixed(parameters) => {
                models::decode_cppn(&models::fixed_cppn(parameters)?, test_size)
            }
            Self::Evolved(genome) => models::decode_cppn(genome, test_size),
        }
    }

    fn genome(&self) -> Result<Option<Genome>> {
        Ok(match self {
            Self::Direct(_) => None,
            Self::Fixed(parameters) => Some(models::fixed_cppn(parameters)?),
            Self::Evolved(genome) => Some(genome.clone()),
        })
    }
}

struct Curve {
    batch: usize,
    evaluations: usize,
    loss: f64,
}

struct Training<T> {
    input: T,
    job_id: u64,
    initial_loss: f64,
    loss: f64,
    first_hit: Option<usize>,
    curves: Vec<Curve>,
    evaluation_seconds: f64,
    optimizer_seconds: f64,
}

/// Keep reporting records alongside the public Generate–Evaluate–Select cycle.
/// NEAT reporting uses the same transformed-fitness ordering and earliest ties.
fn train<A: Algorithm<Output = f64>>(
    search: &mut A,
    protocol: &Protocol,
    expected: &[f64],
    maximizing: bool,
    mut decode: impl FnMut(&A::Input) -> Result<Vec<f64>>,
) -> Result<Training<A::Input>>
where
    A::Input: Clone,
{
    let target_variance = models::variance(expected);
    let mut best: Option<(A::Input, u64, f64, f64)> = None;
    let mut initial_loss = 0.0;
    let mut first_hit = None;
    let mut evaluations = 0;
    let mut curves = Vec::new();
    let mut evaluation_seconds = 0.0;
    let mut optimizer_seconds = 0.0;
    for batch in 1..=protocol.batches {
        let started = Instant::now();
        let jobs = search.generate()?;
        optimizer_seconds += started.elapsed().as_secs_f64();
        if jobs.len() != protocol.population {
            return Err("generated population differs from the declared budget".into());
        }
        let started = Instant::now();
        let mut evaluated = Vec::with_capacity(jobs.len());
        for job in jobs {
            let loss = models::mse(expected, &decode(&job.input)?);
            if !loss.is_finite() {
                return Err("nonfinite loss; the run stops without a fitness penalty".into());
            }
            evaluations += 1;
            if first_hit.is_none() && loss / target_variance <= THRESHOLD_NMSE {
                first_hit = Some(evaluations);
            }
            let output = if maximizing { 1.0 / (1.0 + loss) } else { loss };
            if best.as_ref().is_none_or(|(_, _, _, previous)| {
                if maximizing {
                    output > *previous
                } else {
                    output < *previous
                }
            }) {
                best = Some((job.input.clone(), job.id.0, loss, output));
            }
            evaluated.push(Evaluated { job, output });
        }
        evaluation_seconds += started.elapsed().as_secs_f64();
        let started = Instant::now();
        search.select(evaluated)?;
        optimizer_seconds += started.elapsed().as_secs_f64();
        let loss = best.as_ref().expect("nonempty evaluated batch").2;
        if batch == 1 {
            initial_loss = loss;
        }
        curves.push(Curve {
            batch,
            evaluations,
            loss,
        });
    }
    let (input, job_id, loss, _) = best.expect("positive declared batch count");
    Ok(Training {
        input,
        job_id,
        initial_loss,
        loss,
        first_hit,
        curves,
        evaluation_seconds,
        optimizer_seconds,
    })
}

fn csv(directory: &Path, filename: &str, header: &str) -> Result<Csv> {
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(directory.join(filename))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{header}")?;
    Ok(writer)
}

struct Logs {
    runs: Csv,
    curves: Csv,
    parameters: Csv,
    nodes: Csv,
    connections: Csv,
    transfer: Csv,
    oracle: Csv,
}

impl Logs {
    fn new(directory: &Path) -> Result<Self> {
        Ok(Self {
            runs: csv(
                directory,
                "runs.csv",
                "run_id,target,method,seed,train_size,population,batches,evaluations,initial_mse,train_mse,train_nmse,target_mean,target_variance,first_hit_evaluation,genotype_parameters,genotype_nodes,genotype_connections,enabled_connections,phenotype_weights,training_cppn_queries,training_weight_values,training_seconds,evaluation_seconds,optimizer_seconds,selected_job_id,selected_batch",
            )?,
            curves: csv(
                directory,
                "curves.csv",
                "run_id,batch,evaluations,train_mse,train_nmse",
            )?,
            parameters: csv(directory, "parameters.csv", "run_id,index,value")?,
            nodes: csv(directory, "nodes.csv", "run_id,id,kind,activation")?,
            connections: csv(
                directory,
                "connections.csv",
                "run_id,innovation,from,to,weight,enabled",
            )?,
            transfer: csv(
                directory,
                "transfer.csv",
                "run_id,test_size,new_pairs,mse,nmse,new_mse,target_variance,phenotype_weights,decode_seconds,inference_seconds,diagnostic_cppn_queries,diagnostic_inference_calls",
            )?,
            oracle: csv(
                directory,
                "oracle.csv",
                "target,train_size,test_size,new_pairs,mse,nmse,new_mse,target_variance",
            )?,
        })
    }

    fn flush(&mut self) -> Result<()> {
        for writer in [
            &mut self.runs,
            &mut self.curves,
            &mut self.parameters,
            &mut self.nodes,
            &mut self.connections,
            &mut self.transfer,
            &mut self.oracle,
        ] {
            writer.flush()?;
        }
        Ok(())
    }

    fn model(&mut self, id: &str, model: &Model) -> Result<(usize, usize, usize, usize)> {
        let parameter_count = match model {
            Model::Direct(values) | Model::Fixed(values) => {
                for (index, value) in values.iter().enumerate() {
                    writeln!(self.parameters, "{id},{index},{value}")?;
                }
                values.len()
            }
            Model::Evolved(genome) => genome.connections().len(),
        };
        let Some(genome) = model.genome()? else {
            return Ok((parameter_count, 0, 0, 0));
        };
        for node in genome.nodes() {
            let activation = match node.kind {
                NodeKind::Hidden | NodeKind::Output => format!("{:?}", genome.activation(node.id)?),
                _ => String::new(),
            };
            writeln!(self.nodes, "{id},{},{:?},{activation}", node.id, node.kind)?;
        }
        for connection in genome.connections() {
            writeln!(
                self.connections,
                "{id},{},{},{},{},{}",
                connection.innovation,
                connection.from,
                connection.to,
                connection.weight,
                connection.enabled
            )?;
        }
        Ok((
            parameter_count,
            genome.nodes().len(),
            genome.connections().len(),
            genome.enabled_connection_count(),
        ))
    }
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(String::new, |value| value.to_string())
}

fn time_calls<T>(
    repeats: usize,
    iterations: usize,
    mut call: impl FnMut() -> Result<T>,
) -> Result<f64> {
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let started = Instant::now();
        for _ in 0..iterations {
            black_box(call()?);
        }
        samples.push(started.elapsed().as_secs_f64() / iterations as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[repeats / 2])
}

fn transfer(
    logs: &mut Logs,
    protocol: &Protocol,
    id: &str,
    target: Target,
    train_size: usize,
    model: &Model,
) -> Result<()> {
    for test_size in TEST_SIZES.into_iter().filter(|&size| size >= train_size) {
        let expected = target.weights(test_size);
        let weights = model.decode(train_size, test_size)?;
        let loss = models::mse(&expected, &weights);
        let target_variance = models::variance(&expected);
        let novel = models::novel_mse(&expected, &weights, train_size, test_size);
        let inputs: Vec<_> = (0..test_size)
            .map(|index| models::coordinate(index, test_size))
            .collect();
        black_box(model.decode(train_size, test_size)?); // One decoder warm-up.
        black_box(models::forward(&weights, test_size, &inputs));
        let decode_seconds =
            time_calls(protocol.timing_repeats, protocol.decode_iterations, || {
                black_box(model).decode(train_size, test_size)
            })?;
        let inference_seconds = time_calls(
            protocol.timing_repeats,
            protocol.inference_iterations,
            || {
                Ok(models::forward(
                    black_box(&weights),
                    test_size,
                    black_box(&inputs),
                ))
            },
        )?;
        let queries = if matches!(model, Model::Direct(_)) {
            0
        } else {
            (2 + protocol.timing_repeats * protocol.decode_iterations) * test_size * test_size
        };
        writeln!(
            logs.transfer,
            "{id},{test_size},{},{loss},{},{},{target_variance},{},{decode_seconds},{inference_seconds},{queries},{}",
            test_size * test_size - train_size * train_size,
            loss / target_variance,
            optional(novel),
            test_size * test_size,
            1 + protocol.timing_repeats * protocol.inference_iterations
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Condition {
    target: Target,
    method: Method,
    seed: u64,
    train_size: usize,
}

fn record<T>(
    logs: &mut Logs,
    protocol: &Protocol,
    condition: Condition,
    trained: Training<T>,
    model: impl FnOnce(T) -> Model,
) -> Result<()> {
    let Condition {
        target,
        method,
        seed,
        train_size,
    } = condition;
    let id = format!("{}_{}_n{train_size}_seed{seed}", target.id(), method.id());
    let expected = target.weights(train_size);
    let target_variance = models::variance(&expected);
    for curve in &trained.curves {
        writeln!(
            logs.curves,
            "{id},{},{},{},{}",
            curve.batch,
            curve.evaluations,
            curve.loss,
            curve.loss / target_variance
        )?;
    }
    let evaluations = protocol.population * protocol.batches;
    let weight_values = evaluations * train_size * train_size;
    let queries = if method == Method::DirectCma {
        0
    } else {
        weight_values
    };
    let model = model(trained.input);
    let (parameters, nodes, connections, enabled) = logs.model(&id, &model)?;
    writeln!(
        logs.runs,
        "{id},{},{},{seed},{train_size},{},{},{evaluations},{},{},{},{},{},{},{parameters},{nodes},{connections},{enabled},{},{queries},{weight_values},{},{},{},{},{}",
        target.id(),
        method.id(),
        protocol.population,
        protocol.batches,
        trained.initial_loss,
        trained.loss,
        trained.loss / target_variance,
        expected.iter().sum::<f64>() / expected.len() as f64,
        target_variance,
        optional(trained.first_hit),
        train_size * train_size,
        trained.evaluation_seconds + trained.optimizer_seconds,
        trained.evaluation_seconds,
        trained.optimizer_seconds,
        trained.job_id,
        trained.job_id as usize / protocol.population + 1
    )?;
    transfer(logs, protocol, &id, target, train_size, &model)?;
    logs.flush()?;
    println!(
        "{id}: train MSE {:.6} -> {:.6}; {} evaluations",
        trained.initial_loss, trained.loss, evaluations
    );
    Ok(())
}

fn run(logs: &mut Logs, protocol: &Protocol, condition: Condition) -> Result<()> {
    let Condition {
        target,
        method,
        seed,
        train_size: size,
    } = condition;
    let expected = target.weights(size);
    match method {
        Method::DirectCma | Method::CppnCma => {
            let dimensions = if method == Method::DirectCma {
                size * size
            } else {
                FIXED_PARAMETERS
            };
            let mut search = CmaEs::new(protocol.cma(dimensions, seed))?;
            let trained = train(&mut search, protocol, &expected, false, |input| {
                if method == Method::DirectCma {
                    Ok(models::direct_weights(input))
                } else {
                    models::decode_cppn(&models::fixed_cppn(input)?, size)
                }
            })?;
            assert_eq!(
                trained.job_id,
                search.best().expect("evaluated search").job.id.0
            );
            record(logs, protocol, condition, trained, |input| {
                if method == Method::DirectCma {
                    Model::Direct(input)
                } else {
                    Model::Fixed(input)
                }
            })
        }
        Method::CppnNeat => {
            let mut search = Neat::new(protocol.neat(seed))?;
            let trained = train(&mut search, protocol, &expected, true, |input| {
                models::decode_cppn(input, size)
            })?;
            assert_eq!(
                trained.job_id,
                search.best().expect("evaluated search").job.id.0
            );
            record(logs, protocol, condition, trained, Model::Evolved)
        }
    }
}

fn manifest(directory: &Path, protocol: &Protocol) -> Result<()> {
    let mut json = File::options()
        .write(true)
        .create_new(true)
        .open(directory.join("manifest.json"))?;
    writeln!(
        json,
        "{{\n  \"protocol\": \"ch04-comparison-v1\",\n  \"smoke\": {},\n  \"seeds\": {:?},\n  \"train_sizes\": {:?},\n  \"test_sizes\": {:?},\n  \"targets\": [\"regular\", \"oscillatory\"],\n  \"methods\": [\"direct_cma\", \"cppn_cma\", \"cppn_neat\"],\n  \"population\": {},\n  \"batches\": {},\n  \"threshold_nmse\": {THRESHOLD_NMSE},\n  \"timing_repeats\": {},\n  \"decode_iterations\": {},\n  \"inference_iterations\": {}\n}}",
        protocol.smoke,
        protocol.seeds,
        TRAIN_SIZES,
        TEST_SIZES,
        protocol.population,
        protocol.batches,
        protocol.timing_repeats,
        protocol.decode_iterations,
        protocol.inference_iterations
    )?;
    json.sync_all()?;
    let mut details = File::options()
        .write(true)
        .create_new(true)
        .open(directory.join("manifest.md"))?;
    details.write_all(include_bytes!("../../../book/ch04_comparison.md"))?;
    writeln!(
        details,
        "\n## Executed configuration\n\nThe adjacent JSON declares this run's mode and budgets. The configurations below use seed 0; other runs substitute their declared seed.\n\n```text\nDirect CMA (5 nodes): {:#?}\nDirect CMA (9 nodes): {:#?}\nFixed CPPN CMA: {:#?}\nCPPN-NEAT: {:#?}\n```",
        protocol.cma(25, 0),
        protocol.cma(81, 0),
        protocol.cma(FIXED_PARAMETERS, 0),
        protocol.neat(0)
    )?;
    details.sync_all()?;
    Ok(())
}

fn oracle(logs: &mut Logs) -> Result<()> {
    for target in [Target::Regular, Target::Oscillatory] {
        for train_size in TRAIN_SIZES {
            let training = target.weights(train_size);
            for test_size in TEST_SIZES.into_iter().filter(|&size| size >= train_size) {
                let expected = target.weights(test_size);
                let interpolated = models::interpolate(&training, train_size, test_size);
                let loss = models::mse(&expected, &interpolated);
                let variance = models::variance(&expected);
                writeln!(
                    logs.oracle,
                    "{},{train_size},{test_size},{},{loss},{},{},{variance}",
                    target.id(),
                    test_size * test_size - train_size * train_size,
                    loss / variance,
                    optional(models::novel_mse(
                        &expected,
                        &interpolated,
                        train_size,
                        test_size
                    ))
                )?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut smoke = false;
    let mut directory = None;
    for argument in std::env::args().skip(1) {
        if argument == "--smoke" && !smoke {
            smoke = true;
        } else if argument.starts_with('-') || directory.is_some() {
            return Err("usage: ch04_compare [OUTPUT] [--smoke]".into());
        } else {
            directory = Some(PathBuf::from(argument));
        }
    }
    let directory = directory.unwrap_or_else(|| PathBuf::from("results/ch04_comparison"));
    if directory.exists() && fs::read_dir(&directory)?.next().is_some() {
        return Err("output directory is nonempty; choose a new directory".into());
    }
    fs::create_dir_all(&directory)?;
    let protocol = Protocol::new(smoke);
    manifest(&directory, &protocol)?;
    let mut logs = Logs::new(&directory)?;
    oracle(&mut logs)?;
    for (target_index, target) in [Target::Regular, Target::Oscillatory]
        .into_iter()
        .enumerate()
    {
        for (size_index, size) in TRAIN_SIZES.into_iter().enumerate() {
            for &seed in &protocol.seeds {
                let methods = [Method::DirectCma, Method::CppnCma, Method::CppnNeat];
                let offset = (seed as usize + target_index + size_index) % methods.len();
                for index in 0..methods.len() {
                    run(
                        &mut logs,
                        &protocol,
                        Condition {
                            target,
                            method: methods[(index + offset) % methods.len()],
                            seed,
                            train_size: size,
                        },
                    )?;
                }
            }
        }
    }
    logs.flush()
}
