//! Output files and the protocol declared before evolution.

use super::{Protocol, Result, hyper_config};
use nevo::Evaluated;
use nevo::neat::{Genome, NodeKind};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

type Csv = BufWriter<File>;

pub(super) fn csv(directory: &Path, name: &str, header: &str) -> Result<Csv> {
    let mut writer = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(directory.join(name))?,
    );
    writeln!(writer, "{header}")?;
    Ok(writer)
}

pub(super) struct Logs {
    pub(super) runs: Csv,
    pub(super) curves: Csv,
    pub(super) images: Csv,
    pub(super) substrate: Csv,
    pub(super) attention: Csv,
    pub(super) diagnostics: Csv,
}

impl Logs {
    pub(super) fn new(directory: &Path) -> Result<Self> {
        Ok(Self {
            runs: csv(
                directory,
                "runs.csv",
                "experiment,seed,evaluations,initial_mse,train_mse,test_mse,hidden_nodes,connections",
            )?,
            curves: csv(
                directory,
                "curves.csv",
                "experiment,seed,batch,evaluations,train_mse",
            )?,
            images: csv(
                directory,
                "image_samples.csv",
                "experiment,seed,side,row,column,target,prediction",
            )?,
            substrate: csv(
                directory,
                "substrate_weights.csv",
                "experiment,seed,size,source,target,expected,weight",
            )?,
            attention: csv(
                directory,
                "attention_samples.csv",
                "seed,condition,sample,target_row,target_col,predicted_row,predicted_col,selected_patch",
            )?,
            diagnostics: csv(
                directory,
                "diagnostics.csv",
                "experiment,seed,stage,cppn_queries,controller_calls,attention_selections",
            )?,
        })
    }

    pub(super) fn flush(&mut self) -> Result<()> {
        for writer in [
            &mut self.runs,
            &mut self.curves,
            &mut self.images,
            &mut self.substrate,
            &mut self.attention,
            &mut self.diagnostics,
        ] {
            writer.flush()?;
        }
        Ok(())
    }
}

pub(super) fn manifest(directory: &Path, protocol: &Protocol) -> Result<()> {
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .open(directory.join("manifest.md"))?;
    writeln!(
        file,
        "# Chapter 4: indirect encoding toy protocol v1\n\n- Smoke only: {}\n- Seeds: {:?}\n- Batches: {}\n- NEAT fitness calls per seed/experiment: {} (including initialization).\n- Attention fitness calls per seed: {} (including initialization).",
        protocol.smoke,
        protocol.seeds,
        protocol.batches,
        protocol.neat_population * protocol.batches,
        protocol.attention_population * protocol.batches
    )?;
    file.write_all(
        br#"
## Common rules

Run all complete batches. No early stopping, topology penalty, held-out selection,
or held-out tuning. Select the best actually evaluated training candidate; exact
ties retain the earlier candidate. Every candidate sees the same deterministic
training cases. Evaluation job seeds are issued but unused by these deterministic
evaluators. NEAT maximizes 1/(1+MSE); CMA-ES minimizes MSE. Initial MSE is the best
candidate in the first evaluated batch, not a separately evaluated initial mean.
Curves show best-so-far training MSE after Select. Final training MSE comes from
the stored winning fitness, without an additional training fitness call.
Numerical errors abort the run; no undisclosed finite penalty is substituted.
These are small representation experiments, not reproductions of physics/game
benchmarks. Smoke output checks wiring and must not be used as performance evidence.

## CPPN image fitting

Inputs [x,y], one tanh output, bias supplied by the CPPN. Let r=sqrt(x*x+y*y).
cppn_regular target: tanh(1.5*sin(4*r)).
cppn_less_regular target: 0.65*regular + 0.35*sin(13*x+7*y).
Both targets lie in [-1,1]. Training: all 12x12 cell centers in [-1,1]^2.
Final test: all 25x25 cell centers, disjoint from training.
Coordinate at index i of side n is -1 + 2*(i+0.5)/n; columns give x, rows give y.
MSE averages all pixels. Each fitness call executes 144 CPPN queries. Each final
image executes 625 diagnostic queries. image_samples.csv contains the final test
image, with zero-based rows/columns. No training/test pixels are sampled randomly.

## HyperNEAT linear transform

Two substrate layers, each with five training nodes; final resolution transfer
uses nine nodes per layer. x=-1+2*i/(n-1), input y=-1, output y=+1. Four CPPN
inputs are [source_x,source_y,target_x,target_y]; no distance or agent coordinate.
One output mapping: weight_output=0, expression_output=None. Desired connection
weight is 0.8*exp(-3*(source_x-target_x)^2). Substrate outputs are linear with no
connected bias. Weight threshold 0 and scale 1, without normalization/clipping.
Each training fitness decodes 25 weights, then evaluates all five input basis
vectors. MSE averages the 25 output values against the target linear transform.
The nine-node test uses all nine basis vectors. This is resolution transfer on
the same target rule, not held-out-task generalization; original coordinates
are included in the denser substrate. Final weight views decode five and nine
nodes separately. Exported source/target columns are zero-based layer indices.

## Attention patch localization

Sixteen deterministic 8x8 one-channel images: target visits each of 16 patches.
Extract 2x2 patches at stride 2, without padding or pixel normalization.
Target patch in row-major order: [1,0,0,1]. Other patches use nuisance pattern
(sample + 3*patch_index) modulo 4. Training patterns are [0.15,0.15,0.15,0.15],
[0.4,0.4,0.1,0.1], [0.4,0.1,0.4,0.1], [0.1,0.4,0.4,0.1].
Final changed-background patterns are [0.65,0.65,0.65,0.65],
[0.75,0.75,0.45,0.45], [0.75,0.45,0.75,0.45], [0.45,0.75,0.75,0.45].
Target shape and locations remain fixed. Changed-background cases are evaluated
only after evolution. Q/K width=4, projection width=1, no projection biases,
column-sum attention importance, top-1 patch, ties by ascending patch index.
Retrieve only its normalized [row,column] center: 2*pixel_index/7-1. The controller
is Mlp [2,2] with Identity output, six parameters (two weights and bias per output).
All 14 parameters evolve jointly: eight Q/K weights followed by six controller
parameters. Initial mean is all zero; sigma=0.5. No controller or selector is
warm-started. Each fitness evaluates all 16 images; MSE averages 32 coordinate
errors. No image content is passed directly to the controller. No episode state.
Attention sample target/predicted coordinates are normalized, not pixel indices.
Conditions are train and changed_background; selected_patch is zero-based 0..15.

## Exports and diagnostic accounting

The winner is exported per experiment/seed. Node rows include every historical
hidden node; connection rows include disabled genes. Node activation names are
exact enum labels, blank for input/bias. Inputs and outputs are ordered by
ascending ID. Decimal float strings preserve round-trip values. Metadata records
mode, selected job/batch, training MSE and execution/parameter ordering.
runs.csv connections counts enabled CPPN connections; attention has no evolved
topology, so its hidden_nodes/connections fields are blank. Its controller has
four weights and two biases, in addition to the eight selector weights.
diagnostics.csv records final visualization/replay work separately from fitness
calls: image CPPN queries, substrate decodes and basis-vector controller calls,
and attention selection/controller calls (including final training replay).
No diagnostic call updates the optimizer or counts toward its training budget.
No runtime measurements are reported; this is not a speed comparison.

## Exact search and decoder configurations

Configurations below use seed 0; each independent run substitutes its listed
seed. Image inputs=2; HyperNEAT inputs=4. All other settings are shown explicitly.
The five function choices apply only when a new node is added. Functions are
inherited in crossover, not mutated in place. Compatibility ignores functions.
"#,
    )?;
    writeln!(
        file,
        "\n```text\nImage NEAT: {:#?}\nHyperNEAT NEAT: {:#?}\nHyperNEAT decoder: {:#?}\nAttention CMA-ES: {:#?}\n```",
        protocol.neat(2, 0),
        protocol.neat(4, 0),
        hyper_config(),
        protocol.cma(0)
    )?;
    file.sync_all()?;
    Ok(())
}

pub(super) fn save_genome(
    directory: &Path,
    prefix: &str,
    winner: &Evaluated<Genome, f64>,
    population: usize,
) -> Result<()> {
    let mut nodes = csv(
        directory,
        &format!("{prefix}.nodes.csv"),
        "id,kind,activation",
    )?;
    for node in winner.job.input.nodes() {
        let activation = match node.kind {
            NodeKind::Hidden | NodeKind::Output => {
                format!("{:?}", winner.job.input.activation(node.id)?)
            }
            _ => String::new(),
        };
        writeln!(nodes, "{},{:?},{activation}", node.id, node.kind)?;
    }
    nodes.flush()?;
    let mut connections = csv(
        directory,
        &format!("{prefix}.connections.csv"),
        "innovation,from,to,weight,enabled",
    )?;
    for gene in winner.job.input.connections() {
        writeln!(
            connections,
            "{},{},{},{},{}",
            gene.innovation, gene.from, gene.to, gene.weight, gene.enabled
        )?;
    }
    connections.flush()?;
    fs::write(
        directory.join(format!("{prefix}.metadata.txt")),
        format!(
            "encoding=CppnNeat\nmode={:?}\ninput_order=ascending node ID\noutput_order=ascending node ID\nbias=1\nactivation=per-node CSV; Sigmoid means logistic(4.9*x)\nselected_job_id={}\nselected_batch={}\ntrain_mse={}\n",
            winner.job.input.mode(),
            winner.job.id.0,
            winner.job.id.0 as usize / population + 1,
            1.0 / winner.output - 1.0
        ),
    )?;
    Ok(())
}
