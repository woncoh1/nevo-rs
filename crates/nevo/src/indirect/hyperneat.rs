//! Geometric CPPN decoders for fixed and adaptively discovered substrates.
//!
//! A CPPN is an ordinary feedforward [`Genome`] with varied neuron functions.
//! These decoders are deterministic representations, not additional optimizers:
//! evolve the CPPN with NEAT and evaluate its decoded neural controller.
//!
//! ES-HyperNEAT follows the division, leaf-variance extraction, band pruning,
//! and iterative discovery in Risi and Stanley (2012),
//! [An Enhanced Hypercube-Based Encoding for Evolving the Placement, Density,
//! and Connectivity of Neurons](https://doi.org/10.1162/ARTL_a_00071).
//! The author's [thesis, Appendix A](https://sebastianrisi.com/wp-content/uploads/risi_PhD.pdf)
//! also gives the three procedures. Execution timing and resource limits below
//! are explicit library choices, not a reproduction of the paper's experiments.

use std::collections::{BTreeMap, VecDeque};

use crate::neat::{
    ConnectionGene, FeedForwardNetwork, Genome, NeatError, NodeActivation, NodeGene, NodeKind,
};

/// A two-dimensional substrate coordinate, `[x, y]`.
pub type Point = [f64; 2];

/// A fixed substrate whose adjacent layers are connected through a CPPN.
///
/// The first layer supplies inputs, the last supplies outputs, and intervening
/// layers contain hidden neurons. Coordinates convey geometry, not identity:
/// neurons with equal coordinates in different layers remain distinct.
#[derive(Clone, Debug, PartialEq)]
pub struct Substrate {
    layers: Vec<Vec<Point>>,
}

/// CPPN output channels for one adjacent-layer transition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerMapping {
    /// Output used as the unscaled connection weight.
    pub weight_output: usize,
    /// Optional link-expression output, replacing the weight-magnitude gate.
    pub expression_output: Option<usize>,
}

/// Fixed-substrate decoding settings, including explicit resource budgets.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperneatConfig {
    /// Express a link iff `abs(raw_weight) > weight_threshold`, without a LEO.
    /// Must be finite and nonnegative. Defaults to `0.2`.
    pub weight_threshold: f64,
    /// With a link-expression output, express iff its value is strictly greater
    /// than this finite threshold, independently of the weight magnitude.
    /// Defaults to zero.
    pub expression_threshold: f64,
    /// Multiply expressed raw weights by this finite positive value. There is
    /// no clipping, normalization, or dead-zone rescaling. Defaults to `5`.
    pub weight_scale: f64,
    /// Hidden/output neuron function in the decoded controller. Defaults to tanh.
    pub activation: NodeActivation,
    /// Append Euclidean source-to-target distance after the four coordinates.
    pub include_distance: bool,
    /// Optional finite agent-role coordinate, appended after optional distance.
    /// Sampling the same CPPN at different roles implements multiagent HyperNEAT.
    pub agent_coordinate: Option<f64>,
    /// Maximum decoded nodes, including the mandatory disconnected bias.
    pub max_nodes: usize,
    /// Maximum expressed connections; zero permits only an empty graph.
    pub max_connections: usize,
    /// Maximum CPPN evaluations, one per candidate connection.
    pub max_queries: usize,
}

impl Default for HyperneatConfig {
    fn default() -> Self {
        Self {
            weight_threshold: 0.2,
            expression_threshold: 0.0,
            weight_scale: 5.0,
            activation: NodeActivation::Tanh,
            include_distance: false,
            agent_coordinate: None,
            max_nodes: 10_000,
            max_connections: 100_000,
            max_queries: 1_000_000,
        }
    }
}

/// A decoded controller and its inspectable geometry.
///
/// Node IDs and connection innovations are local to this decoded graph. They
/// are not NEAT historical markings shared between different decodes. Input
/// and output order follows their supplied position order. The bias is
/// disconnected: CPPN bias and controller bias are different concepts.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSubstrate {
    /// Controller graph. Fixed substrates are feedforward; ES substrates use
    /// explicit synchronous recurrence and require `compile_recurrent()`.
    pub genome: Genome,
    /// `(node_id, position)` for every input, hidden, and output node, excluding
    /// the bias. Entries are ordered by node ID, including after ES pruning.
    pub positions: Vec<(u64, Point)>,
    /// CPPN evaluations used by the complete decode, including pruned regions.
    pub cppn_queries: usize,
}

impl Substrate {
    /// Validate at least two nonempty layers containing only finite coordinates.
    pub fn new(layers: Vec<Vec<Point>>) -> Result<Self, NeatError> {
        if layers.len() < 2 {
            return Err(NeatError::InvalidConfig(
                "a substrate needs at least input and output layers",
            ));
        }
        for layer in &layers {
            validate_points(layer)?;
        }
        Ok(Self { layers })
    }

    /// Geometry in input-to-output layer order.
    pub fn layers(&self) -> &[Vec<Point>] {
        &self.layers
    }

    /// Decode adjacent layers, using one output mapping per transition.
    ///
    /// CPPN inputs are `[source_x, source_y, target_x, target_y]`, followed by
    /// optional distance and optional agent role, in that order. Its input
    /// count must match exactly; all selected outputs must exist. All neurons
    /// are retained even when disconnected. Returns an error for invalid
    /// settings, nonfinite arithmetic, or exceeded budgets, with no partial
    /// result. Candidate-query and node budgets are checked before allocation.
    pub fn decode(
        &self,
        cppn: &FeedForwardNetwork,
        mappings: &[LayerMapping],
        config: &HyperneatConfig,
    ) -> Result<DecodedSubstrate, NeatError> {
        validate_scale(config.weight_scale)?;
        validate_nonnegative(config.weight_threshold)?;
        if !config.expression_threshold.is_finite() {
            return Err(NeatError::InvalidConfig(
                "expression threshold must be finite",
            ));
        }
        if mappings.len() != self.layers.len() - 1 {
            return Err(NeatError::InvalidConfig(
                "one output mapping is required per layer transition",
            ));
        }
        for mapping in mappings {
            validate_output(cppn, mapping.weight_output)?;
            if let Some(output) = mapping.expression_output {
                validate_output(cppn, output)?;
            }
        }
        let mut query = Query::new(
            cppn,
            config.include_distance,
            config.agent_coordinate,
            config.max_queries,
        )?;
        let nodes_needed = self.layers.iter().try_fold(1_usize, |total, layer| {
            total.checked_add(layer.len()).ok_or(NeatError::IdExhausted)
        })?;
        if nodes_needed > config.max_nodes {
            return Err(NeatError::InvalidConfig("substrate node limit exceeded"));
        }
        let queries_needed = self.layers.windows(2).try_fold(0_usize, |total, pair| {
            pair[0]
                .len()
                .checked_mul(pair[1].len())
                .and_then(|count| total.checked_add(count))
                .ok_or(NeatError::InvalidConfig("substrate query count overflowed"))
        })?;
        if queries_needed > config.max_queries {
            return Err(NeatError::InvalidConfig("CPPN query limit exceeded"));
        }

        let mut nodes = Vec::new();
        let mut positions = Vec::new();
        let mut layer_ids = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let kind = if index == 0 {
                NodeKind::Input
            } else if index == self.layers.len() - 1 {
                NodeKind::Output
            } else {
                NodeKind::Hidden
            };
            let mut ids = Vec::new();
            for &point in layer {
                let id = node_id(nodes.len())?;
                nodes.push(NodeGene { id, kind });
                positions.push((id, point));
                ids.push(id);
            }
            layer_ids.push(ids);
            if index == 0 {
                nodes.push(NodeGene {
                    id: node_id(nodes.len())?,
                    kind: NodeKind::Bias,
                });
            }
        }
        let mut connections = Vec::new();
        for (layer, mapping) in mappings.iter().enumerate() {
            for (source, &source_position) in self.layers[layer].iter().enumerate() {
                for (target, &target_position) in self.layers[layer + 1].iter().enumerate() {
                    let values = query.sample(source_position, target_position)?;
                    let raw_weight = values[mapping.weight_output];
                    let expressed = match mapping.expression_output {
                        Some(output) => values[output] > config.expression_threshold,
                        None => raw_weight.abs() > config.weight_threshold,
                    };
                    if expressed {
                        if connections.len() >= config.max_connections {
                            return Err(NeatError::InvalidConfig(
                                "substrate connection limit exceeded",
                            ));
                        }
                        connections.push(ConnectionGene {
                            innovation: node_id(connections.len())?,
                            from: layer_ids[layer][source],
                            to: layer_ids[layer + 1][target],
                            weight: scaled_weight(raw_weight, config.weight_scale)?,
                            enabled: true,
                        });
                    }
                }
            }
        }
        let genome = activate(Genome::new(nodes, connections)?, config.activation)?;
        Ok(DecodedSubstrate {
            genome,
            positions,
            cppn_queries: query.count,
        })
    }
}

/// Adaptive ES-HyperNEAT decoding settings.
///
/// Hidden nodes are discovered in `[-1, 1] × [-1, 1]`. A quadtree root has
/// depth zero, and leaves have depth at most `max_depth`; depth two gives a
/// minimum 4 × 4 sampling grid. The three thresholds have separate roles:
/// division increases resolution, variance chooses extraction resolution, and
/// bands decide which connections to express. They must be finite and
/// nonnegative. All comparisons are strict `>`.
#[derive(Clone, Debug, PartialEq)]
pub struct EsHyperneatConfig {
    /// Minimum sampled leaf depth, at least one. Defaults to two.
    pub initial_depth: usize,
    /// Maximum sampled leaf depth, from `initial_depth` through 30. Defaults to five.
    pub max_depth: usize,
    /// Divide further when the four newly sampled children exceed this variance.
    pub division_threshold: f64,
    /// Descend during extraction when the variance of all descendant leaves
    /// exceeds this value. A leaf has variance zero.
    pub variance_threshold: f64,
    /// Express a candidate when its band strength exceeds this value.
    pub band_threshold: f64,
    /// Outgoing-discovery rounds from newly discovered hidden nodes. Zero still
    /// discovers input-to-hidden and hidden-to-output connections.
    pub iterations: usize,
    /// CPPN output containing the geometric weight field.
    pub weight_output: usize,
    /// Finite positive multiplier for expressed weights, without clipping.
    /// ES uses the band gate, not HyperNEAT's weight-magnitude or LEO gates.
    pub weight_scale: f64,
    /// Hidden/output controller activation. Defaults to tanh.
    pub activation: NodeActivation,
    /// Append Euclidean distance after source and target coordinates.
    pub include_distance: bool,
    /// Optional finite role coordinate appended after optional distance.
    pub agent_coordinate: Option<f64>,
    /// Maximum discovered nodes before pruning, including inputs, outputs, and bias.
    pub max_nodes: usize,
    /// Maximum distinct connections before pruning.
    pub max_connections: usize,
    /// Maximum total CPPN evaluations across all slices and band tests.
    pub max_queries: usize,
    /// Maximum nodes in any one quadtree, including its root.
    pub max_tree_nodes: usize,
}

impl Default for EsHyperneatConfig {
    fn default() -> Self {
        Self {
            initial_depth: 2,
            max_depth: 5,
            division_threshold: 0.03,
            variance_threshold: 0.03,
            band_threshold: 0.3,
            iterations: 1,
            weight_output: 0,
            weight_scale: 5.0,
            activation: NodeActivation::Tanh,
            include_distance: false,
            agent_coordinate: None,
            max_nodes: 10_000,
            max_connections: 100_000,
            max_queries: 1_000_000,
            max_tree_nodes: 10_000,
        }
    }
}

/// Discover an ES-HyperNEAT substrate with adaptive quadtree and band pruning.
///
/// Outgoing input slices discover hidden nodes. Each iteration explores only
/// newly discovered hidden nodes; incoming output slices then connect existing
/// hidden nodes to outputs. Finally, hidden nodes without a directed path from
/// an input and to an output are removed. Inputs and outputs remain even if
/// disconnected. Equal coordinates identify hidden nodes; external input/output
/// roles remain distinct even when their coordinates coincide with a hidden node.
///
/// Band probes use the parent's half-width as their offset and may fall outside
/// `[-1, 1]`. CPPN input order is the same as [`Substrate::decode`]. Each slice
/// is discarded after extraction. Budgets apply before pruning, so a genotype
/// cannot evade them by producing a large disconnected graph.
///
/// The result is explicitly recurrent: `genome.compile_recurrent()` uses current
/// external inputs and previous-tick hidden/output values on every tick. Reset
/// between episodes. No implicit relaxation or feedforward execution is assumed.
/// Invalid dimensions, nonfinite arithmetic, and exhausted budgets return an
/// error without a partial substrate. These settings are a bounded scalar
/// implementation, not the exact experimental configuration from the paper.
pub fn decode_es_hyperneat(
    cppn: &FeedForwardNetwork,
    inputs: &[Point],
    outputs: &[Point],
    config: &EsHyperneatConfig,
) -> Result<DecodedSubstrate, NeatError> {
    validate_points(inputs)?;
    validate_points(outputs)?;
    validate_scale(config.weight_scale)?;
    validate_nonnegative(config.division_threshold)?;
    validate_nonnegative(config.variance_threshold)?;
    validate_nonnegative(config.band_threshold)?;
    validate_output(cppn, config.weight_output)?;
    if config.initial_depth == 0 || config.initial_depth > config.max_depth || config.max_depth > 30
    {
        return Err(NeatError::InvalidConfig(
            "ES depths must satisfy 1 <= initial_depth <= max_depth <= 30",
        ));
    }
    let mut query = Query::new(
        cppn,
        config.include_distance,
        config.agent_coordinate,
        config.max_queries,
    )?;
    let mut graph = DiscoveredGraph::new(inputs, outputs, config.max_nodes)?;
    for (source, &point) in inputs.iter().enumerate() {
        for candidate in extract_slice(&mut query, point, true, config)? {
            let target = graph.hidden(candidate.point, config.max_nodes)?;
            graph.connect(source, target, candidate.weight, config.max_connections)?;
        }
    }
    let mut frontier = graph.hidden_indices.clone();
    for _ in 0..config.iterations {
        if frontier.is_empty() {
            break;
        }
        let previous_count = graph.hidden_indices.len();
        for source in frontier {
            let point = graph.positions[source].ok_or(NeatError::InvalidGenome(
                "discovered hidden node has no position",
            ))?;
            for candidate in extract_slice(&mut query, point, true, config)? {
                let target = graph.hidden(candidate.point, config.max_nodes)?;
                graph.connect(source, target, candidate.weight, config.max_connections)?;
            }
        }
        frontier = graph.hidden_indices[previous_count..].to_vec();
    }
    for (index, &point) in outputs.iter().enumerate() {
        let target = inputs.len() + 1 + index;
        for candidate in extract_slice(&mut query, point, false, config)? {
            if let Some(&source) = graph.hidden_by_position.get(&point_key(candidate.point)) {
                graph.connect(source, target, candidate.weight, config.max_connections)?;
            }
        }
    }
    graph.finish(config.activation, query.count)
}

struct Query<'a> {
    cppn: &'a FeedForwardNetwork,
    include_distance: bool,
    agent_coordinate: Option<f64>,
    max_queries: usize,
    count: usize,
}

impl<'a> Query<'a> {
    fn new(
        cppn: &'a FeedForwardNetwork,
        include_distance: bool,
        agent_coordinate: Option<f64>,
        max_queries: usize,
    ) -> Result<Self, NeatError> {
        if agent_coordinate.is_some_and(|value| !value.is_finite()) {
            return Err(NeatError::InvalidConfig("agent coordinate must be finite"));
        }
        let input_count =
            4 + usize::from(include_distance) + usize::from(agent_coordinate.is_some());
        if cppn.input_count() != input_count {
            return Err(NeatError::InvalidConfig(
                "CPPN input count must match coordinates, optional distance, and optional role",
            ));
        }
        Ok(Self {
            cppn,
            include_distance,
            agent_coordinate,
            max_queries,
            count: 0,
        })
    }

    fn sample(&mut self, source: Point, target: Point) -> Result<Vec<f64>, NeatError> {
        if self.count >= self.max_queries {
            return Err(NeatError::InvalidConfig("CPPN query limit exceeded"));
        }
        let mut inputs = [source[0], source[1], target[0], target[1], 0.0, 0.0];
        let mut len = 4;
        if self.include_distance {
            inputs[len] = (source[0] - target[0]).hypot(source[1] - target[1]);
            if !inputs[len].is_finite() {
                return Err(NeatError::Numerical("substrate distance overflowed"));
            }
            len += 1;
        }
        if let Some(role) = self.agent_coordinate {
            inputs[len] = role;
            len += 1;
        }
        self.count += 1;
        self.cppn.forward(&inputs[..len])
    }

    fn field(
        &mut self,
        fixed: Point,
        variable: Point,
        outgoing: bool,
        output: usize,
    ) -> Result<f64, NeatError> {
        let values = if outgoing {
            self.sample(fixed, variable)?
        } else {
            self.sample(variable, fixed)?
        };
        Ok(values[output])
    }
}

struct QuadNode {
    point: Point,
    half_width: f64,
    depth: usize,
    value: f64,
    children: Option<[usize; 4]>,
    moments: Moments,
}

#[derive(Clone, Copy)]
struct Moments {
    count: usize,
    mean: f64,
    variance: f64,
}

impl Moments {
    fn single(value: f64) -> Self {
        Self {
            count: 1,
            mean: value,
            variance: 0.0,
        }
    }

    // Merge population moments, weighting all descendant leaves equally.
    fn merge(self, other: Self) -> Result<Self, NeatError> {
        let count = self
            .count
            .checked_add(other.count)
            .ok_or(NeatError::InvalidConfig("quadtree leaf count overflowed"))?;
        let fraction = other.count as f64 / count as f64;
        let delta = other.mean - self.mean;
        let spread = delta * (fraction * (1.0 - fraction)).sqrt();
        let mean = if self.mean == other.mean {
            self.mean
        } else {
            self.mean * (1.0 - fraction) + other.mean * fraction
        };
        let variance =
            self.variance * (1.0 - fraction) + other.variance * fraction + spread * spread;
        if !mean.is_finite() || !variance.is_finite() {
            return Err(NeatError::Numerical("quadtree variance overflowed"));
        }
        Ok(Self {
            count,
            mean,
            variance,
        })
    }
}

struct Candidate {
    point: Point,
    weight: f64,
}

fn extract_slice(
    query: &mut Query<'_>,
    fixed: Point,
    outgoing: bool,
    config: &EsHyperneatConfig,
) -> Result<Vec<Candidate>, NeatError> {
    let mut tree = divide(query, fixed, outgoing, config)?;
    // Children have larger indices than parents, so reverse order is postorder.
    for index in (0..tree.len()).rev() {
        if let Some(children) = tree[index].children {
            let mut moments = tree[children[0]].moments;
            for child in &children[1..] {
                moments = moments.merge(tree[*child].moments)?;
            }
            tree[index].moments = moments;
        }
    }
    let mut candidates = Vec::new();
    let mut stack = vec![0];
    while let Some(parent) = stack.pop() {
        if let Some(children) = tree[parent].children {
            for child in children {
                let node = &tree[child];
                if node.children.is_some() && node.moments.variance > config.variance_threshold {
                    stack.push(child);
                } else if in_band(
                    query,
                    fixed,
                    outgoing,
                    node,
                    tree[parent].half_width,
                    config,
                )? {
                    candidates.push(Candidate {
                        point: node.point,
                        weight: scaled_weight(node.value, config.weight_scale)?,
                    });
                }
            }
        }
    }
    Ok(candidates)
}

fn divide(
    query: &mut Query<'_>,
    fixed: Point,
    outgoing: bool,
    config: &EsHyperneatConfig,
) -> Result<Vec<QuadNode>, NeatError> {
    if config.max_tree_nodes < 5 {
        return Err(NeatError::InvalidConfig("quadtree node limit exceeded"));
    }
    let mut tree = vec![QuadNode {
        point: [0.0, 0.0],
        half_width: 1.0,
        depth: 0,
        value: 0.0,
        children: None,
        moments: Moments::single(0.0),
    }];
    let mut queue = VecDeque::from([0]);
    while let Some(parent) = queue.pop_front() {
        if tree.len() > config.max_tree_nodes - 4 {
            return Err(NeatError::InvalidConfig("quadtree node limit exceeded"));
        }
        let center = tree[parent].point;
        let half_width = tree[parent].half_width / 2.0;
        let depth = tree[parent].depth + 1;
        let first = tree.len();
        for [x, y] in [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]] {
            let point = [center[0] + x * half_width, center[1] + y * half_width];
            let value = query.field(fixed, point, outgoing, config.weight_output)?;
            tree.push(QuadNode {
                point,
                half_width,
                depth,
                value,
                children: None,
                moments: Moments::single(value),
            });
        }
        let children = [first, first + 1, first + 2, first + 3];
        let mut moments = tree[first].moments;
        for child in &children[1..] {
            moments = moments.merge(tree[*child].moments)?;
        }
        tree[parent].children = Some(children);
        if depth < config.initial_depth
            || (depth < config.max_depth && moments.variance > config.division_threshold)
        {
            queue.extend(children);
        }
    }
    Ok(tree)
}

fn in_band(
    query: &mut Query<'_>,
    fixed: Point,
    outgoing: bool,
    node: &QuadNode,
    offset: f64,
    config: &EsHyperneatConfig,
) -> Result<bool, NeatError> {
    let [x, y] = node.point;
    let mut differences = [0.0; 4];
    for (difference, point) in differences.iter_mut().zip([
        [x - offset, y],
        [x + offset, y],
        [x, y - offset],
        [x, y + offset],
    ]) {
        *difference =
            (node.value - query.field(fixed, point, outgoing, config.weight_output)?).abs();
        if !difference.is_finite() {
            return Err(NeatError::Numerical("ES band difference overflowed"));
        }
    }
    let band = differences[0]
        .min(differences[1])
        .max(differences[2].min(differences[3]));
    Ok(band > config.band_threshold)
}

struct DiscoveredGraph {
    nodes: Vec<NodeGene>,
    positions: Vec<Option<Point>>,
    connections: BTreeMap<(usize, usize), f64>,
    hidden_by_position: BTreeMap<(u64, u64), usize>,
    hidden_indices: Vec<usize>,
}

impl DiscoveredGraph {
    fn new(inputs: &[Point], outputs: &[Point], limit: usize) -> Result<Self, NeatError> {
        let count = inputs
            .len()
            .checked_add(outputs.len())
            .and_then(|count| count.checked_add(1))
            .ok_or(NeatError::IdExhausted)?;
        if count > limit {
            return Err(NeatError::InvalidConfig("substrate node limit exceeded"));
        }
        let mut nodes = Vec::new();
        let mut positions = Vec::new();
        for (points, kind) in [(inputs, NodeKind::Input), (outputs, NodeKind::Output)] {
            for &point in points {
                nodes.push(NodeGene {
                    id: node_id(nodes.len())?,
                    kind,
                });
                positions.push(Some(point));
            }
            if kind == NodeKind::Input {
                nodes.push(NodeGene {
                    id: node_id(nodes.len())?,
                    kind: NodeKind::Bias,
                });
                positions.push(None);
            }
        }
        Ok(Self {
            nodes,
            positions,
            connections: BTreeMap::new(),
            hidden_by_position: BTreeMap::new(),
            hidden_indices: Vec::new(),
        })
    }

    fn hidden(&mut self, point: Point, limit: usize) -> Result<usize, NeatError> {
        let key = point_key(point);
        if let Some(&index) = self.hidden_by_position.get(&key) {
            return Ok(index);
        }
        if self.nodes.len() >= limit {
            return Err(NeatError::InvalidConfig("substrate node limit exceeded"));
        }
        let index = self.nodes.len();
        self.nodes.push(NodeGene {
            id: node_id(index)?,
            kind: NodeKind::Hidden,
        });
        self.positions.push(Some(point));
        self.hidden_by_position.insert(key, index);
        self.hidden_indices.push(index);
        Ok(index)
    }

    fn connect(
        &mut self,
        source: usize,
        target: usize,
        weight: f64,
        limit: usize,
    ) -> Result<(), NeatError> {
        if self.connections.contains_key(&(source, target)) {
            return Ok(());
        }
        if self.connections.len() >= limit {
            return Err(NeatError::InvalidConfig(
                "substrate connection limit exceeded",
            ));
        }
        self.connections.insert((source, target), weight);
        Ok(())
    }

    fn finish(
        self,
        activation: NodeActivation,
        cppn_queries: usize,
    ) -> Result<DecodedSubstrate, NeatError> {
        let mut outgoing = vec![Vec::new(); self.nodes.len()];
        let mut incoming = vec![Vec::new(); self.nodes.len()];
        for &(source, target) in self.connections.keys() {
            outgoing[source].push(target);
            incoming[target].push(source);
        }
        let from_inputs = reachable(&self.nodes, NodeKind::Input, &outgoing);
        let to_outputs = reachable(&self.nodes, NodeKind::Output, &incoming);
        let keep: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| {
                node.kind != NodeKind::Hidden || (from_inputs[index] && to_outputs[index])
            })
            .collect();
        let mut connections = Vec::new();
        for ((source, target), weight) in self.connections {
            if keep[source] && keep[target] {
                connections.push(ConnectionGene {
                    innovation: node_id(connections.len())?,
                    from: self.nodes[source].id,
                    to: self.nodes[target].id,
                    weight,
                    enabled: true,
                });
            }
        }
        let mut nodes = Vec::new();
        let mut positions = Vec::new();
        for (index, (node, point)) in self.nodes.into_iter().zip(self.positions).enumerate() {
            if keep[index] {
                if let Some(point) = point {
                    positions.push((node.id, point));
                }
                nodes.push(node);
            }
        }
        let genome = activate(Genome::new_recurrent(nodes, connections)?, activation)?;
        Ok(DecodedSubstrate {
            genome,
            positions,
            cppn_queries,
        })
    }
}

fn reachable(nodes: &[NodeGene], start: NodeKind, adjacency: &[Vec<usize>]) -> Vec<bool> {
    let mut visited = vec![false; nodes.len()];
    let mut queue = VecDeque::new();
    for (index, node) in nodes.iter().enumerate() {
        if node.kind == start {
            visited[index] = true;
            queue.push_back(index);
        }
    }
    while let Some(source) = queue.pop_front() {
        for &target in &adjacency[source] {
            if !visited[target] {
                visited[target] = true;
                queue.push_back(target);
            }
        }
    }
    visited
}

fn activate(mut genome: Genome, activation: NodeActivation) -> Result<Genome, NeatError> {
    for index in 0..genome.nodes().len() {
        let node = &genome.nodes()[index];
        if matches!(node.kind, NodeKind::Hidden | NodeKind::Output) {
            genome.set_activation(node.id, activation)?;
        }
    }
    Ok(genome)
}

fn validate_points(points: &[Point]) -> Result<(), NeatError> {
    if points.is_empty() || points.iter().flatten().any(|value| !value.is_finite()) {
        return Err(NeatError::InvalidConfig(
            "substrate positions must be nonempty and finite",
        ));
    }
    Ok(())
}

fn validate_output(cppn: &FeedForwardNetwork, output: usize) -> Result<(), NeatError> {
    if output >= cppn.output_count() {
        return Err(NeatError::InvalidConfig("CPPN output channel is missing"));
    }
    Ok(())
}

fn validate_nonnegative(value: f64) -> Result<(), NeatError> {
    if !value.is_finite() || value < 0.0 {
        return Err(NeatError::InvalidConfig(
            "decoder thresholds must be finite and nonnegative",
        ));
    }
    Ok(())
}

fn validate_scale(scale: f64) -> Result<(), NeatError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(NeatError::InvalidConfig(
            "decoder weight scale must be finite and positive",
        ));
    }
    Ok(())
}

fn scaled_weight(weight: f64, scale: f64) -> Result<f64, NeatError> {
    let result = weight * scale;
    if !result.is_finite() {
        return Err(NeatError::Numerical("decoded connection weight overflowed"));
    }
    Ok(result)
}

fn node_id(index: usize) -> Result<u64, NeatError> {
    u64::try_from(index).map_err(|_| NeatError::IdExhausted)
}

fn point_key([x, y]: Point) -> (u64, u64) {
    // Geometric equality treats signed zeros identically.
    let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
    (bits(x), bits(y))
}
