#!/usr/bin/env python3
"""Independently audit the complete Chapter 4 study and exported winners.

From the repository root:
    python scripts/audit_ch04.py
    python scripts/audit_ch04.py --input book/results/ch04 --output results/ch04_audit.json

Uses the Python standard library. Defaults resolve from the repository root;
explicit relative paths resolve from the working directory. Replays all saved
winner phenotypes, checks budgets and metrics, and writes a JSON report without
changing input files. Failed checks raise ValueError, including under python -O.
Source-review findings are labeled manual; executing this script does not repeat
that review or establish the historical absence of parameter tuning.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import csv
import hashlib
import heapq
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", type=Path, default=ROOT / "book/results/ch04", help="complete recorded study (default: book/results/ch04)")
parser.add_argument("--output", type=Path, default=ROOT / "results/ch04_audit.json", help="JSON report (default: results/ch04_audit.json)")
args = parser.parse_args()
DATA = args.input.resolve()
OUT = args.output.resolve()
EXPERIMENTS = ('cppn_regular', 'cppn_less_regular', 'hyperneat', 'attention')
errors = defaultdict(float)
checks = Counter()


def require(condition, label):
    if not condition:
        raise ValueError(label)
    checks[label] += 1


def near(actual, expected, label, tolerance=2e-12):
    error = abs(actual - expected)
    errors[label] = max(errors[label], error)
    require(math.isfinite(actual) and math.isfinite(expected) and error <= tolerance, label)


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def metadata(prefix):
    return dict(line.split('=', 1) for line in (DATA / f'{prefix}.metadata.txt').read_text().splitlines())


def mse(pairs):
    pairs = list(pairs)
    return sum((expected - actual) * (expected - actual) for expected, actual in pairs) / len(pairs)


def activate(name, x):
    if name == 'Sigmoid':
        if x >= 0:
            return 1 / (1 + math.exp(-4.9 * x))
        e = math.exp(4.9 * x)
        return e / (1 + e)
    return {
        'Tanh': math.tanh,
        'Gaussian': lambda v: math.exp(-v * v),
        'Sine': math.sin,
        'Linear': lambda v: v,
        'Absolute': abs,
        'Square': lambda v: v * v,
    }[name](x)


class Genome:
    def __init__(self, prefix, dimension, run):
        nodes = read(f'{prefix}.nodes.csv')
        links = read(f'{prefix}.connections.csv')
        self.nodes = {int(n['id']): n for n in nodes}
        require(list(self.nodes) == sorted(self.nodes) and len(self.nodes) == len(nodes), 'unique_sorted_node_ids')
        self.inputs = [i for i, n in self.nodes.items() if n['kind'] == 'Input']
        self.outputs = [i for i, n in self.nodes.items() if n['kind'] == 'Output']
        self.bias = [i for i, n in self.nodes.items() if n['kind'] == 'Bias']
        require(len(self.inputs) == dimension and len(self.outputs) == 1 and len(self.bias) == 1, 'genome_roles_and_dimensions')
        require(sum(n['kind'] == 'Hidden' for n in nodes) == int(run['hidden_nodes']), 'genome_hidden_count_matches_run')
        allowed = {'Sigmoid', 'Tanh', 'Gaussian', 'Sine', 'Linear', 'Absolute', 'Square'}
        for n in nodes:
            require(n['kind'] in {'Input', 'Output', 'Bias', 'Hidden'}, 'valid_node_role')
            require(n['activation'] in allowed if n['kind'] in {'Hidden', 'Output'} else n['activation'] == '', 'valid_node_activation')
        innovations = [int(g['innovation']) for g in links]
        require(innovations == sorted(set(innovations)), 'unique_sorted_innovations')
        endpoints = [(int(g['from']), int(g['to'])) for g in links]
        require(len(set(endpoints)) == len(endpoints), 'unique_connection_endpoints')
        self.incoming = defaultdict(list)
        outgoing = defaultdict(list)
        indegrees = {i: 0 for i in self.nodes}
        enabled = 0
        for g in links:
            source, target = int(g['from']), int(g['to'])
            weight = float(g['weight'])
            require(source in self.nodes and target in self.nodes, 'connection_endpoints_exist')
            require(math.isfinite(weight), 'finite_connection_weights')
            require(g['enabled'] in ('true', 'false'), 'valid_connection_enable_flag')
            require(self.nodes[target]['kind'] not in ('Input', 'Bias'), 'no_external_destinations')
            require(self.nodes[source]['kind'] != 'Output' and source != target, 'feedforward_connection_roles')
            if g['enabled'] == 'true':
                enabled += 1
                self.incoming[target].append((source, weight))
                outgoing[source].append(target)
                indegrees[target] += 1
        require(enabled == int(run['connections']), 'genome_enabled_count_matches_run')
        ready = [i for i, count in indegrees.items() if count == 0]
        heapq.heapify(ready)
        self.order = []
        while ready:
            i = heapq.heappop(ready)
            self.order.append(i)
            for target in outgoing[i]:
                indegrees[target] -= 1
                if indegrees[target] == 0:
                    heapq.heappush(ready, target)
        require(len(self.order) == len(self.nodes), 'enabled_graph_is_acyclic')
        self.activations = Counter(n['activation'] for n in nodes if n['kind'] == 'Hidden')
        self.total_connections = len(links)

    def forward(self, inputs):
        require(len(inputs) == len(self.inputs), 'replay_input_dimensions')
        values = dict(zip(self.inputs, inputs))
        values[self.bias[0]] = 1.0
        for i in self.order:
            if self.nodes[i]['kind'] in ('Hidden', 'Output'):
                total = 0.0
                for source, weight in self.incoming[i]:
                    total += values[source] * weight
                values[i] = activate(self.nodes[i]['activation'], total)
                require(math.isfinite(values[i]), 'finite_replayed_activation')
        return values[self.outputs[0]]


def image_target(experiment, x, y):
    regular = math.tanh(1.5 * math.sin(4 * math.hypot(x, y)))
    return regular if experiment == 'cppn_regular' else 0.65 * regular + 0.35 * math.sin(13 * x + 7 * y)


def center(i, size):
    return -1 + 2 * (i + 0.5) / size


def coordinate(i, size):
    return -1 + 2 * i / (size - 1)


def attention_replay(parameters, sample, changed):
    if changed:
        nuisance = [[.65]*4, [.75,.75,.45,.45], [.75,.45,.75,.45], [.45,.75,.75,.45]]
    else:
        nuisance = [[.15]*4, [.4,.4,.1,.1], [.4,.1,.4,.1], [.1,.4,.4,.1]]
    tokens = [[1.,0.,0.,1.] if patch == sample else nuisance[(sample + 3*patch) % 4] for patch in range(16)]
    queries = [sum(v*w for v,w in zip(token,parameters[:4])) for token in tokens]
    keys = [sum(v*w for v,w in zip(token,parameters[4:8])) for token in tokens]
    importance = [0.0] * 16
    for query in queries:
        logits = [query * key for key in keys]
        maximum = max(logits)
        probabilities = [math.exp(value-maximum) for value in logits]
        denominator = sum(probabilities)
        for i,p in enumerate(probabilities):
            importance[i] += p / denominator
    selected = min(range(16), key=lambda i: (-importance[i],i))
    centers = [(2*(selected//4)+.5)*2/7-1, (2*(selected%4)+.5)*2/7-1]
    output = []
    for offset in (8,11):
        value = parameters[offset+2]
        for j in range(2):
            value += parameters[offset+j] * centers[j]
        output.append(value)
    return output, selected


raw_paths = sorted(set(DATA.glob('*.csv')) | set(DATA.glob('*.metadata.txt')) | {DATA/'manifest.md'})
require(OUT not in {p.resolve() for p in raw_paths}, 'report_does_not_overwrite_raw_input')
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths}
tables = {name: read(name) for name in ('runs.csv','curves.csv','image_samples.csv','substrate_weights.csv','attention_samples.csv','diagnostics.csv')}
expected_counts = {'runs.csv':20,'curves.csv':1280,'image_samples.csv':6250,'substrate_weights.csv':530,'attention_samples.csv':160,'diagnostics.csv':30}
for name, count in expected_counts.items():
    require(len(tables[name]) == count, f'row_count_{name}')
require(len(raw_paths) == 62, 'complete_raw_file_count')
runs = {(r['experiment'],int(r['seed'])):r for r in tables['runs.csv']}
require(set(runs) == {(exp,seed) for exp in EXPERIMENTS for seed in range(5)}, 'all_experiment_seed_pairs')
curves = defaultdict(list)
images = defaultdict(list)
weights = defaultdict(list)
attention = defaultdict(list)
for row in tables['curves.csv']:
    curves[row['experiment'],int(row['seed'])].append(row)
for row in tables['image_samples.csv']:
    images[row['experiment'],int(row['seed'])].append(row)
for row in tables['substrate_weights.csv']:
    weights[int(row['seed']),int(row['size'])].append(row)
for row in tables['attention_samples.csv']:
    attention[int(row['seed']),row['condition']].append(row)

per_seed = []
activation_counts = defaultdict(Counter)
selection_accuracy = []
for (experiment,seed), run in sorted(runs.items()):
    population = 24 if experiment == 'attention' else 64
    require(int(run['evaluations']) == population * 64, 'exact_fixed_fitness_budget')
    curve = curves[experiment,seed]
    require([int(r['batch']) for r in curve] == list(range(1,65)), 'all_64_batches')
    require([int(r['evaluations']) for r in curve] == [population*b for b in range(1,65)], 'curve_evaluation_counts')
    losses = [float(r['train_mse']) for r in curve]
    require(all(a >= b for a,b in zip(losses,losses[1:])), 'monotone_best_so_far_curve')
    near(losses[0],float(run['initial_mse']), 'initial_mse_matches_first_curve')
    near(losses[-1],float(run['train_mse']), 'final_mse_matches_last_curve')
    require(float(run['train_mse']) < float(run['initial_mse']), 'strict_training_improvement')
    prefix = f'{experiment}_seed{seed}'
    meta = metadata(prefix)
    selected = int(meta['selected_job_id'])
    selected_batch = int(meta['selected_batch'])
    require(0 <= selected < population*64 and selected_batch == selected//population+1, 'selected_job_batch_and_budget')
    near(float(meta['train_mse']),float(run['train_mse']), 'metadata_training_mse')
    near(float(curve[selected_batch-1]['train_mse']),float(run['train_mse']), 'selected_batch_contains_final_best')
    near(float(curve[-1]['train_mse']),float(curve[selected_batch-1]['train_mse']), 'no_improvement_after_selected_winner')
    if experiment != 'attention':
        require(meta['mode'] == 'FeedForward', 'exported_feedforward_mode')
        genome = Genome(prefix, 4 if experiment == 'hyperneat' else 2, run)
        activation_counts[experiment].update(genome.activations)
    if experiment.startswith('cppn_'):
        rows = images[experiment,seed]
        require([(int(r['side']),int(r['row']),int(r['column'])) for r in rows] == [(25,r,c) for r in range(25) for c in range(25)], 'complete_image_sample_grid')
        for row in rows:
            x,y = center(int(row['column']),25),center(int(row['row']),25)
            near(float(row['target']),image_target(experiment,x,y), 'image_target_values')
            near(float(row['prediction']),genome.forward([x,y]), 'image_prediction_replay')
        replay_train = mse((image_target(experiment,center(c,12),center(r,12)),genome.forward([center(c,12),center(r,12)])) for r in range(12) for c in range(12))
        replay_test = mse((float(r['target']),float(r['prediction'])) for r in rows)
    elif experiment == 'hyperneat':
        for size in (5,9):
            rows = weights[seed,size]
            require([(int(r['source']),int(r['target'])) for r in rows] == [(s,t) for s in range(size) for t in range(size)], 'complete_substrate_weight_grid')
            for row in rows:
                sx,tx = coordinate(int(row['source']),size),coordinate(int(row['target']),size)
                near(float(row['expected']),.8*math.exp(-3*(sx-tx)**2), 'substrate_expected_values')
                near(float(row['weight']),genome.forward([sx,-1,tx,1]), 'substrate_weight_replay')
            value = mse((float(r['expected']),float(r['weight'])) for r in rows)
            if size == 5:
                replay_train = value
            else:
                replay_test = value
        fine = {(int(r['source']),int(r['target'])):r for r in weights[seed,9]}
        for row in weights[seed,5]:
            matching = fine[2*int(row['source']),2*int(row['target'])]
            near(float(row['weight']),float(matching['weight']), 'shared_substrate_coordinates_exactly_preserve_weights', 0.0)
    else:
        parameter_rows = read(f'{prefix}.parameters.csv')
        require([int(r['index']) for r in parameter_rows] == list(range(14)), 'complete_attention_parameter_vector')
        parameters = [float(r['value']) for r in parameter_rows]
        require(all(math.isfinite(v) for v in parameters), 'finite_attention_parameters')
        for condition in ('train','changed_background'):
            rows = attention[seed,condition]
            require([int(r['sample']) for r in rows] == list(range(16)), 'all_attention_target_locations')
            correct = 0
            for row in rows:
                sample = int(row['sample'])
                expected_center = [(2*(sample//4)+.5)*2/7-1, (2*(sample%4)+.5)*2/7-1]
                near(float(row['target_row']),expected_center[0], 'attention_target_center')
                near(float(row['target_col']),expected_center[1], 'attention_target_center')
                prediction, selected = attention_replay(parameters,sample,condition=='changed_background')
                require(selected == int(row['selected_patch']), 'attention_selector_replay')
                correct += selected == sample
                near(float(row['predicted_row']),prediction[0], 'attention_controller_replay')
                near(float(row['predicted_col']),prediction[1], 'attention_controller_replay')
            value = mse((float(row[f'target_{axis}']),float(row[f'predicted_{axis}'])) for row in rows for axis in ('row','col'))
            selection_accuracy.append({'seed':seed,'condition':condition,'correct':correct,'total':16,'accuracy':correct/16})
            if condition == 'train':
                replay_train = value
            else:
                replay_test = value
    near(replay_train,float(run['train_mse']), 'winner_training_mse_replay')
    near(replay_test,float(run['test_mse']), 'winner_test_mse_replay')
    per_seed.append({'experiment':experiment,'seed':seed,'initial_mse':float(run['initial_mse']),'train_mse':float(run['train_mse']),'test_mse':float(run['test_mse']),'training_relative_improvement':1-float(run['train_mse'])/float(run['initial_mse']),'selected_batch':selected_batch})

expected_diagnostics = {
    ('cppn_regular','held_out_grid'):(625,0,0),
    ('cppn_less_regular','held_out_grid'):(625,0,0),
    ('hyperneat','training_weights'):(25,0,0),
    ('hyperneat','resolution_transfer'):(81,9,0),
    ('attention','train'):(0,16,16),
    ('attention','changed_background'):(0,16,16),
}
diagnostic_seen = set()
diagnostic_totals = Counter()
for row in tables['diagnostics.csv']:
    key = row['experiment'],row['stage']
    counts = tuple(int(row[field]) for field in ('cppn_queries','controller_calls','attention_selections'))
    require(key in expected_diagnostics and counts == expected_diagnostics[key], 'exact_diagnostic_counts')
    diagnostic_seen.add((int(row['seed']),*key))
    diagnostic_totals.update({field:int(row[field]) for field in ('cppn_queries','controller_calls','attention_selections')})
require(diagnostic_seen == {(seed,*key) for seed in range(5) for key in expected_diagnostics}, 'all_diagnostic_stages')

image_train_coordinates = {Fraction(2*i+1,12)-1 for i in range(12)}
image_test_coordinates = {Fraction(2*i+1,25)-1 for i in range(25)}
require(not image_train_coordinates.intersection(image_test_coordinates), 'exact_rational_image_coordinate_disjointness')
hyper_train = {Fraction(2*i,4)-1 for i in range(5)}
hyper_test = {Fraction(2*i,8)-1 for i in range(9)}
require(hyper_train.issubset(hyper_test), 'hyperneat_transfer_shares_all_training_coordinates')

def summary(values):
    return {'median':statistics.median(values),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),'min':min(values),'max':max(values)}

summaries = {}
for experiment in EXPERIMENTS:
    rows = [r for r in per_seed if r['experiment'] == experiment]
    summaries[experiment] = {field:summary([r[field] for r in rows]) for field in ('initial_mse','train_mse','test_mse','training_relative_improvement')}
    summaries[experiment]['completed_seeds'] = [r['seed'] for r in rows]
    summaries[experiment]['strictly_improved_training_seeds'] = [r['seed'] for r in rows if r['train_mse'] < r['initial_mse']]

baseline_variances = {}
for experiment in EXPERIMENTS[:2]:
    baseline_variances[experiment] = {}
    for size in (12,25):
        values = [image_target(experiment,center(c,size),center(r,size)) for r in range(size) for c in range(size)]
        mean = statistics.mean(values)
        baseline_variances[experiment][str(size)] = {'mean':mean,'zero_predictor_mse':mse((v,0.) for v in values),'best_constant_mse':mse((v,mean) for v in values)}

require(hashes == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths}, 'all_raw_files_unchanged_by_audit')
report = {
    'status':'passed',
    'method':'Independent Python reconstruction of the exported graphs and attention/controller parameters; no Rust optimizer calls and no raw-data writes.',
    'comparisons_absolute_tolerance':2e-12,
    'numerical_and_structural_checks': 'Automated by this script; failures raise ValueError.',
    'source_review': {
        'method': 'Manual review of the checked-in Chapter 4 protocol; these findings are recorded context, not automated source-analysis results.',
        'manifest_written_before_evolution':True,
        'fixed_budget_no_early_stopping':True,
        'image_training_uses_only_12_grid':True,
        'hyperneat_training_uses_only_5_node_substrate':True,
        'attention_training_uses_only_original_background':True,
        'heldout_evaluation_occurs_after_final_select':True,
        'no_heldout_selection_or_optimizer_update':True,
        'protocol_retuning_after_run':'No settings changed after smoke/full run; manual source review confirmed the declared fixed-budget protocol. This script does not verify tuning history.',
    },
    'row_counts': {name:len(rows) for name,rows in tables.items()},
    'completed_runs':20,
    'runtime_failures':0,
    'strict_training_improvements':20,
    'success_threshold':'No predeclared convergence threshold; success/failure rates beyond execution completion and improvement are not inferred.',
    'total_training_fitness_calls':sum(int(r['evaluations']) for r in runs.values()),
    'training_work_derived_from_fixed_cases': {'cppn_queries':2*5*4096*144+5*4096*25,'substrate_controller_calls':5*4096*5,'attention_selection_and_controller_calls':5*1536*16},
    'diagnostic_totals':dict(diagnostic_totals),
    'winner_genomes_validated_and_replayed':15,
    'winner_attention_vectors_validated_and_replayed':5,
    'maximum_absolute_comparison_errors':dict(errors),
    'checks':dict(checks),
    'summaries':summaries,
    'per_seed':per_seed,
    'attention_selection_accuracy':selection_accuracy,
    'hidden_node_activation_counts':{k:dict(v) for k,v in activation_counts.items()},
    'image_coordinate_sets_disjoint_exactly':True,
    'hyperneat_shared_x_coordinates':[str(v) for v in sorted(hyper_train & hyper_test)],
    'posthoc_image_scale_context':baseline_variances,
    'limitations':[
        'Five seeds and deterministic toy tasks; no convergence threshold, confidence claim, or speed comparison was predefined.',
        'Image errors cannot establish that the less-regular target is easier: its radial term is scaled by 0.65 and its overall target variance is lower.',
        'HyperNEAT evaluation at nine points is resolution transfer on the same kernel, including all five training x coordinates, not a new-task test.',
        'All attention winners select the target on both fixed backgrounds. Since only the same centers reach the controller, identical train/test errors follow; this does not establish broad visual generalization.',
        'Substantial across-seed variation remains for image and HyperNEAT fitting; no hidden size penalty or held-out tuning was used.',
    ],
    'raw_file_sha256':hashes,
    'audited_source_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'crates/nevo/examples/ch04_indirect.rs',ROOT/'crates/nevo/examples/ch04_support/mod.rs')},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(f"Validated 20 runs and 20 exported winners; maximum replay error {max(errors.values()):.3g}.")
print(f"Raw inputs unchanged. Report: {OUT}")
