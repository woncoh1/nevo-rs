//! Coordinate queries, material choice, connectivity, and bounded morphology decoding.

use nevo::indirect::{Material, decode_voxels};
use nevo::neat::{FeedForwardNetwork, InnovationTracker, NodeActivation};

fn cppn(rows: [[f64; 5]; 5], occupancy: NodeActivation) -> FeedForwardNetwork {
    let tracker = InnovationTracker::new(4, 5).unwrap();
    let mut genome = tracker
        .initial_genome(rows.into_iter().flatten().collect())
        .unwrap();
    for id in 5..10 {
        genome.set_activation(id, NodeActivation::Linear).unwrap();
    }
    genome.set_activation(5, occupancy).unwrap();
    genome.compile().unwrap()
}

#[test]
fn disconnected_islands_keep_the_nearest_component_with_stable_ties() {
    let network = cppn(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],  // occupancy = x²
            [-1.0, 0.0, 0.0, 0.0, 0.0], // soft on the left
            [1.0, 0.0, 0.0, 0.0, 0.0],  // rigid on the right
            [0.0; 5],
            [0.0; 5],
        ],
        NodeActivation::Square,
    );
    let grid = decode_voxels(&network, [5, 1, 1], 0.2).unwrap();
    assert_eq!(grid.occupied_before_pruning, 4);
    assert_eq!(
        grid.materials,
        [Some(Material::Soft), Some(Material::Soft), None, None, None]
    );
}

#[test]
fn singleton_coordinates_are_zero_and_material_ties_choose_first() {
    let network = cppn([[0.0; 5]; 5], NodeActivation::Linear);
    let grid = decode_voxels(&network, [1, 1, 1], -0.1).unwrap();
    assert_eq!(grid.shape, [1, 1, 1]);
    assert_eq!(grid.materials, [Some(Material::Soft)]);
    // Expression is strictly greater; equality leaves an empty morphology.
    assert_eq!(
        decode_voxels(&network, [1, 1, 1], 0.0).unwrap().materials,
        [None]
    );
}

#[test]
fn material_outputs_and_flat_coordinate_order_are_explicit() {
    let network = cppn(
        [
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0; 5],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        NodeActivation::Linear,
    );
    let grid = decode_voxels(&network, [2, 2, 2], 0.0).unwrap();
    use Material::{Active, Counterphase, Rigid, Soft};
    assert_eq!(grid.occupied_before_pruning, 8);
    assert_eq!(
        grid.materials,
        [
            Soft,
            Rigid,
            Active,
            Rigid,
            Counterphase,
            Rigid,
            Active,
            Rigid
        ]
        .map(Some)
    );
}

#[test]
fn radius_input_and_six_connected_neighborhoods_are_used() {
    let mut rows = [[0.0; 5]; 5];
    rows[0][3] = 1.0; // radius > 1.5 expresses only corners.
    let network = cppn(rows, NodeActivation::Linear);
    let grid = decode_voxels(&network, [3, 3, 3], 1.5).unwrap();
    assert_eq!(grid.occupied_before_pruning, 8);
    // The eight corners are only diagonally adjacent, so one corner survives.
    assert_eq!(grid.materials.iter().filter(|x| x.is_some()).count(), 1);
    assert_eq!(grid.materials[0], Some(Material::Soft));
}

#[test]
fn invalid_shapes_counts_and_thresholds_fail_before_sampling() {
    let network = cppn([[0.0; 5]; 5], NodeActivation::Linear);
    for shape in [[0, 1, 1], [usize::MAX, 2, 2], [1001, 1000, 1]] {
        assert!(decode_voxels(&network, shape, 0.0).is_err());
    }
    for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(decode_voxels(&network, [1, 1, 1], threshold).is_err());
    }
    let wrong = InnovationTracker::new(3, 1)
        .unwrap()
        .initial_genome(vec![0.0; 4])
        .unwrap()
        .compile()
        .unwrap();
    assert!(decode_voxels(&wrong, [1, 1, 1], 0.0).is_err());
}
