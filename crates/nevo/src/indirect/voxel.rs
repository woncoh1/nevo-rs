use std::collections::VecDeque;

use crate::neat::{FeedForwardNetwork, NeatError};

/// Voxel labels, in the order of the CPPN's four material outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Material {
    /// Passive, compliant material.
    Soft,
    /// Passive, rigid material.
    Rigid,
    /// Active material with the first actuation phase.
    Active,
    /// Active material with the opposite phase.
    Counterphase,
}

/// A decoded morphology; material labels do not themselves simulate physics.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelGrid {
    /// Number of samples along x, y and z.
    pub shape: [usize; 3],
    /// X varies fastest: index `(z * ny + y) * nx + x`; `None` is empty.
    pub materials: Vec<Option<Material>>,
    /// Occupied samples before retaining the central connected component.
    pub occupied_before_pruning: usize,
}

/// Query a four-input, five-output CPPN and keep one six-connected component.
///
/// Inputs are x, y, z in `[-1,1]`, followed by distance from the origin; a
/// singleton axis is zero. Output 0 expresses material iff it is strictly
/// greater than `occupancy_threshold`. Outputs 1–4 choose Soft, Rigid, Active
/// or Counterphase by maximum value, with the first output winning ties.
///
/// The retained component contains the occupied sample nearest the origin;
/// ties use flat sample order. This explicitly defines "central" even when
/// the central sample is empty. Empty morphologies are valid. All dimensions
/// must be positive; at most 1,000,000 voxels may be requested per decode.
/// This is a morphology decoder, not the book's soft-body locomotion simulator.
pub fn decode_voxels(
    cppn: &FeedForwardNetwork,
    shape: [usize; 3],
    occupancy_threshold: f64,
) -> Result<VoxelGrid, NeatError> {
    if cppn.input_count() != 4 || cppn.output_count() != 5 {
        return Err(NeatError::InvalidConfig(
            "voxel CPPN requires four inputs and five outputs",
        ));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |count, &size| count.checked_mul(size))
        .filter(|&count| count > 0 && count <= 1_000_000)
        .ok_or(NeatError::InvalidConfig(
            "voxel grid requires 1..=1,000,000 samples",
        ))?;
    if !occupancy_threshold.is_finite() {
        return Err(NeatError::InvalidConfig("finite voxel threshold required"));
    }
    let [nx, ny, nz] = shape;
    let coordinate = |index: usize, size: usize| {
        if size == 1 {
            0.0
        } else {
            2.0 * index as f64 / (size - 1) as f64 - 1.0
        }
    };
    let kinds = [
        Material::Soft,
        Material::Rigid,
        Material::Active,
        Material::Counterphase,
    ];
    let mut materials = Vec::with_capacity(count);
    let mut central = None;
    let mut nearest = f64::INFINITY;
    let mut occupied = 0;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let [x, y, z] = [coordinate(x, nx), coordinate(y, ny), coordinate(z, nz)];
                let distance = (x * x + y * y + z * z).sqrt();
                let output = cppn.forward(&[x, y, z, distance])?;
                let material = if output[0] > occupancy_threshold {
                    occupied += 1;
                    if distance < nearest {
                        nearest = distance;
                        central = Some(materials.len());
                    }
                    let mut best = 0;
                    for candidate in 1..4 {
                        if output[candidate + 1] > output[best + 1] {
                            best = candidate;
                        }
                    }
                    Some(kinds[best])
                } else {
                    None
                };
                materials.push(material);
            }
        }
    }
    if let Some(start) = central {
        let mut retained = vec![false; count];
        let mut queue = VecDeque::from([start]);
        retained[start] = true;
        while let Some(index) = queue.pop_front() {
            let x = index % nx;
            let y = (index / nx) % ny;
            let z = index / (nx * ny);
            let neighbors = [
                (x > 0).then(|| index - 1),
                (x + 1 < nx).then_some(index + 1),
                (y > 0).then(|| index - nx),
                (y + 1 < ny).then_some(index + nx),
                (z > 0).then(|| index - nx * ny),
                (z + 1 < nz).then_some(index + nx * ny),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                if materials[neighbor].is_some() && !retained[neighbor] {
                    retained[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        for (material, keep) in materials.iter_mut().zip(retained) {
            if !keep {
                *material = None;
            }
        }
    }
    Ok(VoxelGrid {
        shape,
        materials,
        occupied_before_pruning: occupied,
    })
}
