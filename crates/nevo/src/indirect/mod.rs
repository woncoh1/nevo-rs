//! Indirect representations: compact programs generate larger phenotypes.
//!
//! CPPNs use [`crate::algorithms::NeatConfig::cppn`] and the existing NEAT
//! genome. Decoding belongs in evaluation; Generate–Evaluate–Select stays the
//! same. These scalar building blocks keep shapes, state and resource limits
//! explicit and do not require a tensor or simulation backend.

mod attention;
mod development;
mod hyperneat;
mod voxel;

pub use attention::{AttentionSelection, AttentionSelector, ImagePatches, image_patches};
pub use development::{
    LSystemError, hebbian_step, hebbian_update, inverse_dct2, reaction_diffusion_step,
    rewrite_lsystem,
};
pub use hyperneat::{
    DecodedSubstrate, EsHyperneatConfig, HyperneatConfig, LayerMapping, Point, Substrate,
    decode_es_hyperneat,
};
pub use voxel::{Material, VoxelGrid, decode_voxels};
