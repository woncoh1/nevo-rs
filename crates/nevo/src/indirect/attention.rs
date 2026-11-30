//! AttentionAgent's patch-selection bottleneck, without a value projection.

use crate::nn::{NnError, check_len, finite, matrix_shape, softmax};

/// Valid image patches and their locations in row-major patch order.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePatches {
    /// Flattened HWC patches, each of width `patch_size * patch_size * channels`.
    pub values: Vec<Vec<f64>>,
    /// Patch centers as `[row, column]` in zero-based pixel-index coordinates.
    pub centers: Vec<[f64; 2]>,
    height: usize,
    width: usize,
}

impl ImagePatches {
    /// Flatten selected centers into `[row0, column0, row1, column1, ...]`.
    ///
    /// Pixel indices are normalized to `[-1, 1]` using the image dimensions;
    /// an axis of size one maps to zero. Selection order is preserved. A
    /// missing index or nonfinite center is an error.
    pub fn selected_centers(&self, indices: &[usize]) -> Result<Vec<f64>, NnError> {
        let mut features = Vec::with_capacity(
            indices
                .len()
                .checked_mul(2)
                .ok_or(NnError::Overflow("patch center feature count"))?,
        );
        for &index in indices {
            let center = self
                .centers
                .get(index)
                .ok_or(NnError::InvalidShape("patch index is out of bounds"))?;
            check_len(center, 2, "patch center")?;
            for (&coordinate, size) in center.iter().zip([self.height, self.width]) {
                features.push(if size == 1 {
                    0.0
                } else {
                    finite(2.0 * coordinate / (size - 1) as f64 - 1.0, "patch center")?
                });
            }
        }
        Ok(features)
    }
}

/// Extract square patches from a flat `[height, width, channels]` image.
///
/// Pixels and patches both use row-major HWC order (channels vary fastest).
/// The window advances by `stride` along both axes, without padding, and emits
/// only complete patches. No pixel normalization is implicit. All dimensions,
/// window size and stride must be positive, the window must fit, and the image
/// must have exactly the declared number of finite values.
pub fn image_patches(
    image: &[f64],
    height: usize,
    width: usize,
    channels: usize,
    patch_size: usize,
    stride: usize,
) -> Result<ImagePatches, NnError> {
    if height == 0 || width == 0 || channels == 0 || patch_size == 0 || stride == 0 {
        return Err(NnError::InvalidShape(
            "image and patch dimensions must be positive",
        ));
    }
    if patch_size > height || patch_size > width {
        return Err(NnError::InvalidShape("patch must fit inside the image"));
    }
    let image_size = height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(NnError::Overflow("image size"))?;
    check_len(image, image_size, "image pixels")?;
    let patch_width = patch_size
        .checked_mul(patch_size)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(NnError::Overflow("patch size"))?;
    let mut result = ImagePatches {
        values: Vec::new(),
        centers: Vec::new(),
        height,
        width,
    };
    for top in (0..=height - patch_size).step_by(stride) {
        for left in (0..=width - patch_size).step_by(stride) {
            let mut patch = Vec::with_capacity(patch_width);
            for row in top..top + patch_size {
                let start = (row * width + left) * channels;
                patch.extend_from_slice(&image[start..start + patch_size * channels]);
            }
            result.values.push(patch);
            let offset = (patch_size - 1) as f64 / 2.0;
            result
                .centers
                .push([top as f64 + offset, left as f64 + offset]);
        }
    }
    Ok(result)
}

/// A selection and the complete attention scores that explain it.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionSelection {
    /// Indices in descending importance order; exact ties use ascending index.
    pub indices: Vec<usize>,
    /// Column sums of `attention`, retained in original input order.
    pub importance: Vec<f64>,
    /// Row-normalized query-to-key probabilities: `[input_count, input_count]`.
    pub attention: Vec<Vec<f64>>,
}

/// Q/K-only self-attention followed by importance voting and top-K selection.
///
/// Parameters are the row-major `[input_width, projection_width]` matrices
/// `Wq`, then `Wk`, with no biases. This implements Chapter 4's selection
/// mechanism, not its full trained game agent: feature retrieval, controller,
/// optimization, and episode memory remain caller-owned.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionSelector {
    input_width: usize,
    projection_width: usize,
    parameters: Vec<f64>,
}

impl AttentionSelector {
    /// Number of scalars in the two projection matrices.
    pub fn parameter_count(input_width: usize, projection_width: usize) -> Result<usize, NnError> {
        if input_width == 0 || projection_width == 0 {
            return Err(NnError::InvalidShape("attention widths must be positive"));
        }
        input_width
            .checked_mul(projection_width)
            .and_then(|count| count.checked_mul(2))
            .ok_or(NnError::Overflow("attention selector parameter count"))
    }

    /// Construct a selector after checking matrix dimensions and finite weights.
    pub fn new(
        input_width: usize,
        projection_width: usize,
        parameters: Vec<f64>,
    ) -> Result<Self, NnError> {
        check_len(
            &parameters,
            Self::parameter_count(input_width, projection_width)?,
            "attention selector parameters",
        )?;
        Ok(Self {
            input_width,
            projection_width,
            parameters,
        })
    }

    /// Borrow the flat projection matrices in `Wq`, `Wk` order.
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }

    /// Compute `row_softmax(Q K^T / sqrt(d))`, sum columns, and select `top_k`.
    ///
    /// `tokens` must be a nonempty finite matrix of the configured input width,
    /// and `1 <= top_k <= tokens.len()`. Rows each cast one vote; column totals
    /// measure votes received. Summing rows instead would assign every token the
    /// same importance. There is no V projection or weighted-value output.
    /// Attention storage is quadratic in the number of tokens. Overflow is an
    /// error, while tiny softmax probabilities may underflow to zero.
    pub fn select(&self, tokens: &[Vec<f64>], top_k: usize) -> Result<AttentionSelection, NnError> {
        let (count, width) = matrix_shape(tokens, "attention selector tokens")?;
        if width != self.input_width || top_k == 0 || top_k > count {
            return Err(NnError::InvalidShape(
                "attention input width or selection size is invalid",
            ));
        }
        count
            .checked_mul(count)
            .ok_or(NnError::Overflow("attention matrix size"))?;
        let (query_weights, key_weights) = self.parameters.split_at(self.parameters.len() / 2);
        let queries = self.project(tokens, query_weights)?;
        let keys = self.project(tokens, key_weights)?;
        let scale = (self.projection_width as f64).sqrt();
        let mut attention = Vec::with_capacity(count);
        let mut importance = vec![0.0; count];
        for query in &queries {
            let mut logits = Vec::with_capacity(count);
            for key in &keys {
                let mut dot = 0.0;
                for (&q, &k) in query.iter().zip(key) {
                    dot = finite(dot + q * k, "attention selector dot product")?;
                }
                logits.push(dot / scale);
            }
            let probabilities = softmax(&logits)?;
            for (score, &probability) in importance.iter_mut().zip(&probabilities) {
                *score = finite(*score + probability, "attention importance")?;
            }
            attention.push(probabilities);
        }
        let mut indices: Vec<_> = (0..count).collect();
        indices.sort_by(|&a, &b| importance[b].total_cmp(&importance[a]).then(a.cmp(&b)));
        indices.truncate(top_k);
        Ok(AttentionSelection {
            indices,
            importance,
            attention,
        })
    }

    fn project(&self, tokens: &[Vec<f64>], weights: &[f64]) -> Result<Vec<Vec<f64>>, NnError> {
        tokens
            .iter()
            .map(|token| {
                let mut projection = vec![0.0; self.projection_width];
                for (&value, row) in token
                    .iter()
                    .zip(weights.chunks_exact(self.projection_width))
                {
                    for (output, &weight) in projection.iter_mut().zip(row) {
                        *output =
                            finite(*output + value * weight, "attention selector projection")?;
                    }
                }
                Ok(projection)
            })
            .collect()
    }
}
