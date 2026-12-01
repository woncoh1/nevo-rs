//! Small developmental encodings and local learning operations from Chapter 4.

use crate::nn::{NnError, check_finite, check_len, finite, matrix_shape};
use std::{error::Error, fmt};

/// A deterministic grammar is ambiguous or exceeds its caller-supplied limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LSystemError {
    /// Two productions have the same left-hand symbol.
    DuplicateRule(char),
    /// The axiom or a rewritten generation exceeds this number of symbols.
    ExpansionLimit(usize),
}

impl fmt::Display for LSystemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateRule(symbol) => write!(f, "duplicate L-system rule for {symbol:?}"),
            Self::ExpansionLimit(limit) => write!(f, "L-system exceeds {limit} symbols"),
        }
    }
}

impl Error for LSystemError {}

/// Apply a deterministic context-free L-system for `steps` parallel rewrites.
///
/// All productions read the previous generation. Unmatched symbols pass through,
/// empty replacements delete symbols, and duplicate rules are rejected. The
/// limit counts Unicode scalar values, not UTF-8 bytes, including the axiom.
/// A failed expansion returns no partial generation and leaves inputs unchanged.
pub fn rewrite_lsystem(
    input: &str,
    rules: &[(char, &str)],
    steps: usize,
    max_symbols: usize,
) -> Result<String, LSystemError> {
    for (index, (symbol, _)) in rules.iter().enumerate() {
        if rules[..index]
            .iter()
            .any(|(previous, _)| previous == symbol)
        {
            return Err(LSystemError::DuplicateRule(*symbol));
        }
    }
    if input.chars().count() > max_symbols {
        return Err(LSystemError::ExpansionLimit(max_symbols));
    }
    let mut current = input.to_owned();
    for _ in 0..steps {
        let mut next = String::new();
        let mut count = 0usize;
        for symbol in current.chars() {
            let replacement = rules.iter().find(|(left, _)| *left == symbol);
            let added = replacement.map_or(1, |(_, right)| right.chars().count());
            count = count
                .checked_add(added)
                .filter(|&length| length <= max_symbols)
                .ok_or(LSystemError::ExpansionLimit(max_symbols))?;
            if let Some((_, right)) = replacement {
                next.push_str(right);
            } else {
                next.push(symbol);
            }
        }
        current = next;
    }
    Ok(current)
}

/// One Hebbian update with weight decay: `w + alpha * pre * post - beta * w`.
///
/// All five scalars must be finite; rates may have either sign. This function
/// uses the supplied pre-update activations and weight, with no clipping. The
/// caller owns activation timing, episode resets, and inheritance of learning.
pub fn hebbian_step(
    weight: f64,
    pre: f64,
    post: f64,
    alpha: f64,
    beta: f64,
) -> Result<f64, NnError> {
    check_finite(&[weight, pre, post, alpha, beta], "Hebbian inputs")?;
    let change = finite(alpha * pre * post - beta * weight, "Hebbian change")?;
    finite(weight + change, "Hebbian weight")
}

/// Update a vector of connections, committing only if every update succeeds.
///
/// Each slice has one entry per connection: activations and rates are aligned
/// with `weights`, rather than interpreted as the axes of a dense matrix.
/// Empty slices are a valid no-op. No weights change after a shape, finite-value,
/// or arithmetic error.
pub fn hebbian_update(
    weights: &mut [f64],
    pre: &[f64],
    post: &[f64],
    alpha: &[f64],
    beta: &[f64],
) -> Result<(), NnError> {
    check_finite(weights, "Hebbian weights")?;
    for (values, context) in [
        (pre, "Hebbian presynaptic activations"),
        (post, "Hebbian postsynaptic activations"),
        (alpha, "Hebbian learning rates"),
        (beta, "Hebbian decay rates"),
    ] {
        check_len(values, weights.len(), context)?;
    }
    let next: Result<Vec<_>, _> = (0..weights.len())
        .map(|i| hebbian_step(weights[i], pre[i], post[i], alpha[i], beta[i]))
        .collect();
    weights.copy_from_slice(&next?);
    Ok(())
}

/// Decode a compact low-frequency block with an orthonormal 2D inverse DCT.
///
/// `coefficients[u][v]` is a rectangular top-left block of the target frequency
/// matrix; all omitted coefficients are zero. The returned matrix is row-major
/// `[rows, columns]`, with basis `a(u,N) * cos(pi * (x + 0.5) * u / N)`, where
/// `a(0,N) = sqrt(1/N)` and `a(u,N) = sqrt(2/N)` for `u > 0`.
///
/// This is an explicit ordering choice for a reusable compressed decoder, not
/// a reproduction of a particular Compressed Network Search experiment.
/// Dimensions and coefficients must be nonempty, finite, and compatible.
pub fn inverse_dct2(
    coefficients: &[Vec<f64>],
    rows: usize,
    columns: usize,
) -> Result<Vec<Vec<f64>>, NnError> {
    let (frequency_rows, frequency_columns) = matrix_shape(coefficients, "DCT coefficients")?;
    if rows < frequency_rows || columns < frequency_columns {
        return Err(NnError::InvalidShape(
            "DCT target must contain the coefficient block",
        ));
    }
    rows.checked_mul(columns)
        .ok_or(NnError::Overflow("DCT target size"))?;
    let basis = |frequency: usize, position: usize, size: usize| {
        let scale = (if frequency == 0 { 1.0 } else { 2.0 } / size as f64).sqrt();
        scale
            * (std::f64::consts::PI * (position as f64 + 0.5) * frequency as f64 / size as f64)
                .cos()
    };
    let mut horizontal = vec![vec![0.0; columns]; frequency_rows];
    for (row, coefficients) in horizontal.iter_mut().zip(coefficients) {
        for (x, output) in row.iter_mut().enumerate() {
            for (v, coefficient) in coefficients.iter().enumerate() {
                *output = finite(*output + coefficient * basis(v, x, columns), "inverse DCT")?;
            }
        }
    }
    let mut output = vec![vec![0.0; columns]; rows];
    for (y, row) in output.iter_mut().enumerate() {
        for (u, horizontal_row) in horizontal.iter().enumerate() {
            let factor = basis(u, y, rows);
            for (value, horizontal_value) in row.iter_mut().zip(horizontal_row) {
                *value = finite(*value + factor * horizontal_value, "inverse DCT")?;
            }
        }
    }
    Ok(output)
}

/// One synchronous reaction-diffusion Euler step on a periodic 2D unit grid.
///
/// The row-major field contains `N` chemical concentrations per cell. Each
/// species has its own nonnegative diffusion coefficient and a five-point
/// Laplacian; `reaction` supplies its local rates from the old concentrations.
/// No reaction law is assumed. Dimensions and `N` must be positive, `dt` must
/// be finite and positive, and all states, rates, and computations must be
/// finite. Inputs remain unchanged after any error.
///
/// The caller chooses a stable time step: finite output alone does not imply
/// numerical stability or nonnegative concentrations. There is no clipping or
/// automatic integration refinement. This is equation 4.1's numerical building
/// block, not a complete gene regulatory network or neural growth model.
pub fn reaction_diffusion_step<const N: usize>(
    field: &[[f64; N]],
    height: usize,
    width: usize,
    diffusion: [f64; N],
    dt: f64,
    reaction: impl Fn(&[f64; N]) -> [f64; N],
) -> Result<Vec<[f64; N]>, NnError> {
    if N == 0 || height == 0 || width == 0 {
        return Err(NnError::InvalidShape(
            "reaction-diffusion dimensions must be positive",
        ));
    }
    let count = height
        .checked_mul(width)
        .ok_or(NnError::Overflow("field size"))?;
    if field.len() != count {
        return Err(NnError::LengthMismatch {
            context: "reaction-diffusion field",
            expected: count,
            actual: field.len(),
        });
    }
    check_finite(&diffusion, "diffusion coefficients")?;
    check_finite(&[dt], "Euler time step")?;
    if diffusion.iter().any(|&value| value < 0.0) || dt <= 0.0 {
        return Err(NnError::InvalidShape(
            "diffusion must be nonnegative and time step positive",
        ));
    }
    for cell in field {
        check_finite(cell, "chemical concentrations")?;
    }
    let mut next = Vec::with_capacity(count);
    for (index, cell) in field.iter().enumerate() {
        let row = index / width;
        let column = index % width;
        let up = if row == 0 { height - 1 } else { row - 1 };
        let down = if row + 1 == height { 0 } else { row + 1 };
        let left = if column == 0 { width - 1 } else { column - 1 };
        let right = if column + 1 == width { 0 } else { column + 1 };
        let neighbors = [
            up * width + column,
            down * width + column,
            row * width + left,
            row * width + right,
        ];
        let rates = reaction(cell);
        check_finite(&rates, "reaction rates")?;
        let mut output = [0.0; N];
        for species in 0..N {
            let mut laplacian = 0.0;
            for neighbor in neighbors {
                laplacian = finite(
                    laplacian + field[neighbor][species] - cell[species],
                    "diffusion Laplacian",
                )?;
            }
            let rate = finite(
                diffusion[species] * laplacian + rates[species],
                "reaction-diffusion rate",
            )?;
            output[species] = finite(cell[species] + dt * rate, "reaction-diffusion step")?;
        }
        next.push(output);
    }
    Ok(next)
}
