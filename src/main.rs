//! Minimal example showing `gridr` used as a plain Rust dependency (no Python,
//! no PyO3/numpy) by calling the core grid-resampling function directly.

// The crate's `[lib] name` is `_libgridr` (required to match the Python packaging
// target), so that's the name the compiler exposes it under regardless of the
// `gridr` key used in this crate's Cargo.toml `[dependencies]`.
use _libgridr as gridr;

use gridr::core::gx_array::{GxArrayView, GxArrayViewMut};
use gridr::core::gx_grid_resampling::{array1_grid_resampling, NoCheckGridMeshValidator};
use gridr::core::interp::gx_array_view_interp::{GxArrayViewInterpolator, GxArrayViewInterpolatorNoArgs};
use gridr::core::interp::gx_linear_kernel::GxLinearInterpolator;

fn main() {
    // A 4x4 single-band source image, row-major, values 0..15.
    #[rustfmt::skip]
    let src: [f64; 16] = [
         0.0,  1.0,  2.0,  3.0,
         4.0,  5.0,  6.0,  7.0,
         8.0,  9.0, 10.0, 11.0,
        12.0, 13.0, 14.0, 15.0,
    ];
    let ima_in = GxArrayView::new(&src, 1, 4, 4);

    // A 2x2 grid whose nodes point at the four corners of the source image
    // (row, col): (0,0), (0,3), (3,0), (3,3).
    let grid_row: [f64; 4] = [0.0, 0.0, 3.0, 3.0];
    let grid_col: [f64; 4] = [0.0, 3.0, 0.0, 3.0];
    let grid_row_array = GxArrayView::new(&grid_row, 1, 2, 2);
    let grid_col_array = GxArrayView::new(&grid_col, 1, 2, 2);

    // No oversampling: one output pixel per grid node.
    let mut dst = [0.0_f64; 4];
    let mut ima_out = GxArrayViewMut::new(&mut dst, 1, 2, 2);

    let interp = GxLinearInterpolator::new(&GxArrayViewInterpolatorNoArgs {});
    let grid_checker = NoCheckGridMeshValidator {};

    array1_grid_resampling(
        &interp,
        &grid_checker,
        &ima_in,
        &grid_row_array,
        &grid_col_array,
        1, // grid_row_oversampling
        1, // grid_col_oversampling
        &mut ima_out,
        -9999.0, // nodata_val_out
        None,    // ima_mask_in
        None,    // ima_mask_in_safe_win
        None,    // ima_mask_out
        None,    // grid_win
        None,    // out_win
        None,    // ima_in_origin_row
        None,    // ima_in_origin_col
        true,    // check_boundaries
    )
    .expect("resampling failed");

    println!("Resampled source-image corners (row-major, expected [0, 3, 12, 15]):");
    println!("{dst:?}");
}
