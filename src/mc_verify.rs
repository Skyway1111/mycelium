//! Safe Rust FFI bindings to the vendored Minecraft 26.3 exact verifier (`MC-Measure` + `btree263`).

use std::os::raw::c_int;

pub const DIM_NETHER: i32 = -1;
pub const DIM_OVERWORLD: i32 = 0;

extern "C" {
    fn mc_init_lut();
    fn mc_biome_at_q(seed: u64, large: c_int, dim: c_int, qx: c_int, qy: c_int, qz: c_int) -> c_int;
    #[allow(dead_code)]
    fn mc_biome_grid(seed: u64, large: c_int, dim: c_int, qx0: c_int, qz0: c_int, qy: c_int, step: c_int, w: c_int, h: c_int, out: *mut i32);
    fn mc_coarse_area(
        seed: u64,
        large: c_int,
        dim: c_int,
        target: c_int,
        sample_y: c_int,
        center_bx: i32,
        center_bz: i32,
        step_q: c_int,
        search_rad: c_int,
        probe_stride: c_int,
        max_cells: u32,
        out_bx: *mut i32,
        out_bz: *mut i32,
    ) -> u64;
    fn mc_coarse_multi(
        seed: u64,
        large: c_int,
        dim: c_int,
        n_targets: c_int,
        target_ids: *const c_int,
        target_ys: *const c_int,
        center_bx: i32,
        center_bz: i32,
        step_q: c_int,
        search_rad: c_int,
        probe_stride: c_int,
        max_cells: u32,
        out_areas: *mut u64,
        out_bx: *mut i32,
        out_bz: *mut i32,
    );
    fn mc_measure_exact(
        seed: u64,
        large: c_int,
        dim: c_int,
        target: c_int,
        sample_y: c_int,
        start_bx: i32,
        start_bz: i32,
        max_cells: u64,
        bounded: c_int,
        cancel_flag: *const u8,
        out_min_bx: *mut i32,
        out_max_bx: *mut i32,
        out_min_bz: *mut i32,
        out_max_bz: *mut i32,
    ) -> u64;
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ExactBiomeHit {
    pub seed: u64,
    pub biome_id: i32,
    pub sample_y: i32,
    pub block_x: i64,
    pub block_z: i64,
    pub area_blocks: u64,
    pub width_blocks: i64,
    pub height_blocks: i64,
}

/// Fill `out` (row-major, `out.len() / w` rows) with biomes at quart `(qx0 + i*step, qy, qz0 + j*step)`.
#[allow(dead_code)]
pub fn biome_grid_quart(seed: u64, large: bool, dim: i32, qx0: i32, qz0: i32, qy: i32, step: i32, w: usize, out: &mut [i32]) {
    assert!(w > 0 && out.len() % w == 0);
    let h = out.len() / w;
    unsafe { mc_biome_grid(seed, large as c_int, dim, qx0, qz0, qy, step, w as c_int, h as c_int, out.as_mut_ptr()) };
}

pub fn init_mc_lut() {
    unsafe { mc_init_lut() };
}

#[inline]
pub fn biome_at_quart(seed: u64, large: bool, dim: i32, qx: i32, qy: i32, qz: i32) -> i32 {
    unsafe { mc_biome_at_q(seed, large as c_int, dim, qx, qy, qz) }
}

pub fn coarse_area(
    seed: u64,
    large: bool,
    dim: i32,
    target: i32,
    sample_y: i32,
    center_bx: i32,
    center_bz: i32,
    step_q: i32,
    search_rad: i32,
    probe_stride: i32,
    max_cells: u32,
) -> (u64, i32, i32) {
    let mut out_bx = center_bx;
    let mut out_bz = center_bz;
    let area = unsafe {
        mc_coarse_area(
            seed,
            large as c_int,
            dim,
            target,
            sample_y,
            center_bx,
            center_bz,
            step_q,
            search_rad,
            probe_stride,
            max_cells,
            &mut out_bx,
            &mut out_bz,
        )
    };
    (area, out_bx, out_bz)
}

pub fn coarse_multi(
    seed: u64,
    large: bool,
    dim: i32,
    target_ids: &[i32],
    target_ys: &[i32],
    center_bx: i32,
    center_bz: i32,
    step_q: i32,
    search_rad: i32,
    probe_stride: i32,
    max_cells: u32,
    out_areas: &mut [u64; 8],
    out_bx: &mut [i32; 8],
    out_bz: &mut [i32; 8],
) {
    let n = target_ids.len().min(8);
    unsafe {
        mc_coarse_multi(
            seed,
            large as c_int,
            dim,
            n as c_int,
            target_ids.as_ptr() as *const c_int,
            target_ys.as_ptr() as *const c_int,
            center_bx,
            center_bz,
            step_q,
            search_rad,
            probe_stride,
            max_cells,
            out_areas.as_mut_ptr(),
            out_bx.as_mut_ptr(),
            out_bz.as_mut_ptr(),
        );
    }
}

pub fn measure_exact(
    seed: u64,
    large: bool,
    dim: i32,
    target: i32,
    sample_y: i32,
    start_bx: i32,
    start_bz: i32,
    max_cells: u64,
) -> Option<ExactBiomeHit> {
    measure_exact_bounded(seed, large, dim, target, sample_y, start_bx, start_bz, max_cells, false)
}

pub fn measure_exact_capped(
    seed: u64,
    large: bool,
    dim: i32,
    target: i32,
    sample_y: i32,
    start_bx: i32,
    start_bz: i32,
    max_cells: u64,
    bounded: bool,
) -> Option<(ExactBiomeHit, bool)> {
    let mut min_x = 0i32;
    let mut max_x = 0i32;
    let mut min_z = 0i32;
    let mut max_z = 0i32;
    let limit = max_cells.max(1);
    let area = unsafe {
        mc_measure_exact(
            seed,
            large as c_int,
            dim,
            target,
            sample_y,
            start_bx,
            start_bz,
            limit,
            bounded as c_int,
            std::ptr::null(),
            &mut min_x,
            &mut max_x,
            &mut min_z,
            &mut max_z,
        )
    };
    if area == 0 {
        return None;
    }
    Some((
        ExactBiomeHit {
            seed,
            biome_id: target,
            sample_y,
            block_x: start_bx as i64,
            block_z: start_bz as i64,
            area_blocks: area,
            width_blocks: (max_x as i64 - min_x as i64 + 4),
            height_blocks: (max_z as i64 - min_z as i64 + 4),
        },
        area / 16 >= limit,
    ))
}

pub fn measure_exact_bounded(
    seed: u64,
    large: bool,
    dim: i32,
    target: i32,
    sample_y: i32,
    start_bx: i32,
    start_bz: i32,
    max_cells: u64,
    bounded: bool,
) -> Option<ExactBiomeHit> {
    measure_exact_abortable(
        seed,
        large,
        dim,
        target,
        sample_y,
        start_bx,
        start_bz,
        max_cells,
        bounded,
        None,
    )
}

pub fn measure_exact_abortable(
    seed: u64,
    large: bool,
    dim: i32,
    target: i32,
    sample_y: i32,
    start_bx: i32,
    start_bz: i32,
    max_cells: u64,
    bounded: bool,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Option<ExactBiomeHit> {
    let mut min_x = 0i32;
    let mut max_x = 0i32;
    let mut min_z = 0i32;
    let mut max_z = 0i32;
    let mut limit = max_cells.max(1);
    let cancel_ptr = cancel.map_or(std::ptr::null(), |b| b as *const std::sync::atomic::AtomicBool as *const u8);
    let area = loop {
        if cancel.map_or(false, |b| b.load(std::sync::atomic::Ordering::Relaxed)) {
            return None;
        }
        let measured = unsafe {
            mc_measure_exact(
                seed,
                large as c_int,
                dim,
                target,
                sample_y,
                start_bx,
                start_bz,
                limit,
                bounded as c_int,
                cancel_ptr,
                &mut min_x,
                &mut max_x,
                &mut min_z,
                &mut max_z,
            )
        };
        if measured == 0 || measured / 16 < limit || crate::biomes::find_biome_by_id(target).is_none() {
            break measured;
        }
        limit = limit.checked_mul(2)?;
    };
    if area == 0 {
        return None;
    }
    Some(ExactBiomeHit {
        seed,
        biome_id: target,
        sample_y,
        block_x: start_bx as i64,
        block_z: start_bz as i64,
        area_blocks: area,
        width_blocks: (max_x as i64 - min_x as i64 + 4),
        height_blocks: (max_z as i64 - min_z as i64 + 4),
    })
}
