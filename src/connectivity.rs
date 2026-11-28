//! Local, climate-aware component ranking for biome sites.
use crate::biomes::{BiomeSpec, ALL_BIOMES};

extern "C" {
    fn mc_site_biome(seed: u64, large: i32, dim: i32, x: i32, y: i32, z: i32) -> i32;
    fn mc_component_score(
        seed: u64,
        large: i32,
        dim: i32,
        target: i32,
        y: i32,
        x: i32,
        z: i32,
        step: i32,
        radius: i32,
        spacing: i32,
        bx: *mut i32,
        bz: *mut i32,
    ) -> u64;
}

pub fn local(
    seed: u64,
    large: bool,
    spec: &BiomeSpec,
    x: i32,
    z: i32,
    wr: u64,
    nearby: bool,
) -> (u64, i32, i32) {
    let step = ((wr as f64).sqrt() / 96.0).round().clamp(3., 192.) as i32;
    let (mut bx, mut bz) = (x, z);
    let eval = |step, bx: &mut i32, bz: &mut i32| unsafe {
        mc_component_score(
            seed,
            large as i32,
            spec.dim,
            spec.id,
            spec.sample_y,
            x,
            z,
            step,
            if nearby { 3 } else { 0 },
            4,
            bx,
            bz,
        )
    };
    let mut score = eval(step, &mut bx, &mut bz);
    if !nearby && score >= wr / 32 && !qualifies(score, wr) {
        score = score.max(eval((3 * step + 1) / 2, &mut bx, &mut bz));
    }
    (score, bx, bz)
}

pub fn qualifies(score: u64, reference: u64) -> bool {
    score >= reference.div_ceil(7)
}

pub struct Scout {
    targets: Vec<(i32, i32, [Option<usize>; 256])>,
}
impl Scout {
    pub fn new(indices: &[usize], large: bool, origin: bool) -> Self {
        let mut targets = Vec::<(i32, i32, [Option<usize>; 256])>::new();
        for &idx in indices {
            let b = &ALL_BIOMES[idx];
            let ys = [b.sample_y, b.record_y(large, origin)];
            for &y in &ys {
                let plane = match targets.iter().position(|p| (p.0, p.1) == (b.dim, y)) {
                    Some(i) => i,
                    None => {
                        targets.push((b.dim, y, [None; 256]));
                        targets.len() - 1
                    }
                };
                targets[plane].2[b.id as usize] = Some(idx);
            }
        }
        Self { targets }
    }

    pub fn site(
        &self,
        seed: u64,
        large: bool,
        x: i32,
        z: i32,
        origin: bool,
        nearby: bool,
        min_size: Option<u64>,
        skip_biome: impl Fn(usize) -> bool,
        mut accept: impl FnMut(usize, i32, u64, i32, i32),
    ) {
        for (dim, y, ids) in &self.targets {
            let id = unsafe { mc_site_biome(seed, large as i32, *dim, x, *y, z) };
            let Some(idx) = usize::try_from(id)
                .ok()
                .and_then(|k| ids.get(k))
                .copied()
                .flatten()
            else {
                continue;
            };
            if skip_biome(idx) {
                continue;
            }
            let spec = BiomeSpec {
                sample_y: *y,
                ..ALL_BIOMES[idx]
            };
            let wr = spec.wr_target(large, origin);
            let (score, bx, bz) = local(seed, large, &spec, x, z, wr, nearby);
            if qualifies(score, min_size.unwrap_or(wr).min(wr)) {
                accept(idx, *y, score, bx, bz);
            }
        }
    }
}
