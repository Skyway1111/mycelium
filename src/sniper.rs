//! Per-biome WR-verified sniper profiles (single source of truth for CLI `--sniper`,
//! `verify-records --sniper`, Fleet single-biome specialization, and GUI Sniper Presets).
//!
//! Every entry below is empirically calibrated against the current official Minecraft 26.3
//! World Record seed (Spreadsheet + `RECORDS_LB.md` + `RECORDS_SB.md` + `fleet_lb_new_wrs.log`)
//! with healthy statistical headroom so it verifies the WR AND maximizes WR seeds / GPU-hour
//! without mass-excluding valid seeds.

use crate::engine_control::{BiomeRule, ChannelTuning, SearchScope};

/// 2-octave `(T, C, H, E, W)` climate envelope for GPU Lattice/Origin single-biome sniping
/// (includes ±0.14–0.17 margin over 5-octave Minecraft thresholds for Oct 2+ variance).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SniperClimate {
    pub t_min: f32,
    pub t_max: f32,
    pub c_min: f32,
    pub c_max: f32,
    pub h_min: f32,
    pub h_max: f32,
    pub e_min: f32,
    pub e_max: f32,
    pub w_min: f32,
    pub w_max: f32,
}

impl SniperClimate {
    pub const fn new(
        t_min: f32, t_max: f32,
        c_min: f32, c_max: f32,
        h_min: f32, h_max: f32,
        e_min: f32, e_max: f32,
    ) -> Self {
        Self { t_min, t_max, c_min, c_max, h_min, h_max, e_min, e_max, w_min: -2.0, w_max: 2.0 }
    }

    /// Kernel `float4`/`float2` climate arguments `(T, C)`, `(H, E)`, `W`.
    pub fn tc(&self) -> [f32; 4] { [self.t_min, self.t_max, self.c_min, self.c_max] }
    pub fn he(&self) -> [f32; 4] { [self.h_min, self.h_max, self.e_min, self.e_max] }
    pub fn w(&self) -> [f32; 2] { [self.w_min, self.w_max] }

    pub const fn with_w(mut self, w_min: f32, w_max: f32) -> Self {
        self.w_min = w_min;
        self.w_max = w_max;
        self
    }
}

/// Exact Minecraft 26.3 `(T, C, H, E, W)` climate envelope (±0.14–0.17 Oct-2+ safety margin) for any Overworld biome.
pub fn biome_climate(slug: &str) -> SniperClimate {
    const ALL: (f32, f32) = (-2.0, 2.0);
    // Temperature bands with ±0.14 margin:
    // T0: [-2.0, -0.31], T1: [-0.59, -0.01], T2: [-0.29, 0.34], T3: [0.06, 0.69], T4: [0.41, 2.0]
    // Humidity bands with ±0.14 margin:
    // H0: [-2.0, -0.21], H1: [-0.49, 0.04], H2: [-0.24, 0.24], H3: [-0.04, 0.44], H4: [0.16, 2.0]
    // Continentalness: Mushroom [-2.0,-0.91], DeepOcn [-1.19,-0.31], Ocn [-0.60,-0.05], Coast [-0.33,0.17], Land [-0.30,2.0], Inland [-0.11,2.0]
    // Erosion: E0..1 [-2.0,-0.08], E2..4 [-0.51,0.69], E5..6 [0.31,2.0]
    // Weirdness: River [-0.05,0.05], Sulfur [-1.10,-0.85], Jagged [-0.93,-0.40], Frozen [0.40,0.93], Cherry [0.27,1.0]
    match slug {
        "mushroom_fields" => SniperClimate::new(ALL.0, ALL.1, -2.0, -0.88, ALL.0, ALL.1, ALL.0, ALL.1),
        // Underground caves win Minecraft's 6D Euclidean Voronoi tree whenever dist(axis) < Depth (~0.55 at y=-4..0):
        // Dripstone: C > 0.80 - D (~0.25); Lush: H > 0.70 - D (~0.15); Sulfur: W < -0.85 + D (~-0.25)!
        "dripstone_caves" => SniperClimate::new(ALL.0, ALL.1, 0.35, 2.0, ALL.0, ALL.1, ALL.0, ALL.1),
        "deep_dark" => SniperClimate::new(ALL.0, ALL.1, ALL.0, ALL.1, ALL.0, ALL.1, -2.0, -0.22),
        "lush_caves" => SniperClimate::new(ALL.0, ALL.1, ALL.0, ALL.1, 0.30, 2.0, ALL.0, ALL.1),
        "sulfur_caves" => SniperClimate::new(ALL.0, ALL.1, -0.33, 0.70, ALL.0, ALL.1, 0.30, 2.0).with_w(-2.0, -0.15),
        "desert" => SniperClimate::new(0.40, 2.0, -0.34, 2.0, ALL.0, ALL.1, ALL.0, ALL.1),
        "warm_ocean" => SniperClimate::new(0.40, 2.0, -1.20, -0.05, ALL.0, ALL.1, ALL.0, ALL.1),
        "badlands" => SniperClimate::new(0.40, 2.0, -0.34, 2.0, -2.0, 0.25, -2.0, 0.20),
        "wooded_badlands" => SniperClimate::new(0.40, 2.0, -0.34, 2.0, -0.05, 2.0, -2.0, 0.20),
        "eroded_badlands" => SniperClimate::new(0.40, 2.0, -0.34, 2.0, -2.0, 0.05, -2.0, 0.20).with_w(-0.20, 2.0),
        "frozen_ocean" => SniperClimate::new(-2.0, -0.30, -0.60, -0.05, ALL.0, ALL.1, ALL.0, ALL.1),
        "deep_frozen_ocean" => SniperClimate::new(-2.0, -0.30, -1.20, -0.30, ALL.0, ALL.1, ALL.0, ALL.1),
        "snowy_plains" => SniperClimate::new(-2.0, -0.30, -0.34, 2.0, -2.0, 0.25, ALL.0, ALL.1),
        "ice_spikes" => SniperClimate::new(-2.0, -0.30, -0.34, 2.0, -2.0, -0.20, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "snowy_taiga" => SniperClimate::new(-2.0, -0.30, -0.34, 2.0, -0.25, 2.0, ALL.0, ALL.1),
        "snowy_beach" => SniperClimate::new(-2.0, -0.30, -0.34, 0.05, ALL.0, ALL.1, -0.37, 2.0).with_w(-2.0, 0.42),
        "snowy_slopes" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, -2.0, 0.05, -2.0, -0.22),
        "grove" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, -0.25, 2.0, -2.0, -0.22),
        "frozen_peaks" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, ALL.0, ALL.1, -2.0, -0.22).with_w(0.25, 1.10),
        "jagged_peaks" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, ALL.0, ALL.1, -2.0, -0.22).with_w(-1.10, -0.25),
        "stony_peaks" => SniperClimate::new(0.05, 0.70, -0.34, 2.0, ALL.0, ALL.1, -2.0, -0.22),
        "stony_shore" => SniperClimate::new(ALL.0, ALL.1, -0.34, 0.05, ALL.0, ALL.1, -2.0, -0.07),
        "swamp" => SniperClimate::new(-0.60, 0.35, -0.26, 2.0, ALL.0, ALL.1, 0.40, 2.0),
        "mangrove_swamp" => SniperClimate::new(0.05, 2.0, -0.26, 2.0, ALL.0, ALL.1, 0.40, 2.0),
        "ocean" => SniperClimate::new(-0.30, 0.35, -0.60, -0.05, ALL.0, ALL.1, ALL.0, ALL.1),
        "deep_ocean" => SniperClimate::new(-0.30, 0.35, -1.20, -0.30, ALL.0, ALL.1, ALL.0, ALL.1),
        "cold_ocean" => SniperClimate::new(-0.60, 0.00, -0.60, -0.05, ALL.0, ALL.1, ALL.0, ALL.1),
        "deep_cold_ocean" => SniperClimate::new(-0.60, 0.00, -1.20, -0.30, ALL.0, ALL.1, ALL.0, ALL.1),
        "lukewarm_ocean" => SniperClimate::new(0.05, 0.70, -0.60, -0.05, ALL.0, ALL.1, ALL.0, ALL.1),
        "deep_lukewarm_ocean" => SniperClimate::new(0.05, 0.70, -1.20, -0.30, ALL.0, ALL.1, ALL.0, ALL.1),
        "beach" => SniperClimate::new(-0.60, 0.70, -0.34, 0.05, ALL.0, ALL.1, -0.37, 2.0).with_w(-2.0, 0.42),
        "forest" => SniperClimate::new(-0.60, 0.70, -0.34, 2.0, -0.25, 0.45, ALL.0, ALL.1),
        "plains" => SniperClimate::new(-0.60, 0.70, -0.34, 2.0, -2.0, 0.25, ALL.0, ALL.1),
        "sunflower_plains" => SniperClimate::new(-0.30, 0.35, -0.34, 2.0, -2.0, -0.20, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "flower_forest" => SniperClimate::new(-0.30, 0.35, -0.34, 2.0, -2.0, -0.20, ALL.0, ALL.1).with_w(-2.0, 0.12),
        "dappled_forest" => SniperClimate::new(-0.60, 0.00, -0.34, 2.0, -2.0, -0.20, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "birch_forest" => SniperClimate::new(-0.30, 0.35, -0.34, 2.0, -0.05, 0.45, ALL.0, ALL.1),
        "old_growth_birch_forest" => SniperClimate::new(-0.30, 0.35, -0.34, 2.0, -0.05, 0.45, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "dark_forest" => SniperClimate::new(-0.30, 0.35, -0.34, 2.0, 0.15, 2.0, ALL.0, ALL.1),
        "pale_garden" => SniperClimate::new(-0.30, 0.35, -0.12, 2.0, 0.15, 2.0, -0.93, 0.20),
        "taiga" => SniperClimate::new(-2.0, 0.00, -0.34, 2.0, -0.05, 2.0, ALL.0, ALL.1),
        "old_growth_pine_taiga" => SniperClimate::new(-0.60, 0.00, -0.34, 2.0, 0.15, 2.0, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "old_growth_spruce_taiga" => SniperClimate::new(-0.60, 0.00, -0.34, 2.0, 0.15, 2.0, ALL.0, ALL.1).with_w(-2.0, 0.12),
        "savanna" => SniperClimate::new(0.05, 0.70, -0.34, 2.0, -2.0, 0.05, ALL.0, ALL.1),
        "savanna_plateau" => SniperClimate::new(0.05, 0.70, -0.26, 2.0, -2.0, 0.05, -2.0, 0.20),
        "jungle" => SniperClimate::new(0.05, 0.70, -0.34, 2.0, -0.05, 2.0, ALL.0, ALL.1),
        "sparse_jungle" => SniperClimate::new(0.05, 0.70, -0.34, 2.0, -0.05, 0.45, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "bamboo_jungle" => SniperClimate::new(0.05, 0.70, -0.34, 2.0, 0.15, 2.0, ALL.0, ALL.1).with_w(-0.20, 2.0),
        "cherry_grove" => SniperClimate::new(-0.60, 0.35, -0.12, 2.0, -2.0, 0.05, -0.93, 0.20).with_w(0.12, 2.0),
        "meadow" => SniperClimate::new(-0.60, 0.35, -0.12, 2.0, -2.0, 0.45, -0.93, 0.20),
        "windswept_hills" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, -2.0, 0.25, 0.30, 0.70),
        "windswept_forest" => SniperClimate::new(-2.0, 0.35, -0.34, 2.0, -0.05, 2.0, 0.30, 0.70),
        "windswept_gravelly_hills" => SniperClimate::new(-2.0, 0.00, -0.34, 2.0, -2.0, 0.05, 0.30, 0.70),
        "windswept_savanna" => SniperClimate::new(-0.30, 2.0, -0.34, 0.18, -2.0, 0.45, 0.30, 0.70).with_w(-0.10, 2.0),
        "river" => SniperClimate::new(-0.60, 2.0, -0.34, 2.0, ALL.0, ALL.1, ALL.0, ALL.1).with_w(-0.22, 0.22),
        "frozen_river" => SniperClimate::new(-2.0, -0.30, -0.34, 2.0, ALL.0, ALL.1, ALL.0, ALL.1).with_w(-0.22, 0.22),
        _ => SniperClimate::new(ALL.0, ALL.1, ALL.0, ALL.1, ALL.0, ALL.1, ALL.0, ALL.1),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SniperProfile {
    pub slug: &'static str,
    pub large: bool,
    pub channel: &'static str,
    pub scope: SearchScope,
    pub q_max: f32,
    pub q_w0: f32,
    pub q_w1: f32,
    pub hi_cut: f32,
    pub lo_cut: f32,
    pub sum_min: f32,
    pub ab01_min: f32,
    pub top_k: u32,
    pub coarse_ratio: f32,
    pub wr_seed: i64,
    pub wr_x: i32,
    pub wr_z: i32,
    pub wr_area: u64,
}

impl SniperProfile {
    pub fn to_channel_tuning(&self) -> ChannelTuning {
        let is_crt = !matches!(self.channel, "LATTICE" | "ORIG_TURBO" | "ORIG_EXACT");
        ChannelTuning {
            q_max: if self.q_max > 0.0 { Some(self.q_max) } else { None },
            q_w0: if is_crt { Some(self.q_w0) } else { None },
            q_w1: if is_crt { Some(self.q_w1) } else { None },
            hi_cut: if self.hi_cut > 0.0 { Some(self.hi_cut) } else { None },
            lo_cut: if self.lo_cut > 0.0 { Some(self.lo_cut) } else { None },
            sum_min: if self.sum_min > 0.0 { Some(self.sum_min) } else { None },
            ab01_min: if self.ab01_min > 0.0 { Some(self.ab01_min) } else { None },
            top_k: if is_crt && self.top_k != 6 { Some(self.top_k) } else { None },
        }
    }

    pub fn to_biome_rule(&self) -> BiomeRule {
        BiomeRule {
            min_area: None,
            keep_hunting_past_wr: false,
            sample_y: None,
            priority_boost: 1,
            coarse_ratio: Some(self.coarse_ratio),
        }
    }

    pub fn summary_line(&self) -> String {
        if matches!(self.channel, "LATTICE" | "ORIG_EXACT") {
            format!(
                "{} · climate-locked · orig≥{:.2} lat≥{:.2}",
                self.channel, self.hi_cut, self.lo_cut
            )
        } else if self.channel == "ORIG_TURBO" {
            format!("ORIG_TURBO · p<{:.5} · orig≥{:.2}", self.q_max, self.hi_cut)
        } else {
            format!(
                "{} · p<{:.5} (w={:.2}/{:.2}) · hi={:.3} ab≥{:.3} topK={}",
                self.channel, self.q_max, self.q_w0, self.q_w1, self.hi_cut, self.ab01_min, self.top_k
            )
        }
    }
}

macro_rules! sp {
    ($slug:expr, $large:expr, $ch:expr, $sc:expr, $q:expr, $w0:expr, $w1:expr, $hi:expr, $lo:expr, $sm:expr, $ab:expr, $tk:expr, $cr:expr, $seed:expr, $x:expr, $z:expr, $area:expr) => {
        SniperProfile {
            slug: $slug,
            large: $large,
            channel: $ch,
            scope: $sc,
            q_max: $q,
            q_w0: $w0,
            q_w1: $w1,
            hi_cut: $hi,
            lo_cut: $lo,
            sum_min: $sm,
            ab01_min: $ab,
            top_k: $tk,
            coarse_ratio: $cr,
            wr_seed: $seed,
            wr_x: $x,
            wr_z: $z,
            wr_area: $area,
        }
    };
}

pub const SNIPER_LB: &[SniperProfile] = &[
    sp!("mushroom_fields", true, "C_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.25, 0.195, 0.49, 0.52, 8, 0.65, -6831960843110199011, 14613452, 4923177, 198434464),
    sp!("dripstone_caves", true, "C_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.50, 8, 0.65, 1106000000560557890, 18212101, 24351139, 1441033968),
    sp!("deep_dark", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.49, 8, 0.65, 1106301594718122056, -10014007, 12895952, 884940016),
    sp!("lush_caves", true, "H_EXT", SearchScope::Bounded30M, 0.00042, 0.75, 0.25, 0.245, 0.19, 0.48, 0.48, 8, 0.65, 4275338061395257496, 16258560, -12727552, 349248176),
    sp!("sulfur_caves", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.55, 2490249030581251451, 0, 0, 2990112),
    sp!("desert", true, "T_EXT", SearchScope::Bounded30M, 0.00069, 0.75, 0.25, 0.25, 0.195, 0.495, 0.615, 8, 0.65, 3525903943977271733, -24493568, -20514304, 1195188368),
    sp!("warm_ocean", true, "T_EXT", SearchScope::Bounded30M, 0.00085, 0.75, 0.25, 0.25, 0.195, 0.495, 0.58, 8, 0.65, 1106900020451295567, -28198910, -12732414, 1240020464),
    sp!("badlands", true, "T_EXT", SearchScope::Bounded30M, 0.0010, 0.75, 0.25, 0.25, 0.195, 0.495, 0.591, 8, 0.65, -6807371691819154084, -18780160, 29892608, 229534384),
    sp!("wooded_badlands", true, "T_EXT", SearchScope::Bounded30M, 0.00071, 0.75, 0.25, 0.25, 0.195, 0.495, 0.606, 8, 0.65, -5859065189057533869, 5760256, -13456128, 154212128),
    sp!("eroded_badlands", true, "T_EXT", SearchScope::Bounded30M, 0.0010, 0.75, 0.25, 0.25, 0.195, 0.495, 0.52, 12, 0.55, -2379151765394582988, 14680064, -27262976, 39179760),
    sp!("frozen_ocean", true, "T_EXT", SearchScope::Bounded30M, 0.0010, 0.75, 0.25, 0.25, 0.195, 0.495, 0.601, 8, 0.65, 3954399401030153054, 15079680, -11023360, 551400272),
    sp!("snowy_taiga", true, "T_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.25, 0.195, 0.495, 0.576, 8, 0.65, 2168752716673608861, -29454592, -5579520, 258352992),
    sp!("deep_frozen_ocean", true, "C_EXT", SearchScope::Bounded30M, 0.00057, 0.75, 0.25, 0.25, 0.195, 0.49, 0.505, 8, 0.65, -1990038037250420778, 331520, 467712, 432339344),
    sp!("snowy_plains", true, "T_EXT", SearchScope::Bounded30M, 0.0010, 0.75, 0.25, 0.25, 0.195, 0.495, 0.594, 8, 0.65, -5542680297552234182, -3756288, -13391616, 382992752),
    sp!("ice_spikes", true, "T_EXT", SearchScope::Bounded30M, 0.0010, 0.75, 0.25, 0.25, 0.195, 0.495, 0.52, 12, 0.55, 1799144711408282731, -2096032, 4194304, 11691744),
    sp!("frozen_river", true, "W_FLAT", SearchScope::Bounded30M, 0.00645, 1.0, 1.0, 0.185, 0.12, 0.365, 0.68, 8, 0.45, -5684670177856253959, 14015224, -6118832, 39636720),
    sp!("snowy_beach", true, "T_EXT", SearchScope::Bounded30M, 0.0009, 0.75, 0.25, 0.25, 0.195, 0.495, 0.52, 12, 0.55, 1555000305444969503, 0, 0, 4500592),
    sp!("swamp", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.52, 8, 0.65, 4760548615010055696, 16946526, 19577960, 292720112),
    sp!("mangrove_swamp", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.52, 8, 0.65, -8402007077083059653, 2252160, 23035648, 294445936),
    sp!("grove", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.52, 8, 0.65, -6105662660876180389, 9457920, 28871040, 145037360),
    sp!("snowy_slopes", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.50, 8, 0.60, 110531554422, -8383620, -4194491, 81562208),
    sp!("frozen_peaks", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, 8939610076126056832, -10615731, -14679899, 3341184),
    sp!("jagged_peaks", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, 8939611255737168811, 8390465, -29361757, 3445440),
    sp!("stony_peaks", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, 1661299776678877488, -7, -131, 2980192),
    sp!("stony_shore", true, "E_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.245, 0.19, 0.48, 0.52, 8, 0.65, -7738471183958013553, -24240896, 22632704, 6141200),
    sp!("ocean", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.80, 0.0, 0.0, 0.0, 6, 0.55, -5646010849589240170, 0, 0, 301788944),
    sp!("deep_ocean", true, "C_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.25, 0.195, 0.49, 0.52, 8, 0.65, 1420162338043412937, -2148352, 21376768, 497610576),
    sp!("deep_lukewarm_ocean", true, "C_EXT", SearchScope::Bounded30M, 0.00052, 0.75, 0.25, 0.25, 0.195, 0.49, 0.52, 8, 0.65, 1336312819496596390, -27286016, 5317632, 443242432),
    sp!("cold_ocean", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.80, 0.0, 0.0, 0.0, 6, 0.55, 8329419159716896189, 0, 0, 229427936),
    sp!("deep_cold_ocean", true, "C_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.25, 0.195, 0.49, 0.529, 8, 0.65, 7037921475196193225, -8273152, -1644800, 448025360),
    sp!("lukewarm_ocean", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.80, 0.0, 0.0, 0.0, 6, 0.55, 4133028398385921609, 0, 0, 258879920),
    sp!("forest", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 2.00, 0.0, 0.0, 0.0, 6, 0.55, 32147286982, 0, 0, 321845872),
    sp!("plains", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.90, 0.0, 0.0, 0.0, 6, 0.55, 1555000010980911862, 0, 0, 243344784),
    sp!("savanna", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 2.05, 0.0, 0.0, 0.0, 6, 0.55, 747764154846878371, 0, 0, 210337808),
    sp!("dark_forest", true, "H_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.245, 0.19, 0.48, 0.428, 8, 0.65, 1443200914962938322, 25977856, -8531200, 134584944),
    sp!("taiga", true, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.70, 3.15, 0.0, 0.0, 6, 0.55, -1295948118847295852, 6291456, 16777216, 104047648),
    sp!("jungle", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 2.25, 0.0, 0.0, 0.0, 6, 0.55, 33608531542, 0, 0, 24806384),
    sp!("dappled_forest", true, "H_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.245, 0.19, 0.48, 0.426, 8, 0.65, 5171326906570012254, 25179648, 27644160, 21486000),
    sp!("bamboo_jungle", true, "H_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.442, 8, 0.65, 8200212522285709309, 21256960, 5777408, 17715536),
    sp!("old_growth_pine_taiga", true, "H_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.245, 0.19, 0.48, 0.425, 8, 0.65, -4456220290325535439, -26920448, 19750400, 18503712),
    sp!("old_growth_birch_forest", true, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.70, 2.80, 0.0, 0.0, 6, 0.55, 4611072532063105962, -23068672, -27262976, 12194048),
    sp!("old_growth_spruce_taiga", true, "H_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.42, 8, 0.65, -7545785862108807712, 14944256, -4999424, 16180704),
    sp!("birch_forest", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 2.05, 0.0, 0.0, 0.0, 6, 0.55, -5587481793652431216, 0, 0, 12990368),
    sp!("flower_forest", true, "H_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.42, 8, 0.65, 7920160377877741931, -20569600, 2004992, 16346096),
    sp!("cherry_grove", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, 1106011368338148897, 9407310, 16266379, 6918944),
    sp!("sunflower_plains", true, "H_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.42, 12, 0.55, 1242940070799058505, 17218048, -2116864, 19410512),
    sp!("meadow", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, -5027207272850594695, 13540608, 9106432, 4595680),
    sp!("sparse_jungle", true, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 2.15, 0.0, 0.0, 0.0, 6, 0.55, -5400383792311938846, 0, 0, 12217856),
    sp!("savanna_plateau", true, "W_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.24, 0.185, 0.465, 0.594, 8, 0.65, 3272741243291014984, 11668224, 18355328, 3948704),
    sp!("pale_garden", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.235, 0.180, 0.455, 0.46, 12, 0.60, 1106100000634137583, 1845321, -4058394, 4309904),
    sp!("river", true, "W_FLAT", SearchScope::Bounded30M, 0.00801, 1.0, 1.0, 0.185, 0.12, 0.365, 0.672, 8, 0.45, 7762805782339016907, 10209948, -15215724, 119875280),
    sp!("windswept_savanna", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.24, 0.185, 0.465, 0.60, 8, 0.65, 5847203035635384212, 15463552, -8012416, 3680992),
    sp!("windswept_hills", true, "W_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.24, 0.185, 0.465, 0.616, 8, 0.65, 6968384447355558609, 13146752, 5483520, 2778640),
    sp!("windswept_forest", true, "W_EXT", SearchScope::Bounded30M, 0.0014, 0.75, 0.25, 0.24, 0.185, 0.465, 0.60, 8, 0.65, -9095561612516317554, -16767744, 2251136, 2860352),
    sp!("windswept_gravelly_hills", true, "W_EXT", SearchScope::Bounded30M, 0.0005, 0.75, 0.25, 0.24, 0.185, 0.465, 0.599, 8, 0.65, 2677725433030454267, -2878976, -2070016, 3121168),
    sp!("beach", true, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.70, 2.60, 0.0, 0.0, 6, 0.55, 4237122718990220574, 29359216, 9438096, 4706288),
];

pub const SNIPER_SB: &[SniperProfile] = &[
    sp!("mushroom_fields", false, "C_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.25, 0.195, 0.49, 0.52, 8, 0.55, 5977025423073031812, -23405222, 17901392, 13564976),
    sp!("dripstone_caves", false, "C_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.48, 12, 0.55, -8496815296395079884, 13789194, 22772650, 105207328),
    sp!("deep_dark", false, "E_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.511, 8, 0.55, 8081868004210071212, 12793056, 10953398, 68768624),
    sp!("lush_caves", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 12, 0.55, -6576266224443276194, 15213114, -11168570, 25157920),
    sp!("sulfur_caves", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.50, 3357098820419192750, 0, 0, 2718160),
    sp!("desert", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.58, 8, 0.55, -8125596009223775875, -22905721, 2297132, 102453408),
    sp!("warm_ocean", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.58, 8, 0.55, 1106900090181922716, 17309186, 13437954, 79948384),
    sp!("badlands", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.55, 8939618315013941613, 12581663, 12582241, 15300464),
    sp!("wooded_badlands", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.55, 10000130071698049, 23070815, -12580430, 13380528),
    sp!("eroded_badlands", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.50, 2193475714184950518, 7339347, 15728093, 4707600),
    sp!("frozen_ocean", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.55, 1555000519225347481, -12583674, -18869956, 37916688),
    sp!("snowy_taiga", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.638, 8, 0.55, 4992141922100875790, 12874656, -18749760, 26284160),
    sp!("deep_frozen_ocean", false, "C_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.25, 0.195, 0.49, 0.528, 8, 0.55, 7668920840988786259, 11168832, 668544, 24134512),
    sp!("snowy_plains", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.627, 8, 0.55, -2533279798294892914, -11741760, 5599392, 28886000),
    sp!("ice_spikes", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.50, 8608349229328993436, -14154492, -17300619, 3320224),
    sp!("frozen_river", false, "W_FLAT", SearchScope::Bounded30M, 0.0080, 1.0, 1.0, 0.185, 0.120, 0.365, 0.62, 12, 0.45, 1106000024467955203, 17754550, -5008655, 3515952),
    sp!("snowy_beach", false, "T_EXT", SearchScope::Bounded30M, 0.00022, 0.75, 0.25, 0.25, 0.195, 0.495, 0.55, 12, 0.50, 8608349223844765475, -52, 444, 586880),
    sp!("swamp", false, "E_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.48, 12, 0.55, 7587438891887824377, 12378000, -7195590, 19039072),
    sp!("mangrove_swamp", false, "E_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.49, 8, 0.55, 4760548565991097532, 28495412, 2320057, 18144128),
    sp!("grove", false, "E_EXT", SearchScope::Bounded30M, 0.00048, 0.75, 0.25, 0.245, 0.19, 0.48, 0.53, 8, 0.55, -2991070403399348624, 15843456, -11914560, 11136944),
    sp!("snowy_slopes", false, "E_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.48, 12, 0.55, 1106000000892216272, -26500860, 28490312, 5873360),
    sp!("frozen_peaks", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, 2127727933332019529, -26562340, 22782892, 1855456),
    sp!("jagged_peaks", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, 8819840837231898323, 4735955, -2738233, 1734816),
    sp!("stony_peaks", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, 822891441658866709, -17962088, 16528932, 1613872),
    sp!("stony_shore", false, "E_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.48, 12, 0.50, 2001893205564, 0, 0, 975072),
    sp!("ocean", false, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.60, 1.80, 0.0, 0.0, 6, 0.48, 672072533960, -16777219, 19922944, 27506320),
    sp!("deep_ocean", false, "C_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.25, 0.195, 0.49, 0.49, 8, 0.55, -4970476487990514462, 11211458, 3751172, 30249056),
    sp!("deep_lukewarm_ocean", false, "C_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.25, 0.195, 0.49, 0.49, 12, 0.55, 3637642218139849032, -29584182, 20537812, 28825184),
    sp!("cold_ocean", false, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.60, 1.85, 0.0, 0.0, 6, 0.48, 6767676700237589178, 11534336, 24117248, 20575264),
    sp!("deep_cold_ocean", false, "C_EXT", SearchScope::Bounded30M, 0.00046, 0.75, 0.25, 0.25, 0.195, 0.49, 0.557, 8, 0.55, 5797712854768978854, -7995168, 12838368, 22726080),
    sp!("lukewarm_ocean", false, "LATTICE", SearchScope::Bounded30M, 0.0, 0.75, 0.25, 1.60, 1.80, 0.0, 0.0, 6, 0.48, 1106020000047496297, 25101239, 982185, 17407888),
    sp!("forest", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.80, 0.0, 0.0, 0.0, 6, 0.48, 1555000007936413972, 0, 0, 22520032),
    sp!("plains", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.85, 0.0, 0.0, 0.0, 6, 0.48, 1555000046659129577, 0, 0, 14674592),
    sp!("savanna", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.35, 0.0, 0.0, 0.0, 6, 0.48, 1106600000030383280, -39, -14, 13973440),
    sp!("dark_forest", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 12, 0.55, -9012419704009516655, -14969904, 8970056, 9497584),
    sp!("taiga", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.50, 0.0, 0.0, 0.0, 6, 0.48, 1106011004343990855, 0, 0, 6636960),
    sp!("jungle", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.90, 0.0, 0.0, 0.0, 6, 0.48, 1106011011499637787, 0, 0, 4283536),
    sp!("dappled_forest", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 12, 0.55, 8608349599038340262, -21234451, -2097208, 3044000),
    sp!("bamboo_jungle", false, "H_EXT", SearchScope::Bounded30M, 0.00055, 0.75, 0.25, 0.245, 0.19, 0.48, 0.443, 8, 0.55, 1486244314744793535, -14446656, 10403520, 3490512),
    sp!("old_growth_pine_taiga", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 12, 0.55, -7411523420750512085, 21413346, -11039256, 2784464),
    sp!("old_growth_birch_forest", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.70, 0.0, 0.0, 0.0, 6, 0.48, -5426660441978290478, 0, 0, 2452288),
    sp!("old_growth_spruce_taiga", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 12, 0.55, -4948447647323179265, 13655276, 7232712, 3610928),
    sp!("birch_forest", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 0.98, 0.0, 0.0, 0.0, 6, 0.48, -8785106307318195395, 0, 0, 2330400),
    sp!("flower_forest", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 8, 0.55, 8396504641356701886, 20506262, 930964, 2555504),
    sp!("cherry_grove", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, -6099366571985140800, -20491171, -19811469, 2171488),
    sp!("sunflower_plains", false, "H_EXT", SearchScope::Bounded30M, 0.00065, 0.75, 0.25, 0.245, 0.19, 0.48, 0.44, 8, 0.55, -9039964454565415609, -25605756, -13233022, 2699824),
    sp!("meadow", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, -2634891351330138841, -18768908, 14987408, 1948704),
    sp!("sparse_jungle", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.95, 0.0, 0.0, 0.0, 6, 0.48, 3448070619311588176, 0, 0, 1945232),
    sp!("savanna_plateau", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, 1106060029826270714, 20088483, -28316848, 1671040),
    sp!("pale_garden", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.235, 0.180, 0.455, 0.48, 12, 0.55, 1106000801639871049, 13599937, -27483771, 1590112),
    sp!("river", false, "W_FLAT", SearchScope::Bounded30M, 0.0080, 1.0, 1.0, 0.185, 0.120, 0.365, 0.62, 12, 0.45, 1106000002074084972, 24989744, 8126464, 6639616),
    sp!("windswept_savanna", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.240, 0.185, 0.465, 0.52, 12, 0.55, 1106200031422663267, -20983840, -28913262, 951024),
    sp!("windswept_hills", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.24, 0.185, 0.465, 0.48, 12, 0.55, -1843681769076382424, 2825712, 17195520, 1036240),
    sp!("windswept_forest", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.240, 0.185, 0.465, 0.52, 12, 0.55, 8384238795025431541, 26610432, -8260608, 839792),
    sp!("windswept_gravelly_hills", false, "W_EXT", SearchScope::Bounded30M, 0.00090, 0.75, 0.25, 0.240, 0.185, 0.465, 0.50, 12, 0.55, -8734272496263567510, 6293248, -14684032, 827808),
    sp!("beach", false, "ORIG_EXACT", SearchScope::OriginOnlyExact, 0.0, 0.75, 0.25, 1.70, 0.0, 0.0, 0.0, 6, 0.48, -3219570869383110541, 0, 0, 546048),
];

pub fn sniper_profile(slug: &str, large: bool) -> Option<&'static SniperProfile> {
    let tbl = if large { SNIPER_LB } else { SNIPER_SB };
    tbl.iter().find(|p| p.slug == slug)
}

pub fn all_sniper_profiles(large: bool) -> &'static [SniperProfile] {
    if large { SNIPER_LB } else { SNIPER_SB }
}
