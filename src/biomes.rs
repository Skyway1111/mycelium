//! Complete Minecraft 26.3 Overworld (56 biomes) + Nether (4 biomes) catalog
//! with exact climate noise parameters, Stage-0 gate modes, and Large Biomes Spreadsheet WR targets.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::mc_verify::{DIM_NETHER, DIM_OVERWORLD};
use crate::noise::{OctaveSpec, INPUT_FACTOR_B};
use crate::rng::{
    ForkHash, HASH_CONTINENTALNESS, HASH_CONTINENTALNESS_LARGE, HASH_EROSION, HASH_EROSION_LARGE,
    HASH_OCTAVE, HASH_RIDGE, HASH_TEMPERATURE, HASH_TEMPERATURE_LARGE, HASH_VEGETATION,
    HASH_VEGETATION_LARGE,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    Continentalness,
    Temperature,
    Humidity,
    Erosion,
    Weirdness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateMode {
    /// Maximize amplitude (`yo ≈ 0.5`) and seek deep negative basins (`v < half_hi`).
    ExtremeLow,
    /// Maximize amplitude (`yo ≈ 0.5`) and seek tall positive plateaus (`v > half_lo`).
    ExtremeHigh,
    /// Minimize amplitude (`yo ≈ 0.0` or `1.0`) and seek flat in-band plateaus (`half_lo <= v <= half_hi`).
    MidBandFlat,
}

impl NoiseKind {
    pub fn short_name(self) -> &'static str {
        match self {
            NoiseKind::Continentalness => "C",
            NoiseKind::Temperature => "T",
            NoiseKind::Humidity => "H",
            NoiseKind::Erosion => "E",
            NoiseKind::Weirdness => "W",
        }
    }

    pub fn fork_hash(self, large: bool) -> ForkHash {
        match (self, large) {
            (NoiseKind::Continentalness, false) => HASH_CONTINENTALNESS,
            (NoiseKind::Continentalness, true) => HASH_CONTINENTALNESS_LARGE,
            (NoiseKind::Temperature, false) => HASH_TEMPERATURE,
            (NoiseKind::Temperature, true) => HASH_TEMPERATURE_LARGE,
            (NoiseKind::Humidity, false) => HASH_VEGETATION,
            (NoiseKind::Humidity, true) => HASH_VEGETATION_LARGE,
            (NoiseKind::Erosion, false) => HASH_EROSION,
            (NoiseKind::Erosion, true) => HASH_EROSION_LARGE,
            (NoiseKind::Weirdness, _) => HASH_RIDGE,
        }
    }

    pub fn first_octave(self, large: bool) -> i32 {
        match (self, large) {
            (NoiseKind::Continentalness, false) => -9,
            (NoiseKind::Continentalness, true) => -11,
            (NoiseKind::Temperature, false) => -10,
            (NoiseKind::Temperature, true) => -12,
            (NoiseKind::Humidity, false) => -8,
            (NoiseKind::Humidity, true) => -10,
            (NoiseKind::Erosion, false) => -9,
            (NoiseKind::Erosion, true) => -11,
            (NoiseKind::Weirdness, _) => -7,
        }
    }

    /// Cell width of Octave 0 in 1:4 biome units (`2^(-first_octave)`).
    pub fn cell_quarts(self, large: bool) -> f64 {
        (1u64 << (-self.first_octave(large)) as u32) as f64
    }

    /// Returns `(octave_offset_0, octave_offset_1, octave_offset_2, w0, w1, w2)` for Stage-0 L2 gate.
    /// `w2 == 0.0` means only 2 active octaves exist on this noise (Temperature / Humidity).
    pub fn stage0_layout(self) -> ([usize; 3], [f32; 3]) {
        match self {
            NoiseKind::Continentalness => ([0, 1, 2], [0.35, 0.11, 0.04]),
            NoiseKind::Temperature => ([0, 2, 2], [0.42, 0.08, 0.0]),
            NoiseKind::Humidity => ([0, 1, 1], [0.36, 0.14, 0.0]),
            NoiseKind::Erosion => ([0, 1, 3], [0.36, 0.12, 0.02]),
            NoiseKind::Weirdness => ([0, 1, 2], [0.24, 0.22, 0.04]),
        }
    }

    /// Returns all active octaves `(offset_from_first, amplitude)` up to 5 octaves for CPU Stage-2/3.
    pub fn active_octaves(self) -> &'static [(usize, f64)] {
        match self {
            NoiseKind::Continentalness => &[(0, 1.0), (1, 1.0), (2, 2.0), (3, 2.0), (4, 2.0)],
            NoiseKind::Temperature => &[(0, 1.5), (2, 1.0)],
            NoiseKind::Humidity => &[(0, 1.0), (1, 1.0)],
            NoiseKind::Erosion => &[(0, 1.0), (1, 1.0), (3, 1.0), (4, 1.0)],
            NoiseKind::Weirdness => &[(0, 1.0), (1, 2.0), (2, 1.0)],
        }
    }

    /// Exact DoublePerlinNoise base value factor (`2^(n-1)/(2^n - 1) * root_value_factor`).
    pub fn base_value_factor(self) -> f64 {
        match self {
            NoiseKind::Continentalness => (256.0 / 511.0) * 1.5,
            NoiseKind::Temperature => (32.0 / 63.0) * 1.25,
            NoiseKind::Humidity => (32.0 / 63.0) * (10.0 / 9.0),
            NoiseKind::Erosion => (16.0 / 31.0) * (25.0 / 18.0),
            NoiseKind::Weirdness => (32.0 / 63.0) * 1.25,
        }
    }

    /// Builds exact `OctaveSpec` list for all active octaves (A side or B side).
    pub fn build_specs(self, large: bool, is_b: bool) -> Vec<OctaveSpec> {
        let first = self.first_octave(large);
        let base_vf = self.base_value_factor();
        let mult = if is_b { INPUT_FACTOR_B } else { 1.0 };
        self.active_octaves()
            .iter()
            .map(|&(off, amp)| {
                let oct = first + off as i32;
                let hash = HASH_OCTAVE[(oct + 12) as usize];
                let input_factor = 2.0f64.powi(oct) * mult;
                let value_factor = base_vf * 2.0f64.powi(-(off as i32)) * amp;
                OctaveSpec {
                    hash,
                    input_factor,
                    value_factor,
                }
            })
            .collect()
    }

    /// Step in Octave-B cells per `0.25`-Octave-0 grid sample for GPU `filter_a01_multi`.
    pub fn gpu_oct1_step(self) -> f32 {
        let off1 = self.active_octaves()[1].0;
        0.25f32 * (1u32 << off1) as f32
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BiomeSpec {
    pub slug: &'static str,
    pub name: &'static str,
    pub id: i32,
    pub dim: i32,
    pub sample_y: i32,
    pub primary: NoiseKind,
    pub mode: GateMode,
    /// Target half-field (A-only or B-only) interval `[half_lo, half_hi]` for `filter_a01` / Stage 2.
    pub half_lo: f32,
    pub half_hi: f32,
    /// Full-world SB WR (max of Overworld + AI Assisted sheet, in blocks²).
    pub wr_sb: u64,
    /// Origin (0,0) SB WR (max of Overworld@0,0 + AI@0,0 sheet, in blocks²).
    pub wr_sb_00: u64,
    /// Full-world LB WR (in blocks²).
    pub wr_lb: u64,
    /// Origin (0,0) LB WR (in blocks²).
    pub wr_lb_00: u64,
}

const WR_SLOTS: usize = 64 * 4;
static WR_OVERRIDES: [AtomicU64; WR_SLOTS] = [const { AtomicU64::new(0) }; WR_SLOTS];

#[inline]
fn wr_bucket(large: bool, at_origin: bool) -> usize {
    (large as usize) * 2 + (at_origin as usize)
}

#[inline]
fn biome_slot_index(spec: &BiomeSpec) -> Option<usize> {
    let base = ALL_BIOMES.as_ptr() as usize;
    let ptr = spec as *const BiomeSpec as usize;
    let stride = std::mem::size_of::<BiomeSpec>();
    if ptr >= base && ptr < base + ALL_BIOMES.len() * stride && (ptr - base) % stride == 0 {
        return Some((ptr - base) / stride);
    }
    ALL_BIOMES.iter().position(|b| b.id == spec.id)
}

pub fn set_wr_override(slug: &str, large: bool, at_origin: bool, area: u64) -> bool {
    let Some(idx) = ALL_BIOMES.iter().position(|b| b.slug == slug) else {
        return false;
    };
    if idx >= 64 {
        return false;
    }
    WR_OVERRIDES[idx * 4 + wr_bucket(large, at_origin)].store(area, Ordering::Relaxed);
    true
}

pub fn clear_wr_overrides() {
    for slot in &WR_OVERRIDES {
        slot.store(0, Ordering::Relaxed);
    }
}

#[allow(dead_code)]
pub fn wr_override_count() -> usize {
    WR_OVERRIDES
        .iter()
        .filter(|s| s.load(Ordering::Relaxed) > 0)
        .count()
}

pub fn dump_wr_overrides() -> Vec<(&'static str, bool, bool, u64)> {
    let mut out = Vec::new();
    for (idx, b) in ALL_BIOMES.iter().enumerate() {
        if idx >= 64 {
            break;
        }
        for large in [false, true] {
            for origin in [false, true] {
                let v = WR_OVERRIDES[idx * 4 + wr_bucket(large, origin)].load(Ordering::Relaxed);
                if v > 0 {
                    out.push((b.slug, large, origin, v));
                }
            }
        }
    }
    out
}

impl BiomeSpec {
    #[allow(dead_code)]
    pub fn is_underground(&self) -> bool {
        self.dim == DIM_OVERWORLD && self.sample_y < 256
    }

    pub fn record_y(&self, large: bool, origin: bool) -> i32 {
        match (self.id, large, origin) {
            (175, true, _) => -4,
            (175, false, true) => -16,
            (187, true, _) => -4,
            _ => self.sample_y,
        }
    }

    pub fn river(&self) -> bool {
        matches!(self.id, 7 | 11)
    }

    pub fn wr_default(&self, large: bool, at_origin: bool) -> u64 {
        match (large, at_origin) {
            (false, false) => self.wr_sb,
            (false, true) => self.wr_sb_00,
            (true, false) => self.wr_lb,
            (true, true) => self.wr_lb_00,
        }
    }

    fn wr_raw(&self, large: bool, at_origin: bool) -> u64 {
        if let Some(idx) = biome_slot_index(self) {
            if idx < 64 {
                let ov = WR_OVERRIDES[idx * 4 + wr_bucket(large, at_origin)].load(Ordering::Relaxed);
                if ov > 0 {
                    return ov;
                }
            }
        }
        self.wr_default(large, at_origin)
    }

    /// Effective WR target. Since `(0, 0)` is inside `±30M`, Overall ("Anywhere") is always
    /// at least as large as the `(0, 0)` record — preventing false WR alerts when a spreadsheet's
    /// `(0, 0)` tab is ahead of its Overall tab.
    pub fn wr_target(&self, large: bool, at_origin: bool) -> u64 {
        let v = self.wr_raw(large, at_origin);
        if !at_origin {
            v.max(self.wr_raw(large, true))
        } else {
            v
        }
    }

    pub fn mode_short(&self) -> &'static str {
        match self.mode {
            GateMode::ExtremeLow => "LOW",
            GateMode::ExtremeHigh => "HIGH",
            GateMode::MidBandFlat => "FLAT",
        }
    }
}

use GateMode::{ExtremeHigh as HI, ExtremeLow as LO, MidBandFlat as FL};
use NoiseKind::{
    Continentalness as C, Erosion as E, Humidity as H, Temperature as T, Weirdness as W,
};

macro_rules! ow {
    ($slug:expr, $name:expr, $id:expr, $y:expr, $n:expr, $m:expr, $lo:expr, $hi:expr, $sb:expr, $sb0:expr, $lb:expr, $lb0:expr) => {
        BiomeSpec {
            slug: $slug,
            name: $name,
            id: $id,
            dim: DIM_OVERWORLD,
            sample_y: $y,
            primary: $n,
            mode: $m,
            half_lo: $lo,
            half_hi: $hi,
            wr_sb: $sb,
            wr_sb_00: $sb0,
            wr_lb: $lb,
            wr_lb_00: $lb0,
        }
    };
}

macro_rules! neth {
    ($slug:expr, $name:expr, $id:expr, $n:expr, $m:expr, $lo:expr, $hi:expr, $wr:expr) => {
        BiomeSpec {
            slug: $slug,
            name: $name,
            id: $id,
            dim: DIM_NETHER,
            sample_y: 64,
            primary: $n,
            mode: $m,
            half_lo: $lo,
            half_hi: $hi,
            wr_sb: $wr,
            wr_sb_00: $wr,
            wr_lb: $wr,
            wr_lb_00: $wr,
        }
    };
}

/// Complete registry of all 56 Minecraft 26.3 Overworld biomes + 4 Nether biomes
/// with exact WR benchmarks from the Minecraft Large Biomes Spreadsheet.
pub const ALL_BIOMES: &[BiomeSpec] = &[
    // --- Pure 1-Noise Tail & Giant Cave Biomes (true physical half-thresholds for Plateau Volume!) ---
    ow!("mushroom_fields",         "Mushroom Fields",         14,  256, C, LO, -9.0,  -0.55,     13_564_976,   7_447_296,   198_434_464,    90_659_632),
    ow!("dripstone_caves",         "Dripstone Caves",        174,    0, C, HI,  0.26,  9.0,   105_207_328,  72_284_336, 1_441_033_968, 1_002_453_232),
    ow!("deep_dark",               "Deep Dark",              183,  -64, E, LO, -9.0,  -0.22,     68_768_624,  54_694_912,   884_940_016,   520_025_392),
    ow!("lush_caves",              "Lush Caves",             175,  -12, H, HI,  0.20,  9.0,      25_157_920,  23_369_888,   354_524_912,   205_141_232),
    ow!("sulfur_caves",            "Sulfur Caves",           187,    0, W, LO, -9.0,  -0.45,      2_718_160,   2_718_160,     2_894_688,     2_990_112),

    // --- Extreme Hot Temperature Biomes (T > 0.55 => physical half-threshold +0.30) ---
    ow!("desert",                  "Desert",                   2,  256, T, HI,  0.30,  9.0,   102_453_408,  75_809_808, 1_195_188_368, 1_034_833_888),
    ow!("warm_ocean",              "Warm Ocean",              44,  256, T, HI,  0.30,  9.0,      79_948_384,  67_285_168, 1_240_020_464, 1_048_030_592),
    ow!("badlands",                "Badlands",                37,  256, T, HI,  0.30,  9.0,      15_300_464,  15_199_824,   229_534_384,   159_514_352),
    ow!("wooded_badlands",         "Wooded Badlands",         38,  256, T, HI,  0.30,  9.0,      13_380_528,  10_907_104,   154_212_128,   150_747_856),
    ow!("eroded_badlands",         "Eroded Badlands",        165,  256, T, HI,  0.30,  9.0,         4_707_600,   4_163_712,    39_179_760,    37_537_840),

    // --- Extreme Cold Temperature Biomes (T < -0.45 => physical half-threshold -0.26) ---
    ow!("frozen_ocean",            "Frozen Ocean",            10,  256, T, LO, -9.0,  -0.26,     37_916_688,  30_232_384,   551_400_272,   432_818_832),
    ow!("snowy_taiga",             "Snowy Taiga",             30,  256, T, LO, -9.0,  -0.26,     26_284_160,  23_728_800,   258_352_992,   220_970_176),
    ow!("deep_frozen_ocean",       "Deep Frozen Ocean",       50,  256, C, LO, -9.0,  -0.25,     26_729_280,  26_729_280,   432_339_344,   269_144_608),
    ow!("snowy_plains",            "Snowy Plains",            12,  256, T, LO, -9.0,  -0.26,     28_886_000,  26_482_432,   382_992_752,   277_323_280),
    ow!("ice_spikes",              "Ice Spikes",             140,  256, T, LO, -9.0,  -0.26,        3_320_224,   2_603_824,    16_642_832,    16_642_832),
    ow!("frozen_river",            "Frozen River",            11,  256, T, LO, -9.0,  -0.26,        3_515_952,   2_589_152,    39_636_720,    18_200_416),
    ow!("snowy_beach",             "Snowy Beach",             26,  256, T, LO, -9.0,  -0.26,              586_880,     574_128,     4_500_592,     4_500_592),

    // --- Extreme Erosion Biomes (Swamps E > 0.55 => +0.28; Mountains/Peaks E < -0.375 => -0.22) ---
    ow!("swamp",                   "Swamp",                    6,  256, E, HI,  0.28,  9.0,      19_039_072,  11_936_032,   292_720_112,   150_096_832),
    ow!("mangrove_swamp",          "Mangrove Swamp",         184,  256, E, HI,  0.28,  9.0,      18_144_128,  10_409_120,   294_445_936,   145_136_912),
    ow!("grove",                   "Grove",                  178,  256, E, LO, -9.0,  -0.22,     11_136_944,   9_678_096,   145_037_360,   123_472_928),
    ow!("snowy_slopes",            "Snowy Slopes",           179,  256, E, LO, -9.0,  -0.22,        5_873_360,   4_971_408,    81_562_208,    75_495_792),
    ow!("frozen_peaks",            "Frozen Peaks",           181,  256, W, HI,  0.25,  9.0,        1_855_456,   1_619_984,     3_341_184,     2_847_056),
    ow!("jagged_peaks",            "Jagged Peaks",           180,  256, W, LO, -9.0,  -0.25,        1_734_816,   1_553_840,     3_445_440,     2_759_712),
    ow!("stony_peaks",             "Stony Peaks",            182,  256, W, HI,  0.25,  9.0,        1_613_872,   1_365_936,     2_980_192,     2_414_256),
    ow!("stony_shore",             "Stony Shore",             25,  256, E, LO, -9.0,  -0.18,              975_072,     975_072,     6_141_200,     5_150_864),

    // --- Mid-Band & Deep Oceans (Deep Oceans are C < -0.45 => C LOW at physical half-threshold -0.25!) ---
    ow!("ocean",                   "Ocean",                    0,  256, T, FL, -0.10,  0.12,     27_506_320,  33_461_344,   301_788_944,   301_788_944),
    ow!("deep_ocean",              "Deep Ocean",              24,  256, C, LO, -9.0,  -0.25,     30_249_056,  27_393_904,   497_610_576,   351_651_472),
    ow!("deep_lukewarm_ocean",     "Deep Lukewarm Ocean",     48,  256, C, LO, -9.0,  -0.25,     28_825_184,  23_080_144,   443_242_432,   299_187_008),
    ow!("cold_ocean",              "Cold Ocean",              46,  256, T, FL, -0.25, -0.05,     20_575_264,  20_614_112,   229_427_936,   229_427_936),
    ow!("deep_cold_ocean",         "Deep Cold Ocean",         49,  256, C, LO, -9.0,  -0.25,     22_726_080,  18_604_272,   448_025_360,   241_406_256),
    ow!("lukewarm_ocean",          "Lukewarm Ocean",          45,  256, T, FL,  0.08,  0.30,     17_407_888,  23_862_816,   258_879_920,   258_879_920),

    // --- Mid-Band Surface Land Biomes ---
    ow!("forest",                  "Forest",                   4,  256, T, FL, -0.16,  0.18,     22_520_032,  27_445_152,   321_845_872,   321_845_872),
    ow!("plains",                  "Plains",                   1,  256, T, FL, -0.16,  0.18,     17_739_488,  18_194_352,   243_344_784,   243_344_784),
    ow!("savanna",                 "Savanna",                 35,  256, T, FL,  0.08,  0.30,     13_973_440,  17_107_120,   210_337_808,   210_337_808),
    ow!("dark_forest",             "Dark Forest",             29,  256, H, HI,  0.18,  9.0,         9_497_584,   6_919_408,   134_584_944,   104_260_496),
    ow!("taiga",                   "Taiga",                    5,  256, T, FL, -0.28, -0.06,        6_636_960,   8_006_096,   104_047_648,   102_795_264),
    ow!("jungle",                  "Jungle",                  21,  256, T, FL,  0.08,  0.30,        4_283_536,   4_906_160,    24_806_384,    24_806_384),
    ow!("dappled_forest",          "Dappled Forest",         188,  256, H, LO, -9.0,  -0.18,        3_044_000,   2_662_032,    21_486_000,    14_697_488),
    ow!("bamboo_jungle",           "Bamboo Jungle",          168,  256, H, HI,  0.18,  9.0,         3_490_512,   2_637_456,    17_715_536,    13_256_304),
    ow!("old_growth_pine_taiga",   "Old Growth Pine Taiga",   32,  256, H, HI,  0.18,  9.0,         2_784_464,   2_779_584,    18_503_712,    12_693_184),
    ow!("old_growth_birch_forest", "Old Growth Birch Forest",155,  256, T, FL, -0.10,  0.12,        2_452_288,   2_452_288,    12_677_360,    12_677_360),
    ow!("old_growth_spruce_taiga", "Old Growth Spruce Taiga",160,  256, H, HI,  0.18,  9.0,         3_610_928,   2_550_000,    16_180_704,    10_837_056),
    ow!("birch_forest",            "Birch Forest",            27,  256, T, FL, -0.10,  0.12,        2_330_400,   2_330_400,    13_885_616,    13_885_616),
    ow!("flower_forest",           "Flower Forest",          132,  256, H, LO, -9.0,  -0.18,        2_555_504,   2_289_232,    16_346_096,    11_698_608),
    ow!("cherry_grove",            "Cherry Grove",           185,  256, W, HI,  0.15,  9.0,        2_171_488,   1_322_016,     6_918_944,     2_453_712),
    ow!("sunflower_plains",        "Sunflower Plains",       129,  256, H, LO, -9.0,  -0.18,        2_699_824,   2_478_816,    19_410_512,    11_634_384),
    ow!("meadow",                  "Meadow",                 177,  256, W, HI,  0.15,  9.0,        1_948_704,   1_770_832,     4_595_680,     3_052_608),
    ow!("sparse_jungle",           "Sparse Jungle",           23,  256, T, FL,  0.08,  0.30,        1_945_232,   2_112_080,    12_217_856,    12_217_856),
    ow!("savanna_plateau",         "Savanna Plateau",         36,  256, W, HI,  0.15,  9.0,        1_671_040,   1_126_816,     3_948_704,     2_733_136),
    ow!("pale_garden",             "Pale Garden",            186,  256, W, HI,  0.15,  9.0,        1_590_112,     901_328,     4_309_904,     2_129_568),
    ow!("river",                   "River",                    7,  256, W, FL, -0.05,  0.05,        6_639_616,   4_627_984,   119_875_280,    20_917_920),
    ow!("windswept_savanna",       "Windswept Savanna",      163,  256, W, HI,  0.15,  9.0,              951_024,     662_896,     3_680_992,     3_301_728),
    ow!("windswept_hills",         "Windswept Hills",          3,  256, W, HI,  0.15,  9.0,          1_036_240,     883_008,     2_778_640,     1_880_864),
    ow!("windswept_forest",        "Windswept Forest",        34,  256, W, HI,  0.15,  9.0,              839_792,     801_152,     2_860_352,     2_002_384),
    ow!("windswept_gravelly_hills","Windswept Gravelly Hills",131, 256, W, HI,  0.15,  9.0,              827_808,     771_248,     3_121_168,     2_024_192),
    ow!("beach",                   "Beach",                   16,  256, C, FL, -0.12, -0.04,              546_048,     683_408,     4_706_288,     3_418_160),

    // --- Nether Biomes (4 non-infinite biomes) ---
    neth!("crimson_forest",        "Crimson Forest",         171, T, HI,  0.60,  9.0, 16_417_360),
    neth!("soul_sand_valley",      "Soul Sand Valley",       170, T, LO, -9.0, -0.60,  8_458_704),
    neth!("basalt_deltas",         "Basalt Deltas",          173, T, LO, -9.0, -0.60,  7_834_384),
    neth!("warped_forest",         "Warped Forest",          172, H, HI,  0.40,  9.0,  3_272_576),
];

pub fn find_biome(query: &str) -> Option<&'static BiomeSpec> {
    let q = query.trim().to_ascii_lowercase().replace('-', "_").replace(' ', "_");
    let alias = match q.as_str() {
        "mushroom" | "mooshroom" | "mush" => "mushroom_fields",
        "dripstone" | "drip" => "dripstone_caves",
        "lush" => "lush_caves",
        "deepdark" | "dd" => "deep_dark",
        "sulfur" => "sulfur_caves",
        "dappled" => "dappled_forest",
        "pale" => "pale_garden",
        "crimson" => "crimson_forest",
        "warped" => "warped_forest",
        "soulsand" | "soul_sand" => "soul_sand_valley",
        "basalt" => "basalt_deltas",
        "mangrove" => "mangrove_swamp",
        "cherry" => "cherry_grove",
        other => other,
    };
    ALL_BIOMES.iter().find(|b| b.slug == alias)
}

pub fn find_biome_by_id(id: i32) -> Option<&'static BiomeSpec> {
    ALL_BIOMES.iter().find(|b| b.id == id)
}

pub fn print_biome_catalog() {
    println!(
        "{:<25} {:>4} {:>4} {:>5} {:>4} {:>11} {:>11} {:>12} {:>12}",
        "BIOME SLUG", "ID", "Y", "NOISE", "MODE", "SB WR", "SB@0,0 WR", "LB WR", "LB@0,0 WR"
    );
    println!("{}", "-".repeat(98));
    for b in ALL_BIOMES {
        let fmt = |v: u64| {
            if v >= 1_000_000_000 {
                format!("{:.3}B", v as f64 / 1e9)
            } else if v >= 1_000_000 {
                format!("{:.2}m", v as f64 / 1e6)
            } else {
                format!("{:.1}k", v as f64 / 1e3)
            }
        };
        println!(
            "{:<25} {:>4} {:>4} {:>5} {:>4} {:>11} {:>11} {:>12} {:>12}",
            b.slug,
            b.id,
            b.sample_y,
            b.primary.short_name(),
            b.mode_short(),
            fmt(b.wr_target(false, false)),
            fmt(b.wr_target(false, true)),
            fmt(b.wr_target(true, false)),
            fmt(b.wr_target(true, true)),
        );
    }
}
