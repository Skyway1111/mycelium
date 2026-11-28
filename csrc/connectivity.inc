// Coarse eight-neighbour components rank proposals. The final flood always uses four neighbours.
#define MAP_SIDE 81
#define MAP_CELLS (MAP_SIDE * MAP_SIDE)

typedef struct {
    uint8_t state[MAP_CELLS]; // 0 unknown, 1 blocked, 2 bridge, 3 real
    int16_t weird[MAP_CELLS];
    uint8_t river_land[MAP_CELLS];
    uint8_t seen[MAP_CELLS];
    uint16_t queue[MAP_CELLS];
} ComponentMap;

static _Thread_local Generator site_generator;
static _Thread_local uint64_t site_seed;
static _Thread_local int site_large, site_dim, site_valid;

static Generator *generator_at(uint64_t seed, int large, int dim) {
    if (!site_valid || seed != site_seed || large != site_large || dim != site_dim) {
        setupGenerator(&site_generator, MC_26_3, large ? LARGE_BIOMES : 0);
        applySeed(&site_generator, dim, seed);
        site_seed = seed;
        site_large = large;
        site_dim = dim;
        site_valid = 1;
    }
    return &site_generator;
}

static int site_class(ComponentMap *m, int i, const Generator *g, int dim, int target, int sx,
                      int sz, int qy, int step) {
    if (m->state[i])
        return m->state[i];
    int qx = sx + (i % MAP_SIDE - MAP_SIDE / 2) * step;
    int qz = sz + (i / MAP_SIDE - MAP_SIDE / 2) * step;
    int b, bridge = 0;
    if (dim == DIM_NETHER) {
        b = getNetherBiome(&g->nn, qx, qy, qz, NULL);
    } else {
        int64_t np[6];
        sampleBiomeNoise(&g->bn, np, qx, qy, qz, NULL, SAMPLE_NO_BIOME);
        b = lut_biome_263(np);
        if (target == river || target == frozen_river) {
            m->weird[i] = (int16_t)np[5];
            np[5] = 0;
            m->river_land[i] = (lut_biome_263(np) == target);
        } else if (BRIDGE[target] && b != target && llabs(np[5]) <= 500 &&
                   (b == river || b == frozen_river ||
                    (target == grove && (b == snowy_taiga || b == taiga)) ||
                    (target == snowy_slopes && (b == snowy_tundra || b == ice_spikes)))) {
            np[5] = np[5] >= 0 ? 501 : -501;
            bridge = lut_biome_263(np) == target;
        }
    }
    return m->state[i] = b == target ? 3 : bridge ? 2 : 1;
}

int mc_site_biome(uint64_t seed, int large, int dim, int x, int y, int z) {
    mc_init_lut();
    return sample_q(generator_at(seed, large, dim), dim, x >> 2, y >> 2, z >> 2);
}

// A river can pass between two sampled corners. A sign change in weirdness identifies
// an intervening zero contour. Count only sampled river cells toward its estimated area.
uint64_t mc_component_score(uint64_t seed, int large, int dim, int target, int y, int x, int z,
                            int step, int radius, int spacing, int *best_x, int *best_z) {
    mc_init_lut();
    Generator *g = generator_at(seed, large, dim);
    ComponentMap m;
    memset(m.state, 0, sizeof(m.state));
    memset(m.seen, 0, sizeof(m.seen));
    int sx = x >> 2, sz = z >> 2, qy = y >> 2, best = 0;
    *best_x = x;
    *best_z = z;
    int probes = (2 * radius + 1) * (2 * radius + 1);
    for (int k = 0; k < probes; k++) {
        // Start at the supplied coordinate so its component keeps the original anchor.
        int offset = (k + probes / 2) % probes;
        int dx = offset % (2 * radius + 1) - radius, dz = offset / (2 * radius + 1) - radius;
        int start = MAP_CELLS / 2 + (dz * MAP_SIDE + dx) * spacing;
        if (m.seen[start] || site_class(&m, start, g, dim, target, sx, sz, qy, step) != 3)
            continue;
        int head = 0, tail = 1, count = 0;
        m.queue[0] = start;
        m.seen[start] = 1;
        while (head < tail) {
            int i = m.queue[head++];
            count += m.state[i] == 3;
            int ix = i % MAP_SIDE, iz = i / MAP_SIDE;
            for (int rz = -1; rz <= 1; rz++)
                for (int rx = -1; rx <= 1; rx++) {
                    if ((unsigned)(ix + rx) >= MAP_SIDE || (unsigned)(iz + rz) >= MAP_SIDE)
                        continue;
                    int j = i + rz * MAP_SIDE + rx;
                    if (m.seen[j])
                        continue;
                    int state = site_class(&m, j, g, dim, target, sx, sz, qy, step);
                    if (state < 2 &&
                        !((target == river || target == frozen_river) && m.river_land[i] &&
                          m.river_land[j] && ((m.weird[i] < 0) != (m.weird[j] < 0))))
                        continue;
                    m.seen[j] = 1;
                    m.queue[tail++] = j;
                }
        }
        if (count > best) {
            best = count;
            *best_x = 4 * (sx + dx * spacing * step);
            *best_z = 4 * (sz + dz * spacing * step);
        }
    }
    return (uint64_t)best * step * step * 16;
}
