#define main wave5_cli
#include "../deco_w5_world_record_diamonds/score.cpp"
#undef main

struct FloorGrid : Grid {
    int ox, oz;
    U floorA, floorB;
    bool withFloor;
    void setFloor(U w, int cx, int cz) {
        Raw world(w), floor(0);
        floor.a = world.next() ^ 0xbbf7928b7bf1d285ULL;
        floor.b = world.next() ^ 0xc4dc7cf90e1b3b94ULL;
        floorA = floor.next();
        floorB = floor.next();
        ox = cx * 16;
        oz = cz * 16;
    }
    bool bedrock(Pos p) const {
        if (p.y >= -59) return false;
        U q = U(int32_t(uint32_t(ox + p.x) * 3129871u)) ^ (U(oz + p.z) * 116129781ULL) ^ U(p.y);
        U hash = U(int64_t(q * q * 42317861 + q * 11) >> 16);
        U a = floorA ^ hash;
        U bits = (Raw::rot(a + floorB, 17) + a) >> 40;
        return bits * 5 < U(-59 - p.y) * (1 << 24);
    }
    std::pair<bool, bool> substrate(Pos p) {
        return {!value[key(p)] && (!withFloor || !bedrock(p)), false};
    }
};

static thread_local FloorGrid grid;
static std::vector<int> core;
static U targetD0 = 0;

struct Peaks { int faces = 0, all = 0, mixed = 0; };

template<bool faceOnly>
static void measureCore(FloorGrid& env, Peaks& peaks) {
    static const auto moves = []() {
        std::vector<int> offsets;
        for (int x = -1; x <= 1; x++)
            for (int y = -1; y <= 1; y++)
                for (int z = -1; z <= 1; z++) {
                    int n = abs(x) + abs(y) + abs(z);
                    if (n && (!faceOnly || n == 1)) offsets.push_back(x + y * plane + z * side);
                }
        return offsets;
    }();
    auto visit = [&](bool pure) {
        for (int k : core) {
            auto allowed = [&](int v) { return v && v != 255 && (!pure || v % 8 != 1); };
            if (env.seen[k] || !allowed(env.value[k])) continue;
            env.queue.clear();
            env.queue.push_back(k);
            env.seen[k] = 1;
            bool fossil = false, central = false;
            for (size_t j = 0; j < env.queue.size(); j++) {
                int i = env.queue[j], v = env.value[i];
                fossil |= v % 8 == 1;
                central |= v < 8 && v != 1;
                for (int step : moves) {
                    int q = i + step;
                    if (!env.seen[q] && allowed(env.value[q])) {
                        env.seen[q] = 1;
                        env.queue.push_back(q);
                    }
                }
            }
            if (!central) continue;
            if (pure) {
                int& v = faceOnly ? peaks.faces : peaks.all;
                v = std::max(v, int(env.queue.size()));
            } else if (fossil) {
                peaks.mixed = std::max(peaks.mixed, int(env.queue.size()));
            }
        }
        for (int i : env.points) env.seen[i] = 0;
    };
    visit(true);
    if constexpr (!faceOnly)
        if (std::any_of(env.points.begin(), env.points.end(), [&](int k) { return env.value[k] % 8 == 1; }))
            visit(false);
}

struct Row { int64_t world; int cx, cz; unsigned track; };

static std::string evaluate(Row h) {
    constexpr int dx[] = {0, -1, 0, -1, 1, 0, 1, -1, 1};
    constexpr int dz[] = {0, 0, -1, -1, 0, 1, -1, 1, 1};
    Raw r(h.world);
    U a = r.odd(), b = r.odd(), d[9];
    bool fossilOK[9]{};
    for (int c = 0; c < 9; c++) {
        d[c] = U(h.world) ^ (16 * (a * U(h.cx + dx[c]) + b * U(h.cz + dz[c])));
        Raw f(d[c] + salt(1));
        if (gate(f, 1)) {
            auto p = position(f, 1);
            fossilOK[c] = fossil_biome(h.world, 16 * (h.cx + dx[c]) + p.x, p.y, 16 * (h.cz + dz[c]) + p.z);
        }
    }
    if (d[0] != targetD0) abort();
    auto& env = grid;
    env.setFloor(h.world, h.cx, h.cz);
    auto place = [&](int c, int id) {
        if (id == 1 && !fossilOK[c]) return;
        env.writer = c;
        Raw rng(d[c] + salt(id));
        simulate(env, rng, id, dx[c] * 16, dz[c] * 16);
    };
    Peaks solid, rock;
    for (int pass = 0; pass < 3; pass++) {
        env.reset();
        env.withFloor = pass != 0;
        if (pass < 2)
            for (int id : {1, 18, 19, 20, 21})
                for (int c = 0; c < 9; c++) place(c, id);
        else
            for (int c : {3, 1, 7, 2, 0, 5, 6, 4, 8})
                for (int id : {1, 18, 19, 20, 21}) place(c, id);
        Peaks& p = pass ? rock : solid;
        measureCore<true>(env, p);
        measureCore<false>(env, p);
    }
    char line[220];
    snprintf(line, sizeof(line), "%ld\t%d\t%d\t%u\t%d\t%d\t%d\t%d\t%d\t%d\n",
             h.world, h.cx, h.cz, h.track,
             solid.faces, solid.all, solid.mixed, rock.faces, rock.all, rock.mixed);
    return line;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: corner_score TARGET_D0 [minFace=70]\n");
        return 2;
    }
    targetD0 = strtoull(argv[1], nullptr, 0);
    int minFace = argc >= 3 ? atoi(argv[2]) : 70;
    loadShapes();
    for (int id : {18, 19, 20, 21}) {
        Raw rng(targetD0 + salt(id));
        simulate(grid, rng, id, 0, 0);
    }
    core = grid.points;
    grid.reset();
    printf("world\tcx\tcz\ttrack\tsolid6\tsolid26\tsolidMixed\trock6\trock26\trockMixed\n");
    std::vector<Row> rows;
    Row h{};
    while (scanf("%ld%d%d%u", &h.world, &h.cx, &h.cz, &h.track) == 4) rows.push_back(h);
    std::vector<std::string> out(rows.size());
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t i = 0; i < rows.size(); i++) {
        std::string s = evaluate(rows[i]);
        int r6 = 0, r26 = 0, rm = 0, s6 = 0, s26 = 0, sm = 0;
        int64_t w; int cx, cz; unsigned tr;
        if (sscanf(s.c_str(), "%ld%d%d%u%d%d%d%d%d%d", &w, &cx, &cz, &tr, &s6, &s26, &sm, &r6, &r26, &rm) == 10) {
            if (r6 >= minFace || r26 >= minFace + 12 || rm >= minFace) out[i] = std::move(s);
        }
    }
    for (const auto& s : out)
        if (!s.empty()) fputs(s.c_str(), stdout);
    return ferror(stdout);
}
