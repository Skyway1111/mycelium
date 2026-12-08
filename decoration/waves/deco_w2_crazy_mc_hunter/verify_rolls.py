"""Verify the native miner against four official Mojang releases and their vanilla configuration."""
import json
import subprocess as sp
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
RESULT = ROOT / "results"


def check_config(placed, configured):
    rarity, square, height, biome = placed["placement"]
    height = height["height"]
    assert rarity == {"type": "minecraft:rarity_filter", "chance": 24}
    assert square["type"] == "minecraft:in_square" and biome["type"] == "minecraft:biome"
    assert height["type"] == "minecraft:uniform"
    assert height["min_inclusive"] == {"above_bottom": 6} and height["max_inclusive"] == {"absolute": 30}
    assert configured["type"] == "minecraft:geode"
    config = configured["config"]
    points = config["distribution_points"]
    assert points["type"] == "minecraft:uniform"
    points = points.get("value", points)
    assert (points["min_inclusive"], points["max_inclusive"]) == (3, 4)
    assert config["crack"]["generate_crack_chance"] == 0.95


def verify_config(version):
    if version in ("1.18", "1.19"):
        log = sp.check_output([ROOT / "game.sh", version, "Registry" + version[-2:]], text=True)
        (RESULT / f"registry{version[-2:]}.log").write_text(log)
        assert log.startswith("step=2 index=2 placement=")
        placed, _ = json.JSONDecoder().raw_decode(log.split("placement=", 1)[1])
        check_config(placed, placed["feature"])
    else:
        prefix = "data/minecraft/worldgen/"
        with ZipFile(next((BUILD / version / "META-INF/versions").rglob("*.jar"))) as jar:
            def data(kind):
                return json.loads(jar.read(f"{prefix}{kind}/amethyst_geode.json"))
            check_config(data("placed_feature"), data("configured_feature"))
            orders = set()
            for f in jar.namelist():
                if f.startswith(prefix + "biome/") and f.endswith(".json"):
                    stages = json.loads(jar.read(f))["features"]
                    if len(stages) > 2:
                        orders.add(tuple(v.removeprefix("minecraft:") for v in stages[2]))
            # Only the two icebergs precede geodes. Both other Overworld features depend on geodes.
            assert orders == {(), ("amethyst_geode",), ("amethyst_geode", "forest_rock"),
                              ("amethyst_geode", "large_dripstone"), ("basalt_pillar",),
                              ("iceberg_packed", "iceberg_blue", "amethyst_geode")}, orders


def main():
    vectors = BUILD / "bounded.txt"
    with vectors.open("w") as out:
        for seed in [0, -1, 0x6a09e667f3bcc909, -(1 << 63), (1 << 63) - 1]:
            for b in [1, 2, 3, 16, 24, 89, 1073741825, 1610612737, 2147483647]:
                draws = sp.check_output([BUILD / "feature_miner", "draws", str(seed), str(b)], text=True)
                out.write(" ".join([str(seed), str(b), *draws.split()]) + "\n")
    tables = sorted(RESULT.glob("*_rolls.tsv")) + sorted(RESULT.glob("*_worlds.tsv"))
    for version in ["1.18", "1.19", "1.20", "1.21"]:
        cmd = [ROOT / "game.sh", version, "VanillaRolls"]
        print("Java Edition", version, flush=True)
        sp.run([*cmd, "vectors", vectors], check=True)
        verify_config(version)
        print("vanilla_geode_config=pass step=2 index=2", flush=True)
        for f in tables:
            sp.run([*cmd, f.relative_to(ROOT), "2", "2"], check=True)


if __name__ == "__main__":
    main()
