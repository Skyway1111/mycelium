#!/usr/bin/env python3
"""Zero-dependency Large Biomes Spreadsheet verifier for mycelium.

Reads The Large Biomes Spreadsheet (.xlsx) via Python stdlib (zipfile + xml),
checks src/biomes.rs WR parity, and runs `mycelium verify-records --large` on
all 56 Overall LB WRs and all 56 (0,0) Origin LB WRs (max across Human + AI sheets).
"""

import argparse
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def col_idx(ref: str) -> int:
    m = re.match(r"([A-Z]+)", ref)
    v = 0
    for ch in m.group(1):
        v = v * 26 + (ord(ch) - ord("A") + 1)
    return v - 1


def parse_int(val):
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(round(float(s)))
        except ValueError:
            return None


def load_spreadsheet(xlsx_path: Path):
    with zipfile.ZipFile(xlsx_path) as zf:
        ss = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", NS):
                ss.append("".join(t.text or "" for t in si.iter(f"{{{NS['s']}}}t")))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}

        def read_sheet(name: str):
            for sh in wb.findall(".//s:sheet", NS):
                if sh.attrib["name"] == name:
                    rid = sh.attrib[f"{{{NS['r']}}}id"]
                    target = "xl/" + rmap[rid].lstrip("/")
                    sroot = ET.fromstring(zf.read(target))
                    rows = []
                    for row in sroot.findall(".//s:sheetData/s:row", NS):
                        vals = {}
                        for c in row.findall("s:c", NS):
                            ci = col_idx(c.attrib["r"])
                            v = c.find("s:v", NS)
                            if v is None or v.text is None:
                                continue
                            vals[ci] = ss[int(v.text)] if c.attrib.get("t") == "s" else v.text
                        if vals:
                            rows.append(vals)
                    return rows
            return []

        overall, origin = {}, {}
        for sname, is_orig in [
            ("Overworld Large Biomes", False),
            ("AI Assisted - Overworld Large B", False),
            ("Overworld Large Biomes at 0,0", True),
            ("Sheet10", True),
        ]:
            for r in read_sheet(sname)[1:]:
                b = r.get(0, "").strip()
                if not b:
                    continue
                seed = parse_int(r.get(2))
                if is_orig:
                    bx, bz, area = 0, 0, parse_int(r.get(4))
                else:
                    bx, bz, area = parse_int(r.get(3)) or 0, parse_int(r.get(4)) or 0, parse_int(r.get(6))
                if seed is None or area is None:
                    continue
                slug = b.lower().replace(" ", "_")
                tbl = origin if is_orig else overall
                if slug not in tbl or area > tbl[slug][3]:
                    tbl[slug] = (seed, bx, bz, area, sname)
        return overall, origin


def check_biomes_rs_sync(repo_root: Path, overall: dict, origin: dict) -> int:
    biomes_rs = (repo_root / "src/biomes.rs").read_text()
    diffs = 0
    for line in biomes_rs.splitlines():
        m = re.search(r'ow!\("([^"]+)",.*?,\s*([\d_]+),\s*([\d_]+),\s*([\d_]+),\s*([\d_]+)\)', line)
        if not m:
            continue
        slug = m.group(1)
        lb, lb0 = int(m.group(4).replace("_", "")), int(m.group(5).replace("_", ""))
        slb = overall.get(slug, (0, 0, 0, 0, ""))[3]
        slb0 = origin.get(slug, (0, 0, 0, 0, ""))[3]
        if slb != lb or slb0 != lb0:
            diffs += 1
            print(f"[WR-DIFF] {slug:26s} lb: {lb:,} vs sheet {slb:,} | lb0: {lb0:,} vs sheet {slb0:,}")
    if diffs == 0:
        print(f"[OK] src/biomes.rs matches all 56 LB + 56 LB@(0,0) spreadsheet WR targets!")
    return diffs


def run_verify(binary: Path, records: dict, origin_only: bool, label: str) -> int:
    print(f"\n=== {label} ({len(records)} biomes) ===")
    stdin_data = "".join(
        f"{slug} {seed} {bx} {bz}\n" for slug, (seed, bx, bz, _, _) in sorted(records.items())
    )
    cmd = [str(binary), "verify-records", "--large"]
    if origin_only:
        cmd.append("--origin")
    proc = subprocess.run(cmd, input=stdin_data, text=True)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser(description="Verify mycelium presets against Large Biomes Spreadsheet")
    ap.add_argument(
        "--xlsx",
        default=str(Path.home() / "Downloads/The Large Biomes Spreadsheet(2).xlsx"),
        help="Path to The Large Biomes Spreadsheet .xlsx",
    )
    ap.add_argument("--bin", default="target/release/mycelium", help="Path to mycelium binary")
    ap.add_argument("--skip-core", action="store_true", help="Skip `mycelium verify` core parity check")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    binary = Path(args.bin) if Path(args.bin).is_absolute() else repo_root / args.bin
    xlsx = Path(args.xlsx)
    if not xlsx.exists():
        print(f"ERROR: spreadsheet not found at {xlsx}", file=sys.stderr)
        sys.exit(1)

    overall, origin = load_spreadsheet(xlsx)
    print(f"Loaded {xlsx.name}: {len(overall)} LB Overall WRs, {len(origin)} LB (0,0) WRs")
    check_biomes_rs_sync(repo_root, overall, origin)

    if not args.skip_core:
        print("\n=== CORE `mycelium verify` (CPU+GPU CRT & 26.3 MC-Measure Parity) ===")
        rc = subprocess.run([str(binary), "verify"]).returncode
        if rc != 0:
            sys.exit(rc)

    rc1 = run_verify(binary, overall, False, "SPREADSHEET LARGE BIOMES — OVERALL (±30M)")
    rc2 = run_verify(binary, origin, True, "SPREADSHEET LARGE BIOMES — (0, 0) ORIGIN")
    sys.exit(rc1 or rc2)


if __name__ == "__main__":
    main()
