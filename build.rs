use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let c_files = [
        "csrc/mc_measure/biomenoise.c",
        "csrc/mc_measure/biomes.c",
        "csrc/mc_measure/generator.c",
        "csrc/mc_measure/layers.c",
        "csrc/mc_measure/noise.c",
        "csrc/mc_measure/terrainnoise.c",
        "csrc/mc_bridge.c",
        "csrc/lava_bridge.c",
    ];

    for f in &c_files {
        println!("cargo:rerun-if-changed={}", f);
    }
    println!("cargo:rerun-if-changed=csrc/connectivity.inc");
    println!("cargo:rerun-if-changed=csrc/mc_measure/tables/btree263.h");

    let mut objs = Vec::with_capacity(c_files.len());
    for f in &c_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(format!("{}.o", stem));
        let status = Command::new("gcc")
            .args([
                "-O3",
                "-fPIC",
                "-march=native",
                "-fno-fast-math",
                "-std=gnu11",
                "-fwrapv",
                "-Wno-unused-function",
                "-Wno-unused-variable",
                "-Icsrc/mc_measure",
                "-c",
                f,
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("failed to invoke gcc");
        assert!(status.success(), "gcc failed compiling {}", f);
        objs.push(obj);
    }

    let lib = out_dir.join("libmcmeasure.a");
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .args(&objs)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libmcmeasure.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mcmeasure");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
}
