use std::env;
use std::process::Command;

fn main() {
    let out = env::var("OUT_DIR").unwrap();
    let ptx = format!("{out}/kernels.ptx");
    println!("cargo:rerun-if-changed=src/kernels.cu");
    // macOS: Metal kernels are compiled from source at runtime (src/kernels.metal)
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        std::fs::write(&ptx, "").unwrap();
        return;
    }
    // compute_75 PTX (Turing+), JIT-compiled by the driver for the actual GPU
    match Command::new("nvcc").args(["-ptx", "-O3", "-arch=compute_75", "src/kernels.cu", "-o", &ptx]).status() {
        Ok(s) => assert!(s.success(), "nvcc failed"),
        Err(_) => {
            // type-checking hosts without CUDA: the engine will fail at load
            println!("cargo:warning=nvcc not found: ft-gpu built without kernels");
            std::fs::write(&ptx, "").unwrap();
        }
    }
}
