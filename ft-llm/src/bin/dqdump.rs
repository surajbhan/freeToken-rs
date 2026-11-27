//! dqdump gguf=<path> tensor=<name> rows=<n> out=<file.f32>: dequantize the
//! first rows of a tensor with ft-cpu's reference (format parity checks).
use ft_gguf::Gguf;
fn arg(n: &str) -> String {
    std::env::args().find_map(|a| a.strip_prefix(&format!("{n}=")).map(str::to_string)).unwrap_or_default()
}
fn main() -> anyhow::Result<()> {
    let g = Gguf::open(arg("gguf"))?;
    let name = arg("tensor");
    let t = g.tensor(&name)?;
    let wt = ft_cpu::WType::from_ggml(t.ggml_type)?;
    let k = t.dims[0] as usize;
    let rows: usize = arg("rows").parse()?;
    let w = unsafe { ft_cpu::WMat::new(wt, k, t.dims[1..].iter().product::<u64>() as usize, g.tensor_data(&name)?) };
    let mut out = vec![0f32; k * rows];
    for r in 0..rows {
        w.row_f32(r, &mut out[r * k..(r + 1) * k]);
    }
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(arg("out"), bytes)?;
    println!("{name} {wt:?} k={k}");
    Ok(())
}
