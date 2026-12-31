#![forbid(unsafe_code)]
use rddiag_core::linear::local_linear;
use std::{env, fs, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let input = fs::read_to_string(&args[1])?;
    let h = args[2].parse()?;
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for line in input.lines().skip(1) {
        let (a, b) = line.split_once(',').ok_or("invalid pair")?;
        x.push(a.parse()?);
        y.push(b.parse()?);
    }
    let start = Instant::now();
    let fit = local_linear(&x, &y, 0.0, h)?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{ms} {} {} {}",
        fit.jump,
        fit.se,
        fit.counts.iter().sum::<usize>()
    );
    Ok(())
}
