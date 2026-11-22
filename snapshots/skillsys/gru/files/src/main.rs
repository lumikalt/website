mod dataset;
mod rules;
mod sim;
mod types;

use rand::{SeedableRng, rngs::StdRng};
use std::{fs, io::Write};

fn main() -> std::io::Result<()> {
    // `cargo run -- gen [bots] [fights] [seed]` writes the training dataset instead.
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("gen") {
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        return dataset::generate(num(2, 300), num(3, 150), num(4, 1) as u64);
    }

    let fights: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(150);
    let seed: u64 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(1);

    // Optional third argument: anti-grind cap on a counter's decayed rate.
    let rate_cap: Option<f32> = std::env::args().nth(3).and_then(|s| s.parse().ok());

    fs::create_dir_all("logs")?;
    let mut events_file = fs::File::create("logs/events.jsonl")?;
    let mut grants_file = fs::File::create("logs/grants.jsonl")?;
    let mut rng = StdRng::seed_from_u64(seed);

    for (actor, policy) in sim::policies().iter().enumerate() {
        let events = sim::run(actor as u32, policy, fights, &mut rng);
        let mut system = rules::RuleSystem::new(rules::default_rules()).with_rate_cap(rate_cap);

        println!("\n== {} ({} events)", policy.name, events.len());
        for e in &events {
            writeln!(events_file, "{}", serde_json::to_string(e)?)?;
            for skill in system.observe(e) {
                println!("  t={:<5} {}", e.t, skill.name());
                let row = serde_json::json!({ "t": e.t, "actor": e.actor, "skill": skill });
                writeln!(grants_file, "{row}")?;
            }
        }
    }
    println!("\nWrote logs/events.jsonl and logs/grants.jsonl");
    Ok(())
}
