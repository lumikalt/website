mod compare;
mod dataset;
mod expedition;
mod learned;
mod loadout;
mod predict;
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
        let game = args.get(5).map_or("arena", String::as_str);
        return dataset::generate(game, num(2, 300), num(3, 150), num(4, 1) as u64);
    }

    // `cargo run -- compare [fights] [seeds] [cap]` shows how skills and the budget cap change play.
    if args.get(1).map(String::as_str) == Some("compare") {
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        compare::run(num(2, 150) as u32, num(3, 20) as u32, num(4, 20) as f32);
        return Ok(());
    }

    // `cargo run -- grind [fights] [seeds]` compares per-encounter caps against grinding.
    if args.get(1).map(String::as_str) == Some("grind") {
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        compare::grind(num(2, 150) as u32, num(3, 20) as u32);
        return Ok(());
    }

    // `cargo run -- costs [fights] [seeds]` shows what CostDown saves once actions cost hp.
    if args.get(1).map(String::as_str) == Some("costs") {
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        compare::costs(num(2, 150) as u32, num(3, 20) as u32);
        return Ok(());
    }

    // `cargo run -- loopcheck [fights] [seeds]` scores the model on streams where skills change play.
    if args.get(1).map(String::as_str) == Some("loopcheck") {
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        return predict::loop_check(num(2, 150) as u32, num(3, 10) as u32)
            .map_err(|e| std::io::Error::other(e.to_string()));
    }

    // `cargo run -- predict [policy] [fights] [seed]` compares the trained model with the rules.
    if args.get(1).map(String::as_str) == Some("predict") {
        let policy = args.get(2).map_or("daredevil", String::as_str);
        let num = |i: usize, default| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
        return predict::run(policy, num(3, 150) as u32, num(4, 1) as u64)
            .map_err(|e| std::io::Error::other(e.to_string()));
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
