use crate::{
    rules, sim,
    types::{Event, Skill},
};
use rand::{SeedableRng, rngs::StdRng};
use serde::Serialize;
use std::{fs, io::Write};

#[derive(Serialize)]
struct Grant {
    t: u64,
    event: usize, // index into `events` of the event that earned it
    skill: Skill,
}

/// One bot's whole life: the model input (`events`) and the labels (`grants`).
#[derive(Serialize)]
struct Record {
    actor: u32,
    policy: sim::Policy,
    events: Vec<Event>,
    grants: Vec<Grant>,
}

/// Writes `logs/dataset/{train,test}.jsonl`, one bot per line. The split is by bot, so the
/// test set only holds playstyles the model has never seen.
pub fn generate(bots: u32, fights: u32, seed: u64) -> std::io::Result<()> {
    fs::create_dir_all("logs/dataset")?;
    let mut train = fs::File::create("logs/dataset/train.jsonl")?;
    let mut test = fs::File::create("logs/dataset/test.jsonl")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let test_from = bots - bots / 5; // last 20% of bots

    let (mut n_events, mut n_grants) = (0, 0);
    for actor in 0..bots {
        let policy = sim::random_policy(actor, &mut rng);
        let events = sim::run(actor, &policy, fights, &mut rng);
        let mut system = rules::RuleSystem::new(rules::default_rules());
        let mut grants = Vec::new();
        for (event, e) in events.iter().enumerate() {
            grants.extend(system.observe(e).into_iter().map(|skill| Grant { t: e.t, event, skill }));
        }
        n_events += events.len();
        n_grants += grants.len();
        let file = if actor >= test_from { &mut test } else { &mut train };
        writeln!(file, "{}", serde_json::to_string(&Record { actor, policy, events, grants })?)?;
    }
    println!("{bots} bots ({} train, {} test), {n_events} events, {n_grants} grants", test_from, bots - test_from);
    println!("Wrote logs/dataset/train.jsonl and logs/dataset/test.jsonl");
    Ok(())
}
