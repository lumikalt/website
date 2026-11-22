use crate::{
    learned::{Learned, LearnedSystem},
    rules, sim,
    types::Skill,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::{BTreeMap, BTreeSet};

/// Plays one of the named bots and shows what the rule System and the trained model each grant.
/// Needs `logs/skillnet.onnx` and `logs/skillnet.vocab.json` from `python train/export.py`.
pub fn run(policy: &str, fights: u32, seed: u64) -> Result<(), Box<dyn std::error::Error>> {
    let policy = sim::policies().into_iter().find(|p| p.name == policy).ok_or("unknown policy")?;
    let events = sim::run(0, &policy, fights, &mut StdRng::seed_from_u64(seed));
    let model = Learned::load("logs/skillnet.onnx", "logs/skillnet.vocab.json")?;
    let mut learned = LearnedSystem::new(&model);
    let mut rules = rules::RuleSystem::new(rules::default_rules());

    println!("== {} ({} events)", policy.name, events.len());
    // Skills are compared by effect, subject and tier. The model does not name a context
    // qualifier yet, so "Poison Survivor (Low Hp)" and "Poison Survivor" count as the same skill.
    let key = |s: &Skill| (s.effect, s.subject[0].clone(), s.tier);
    let (mut by_rules, mut by_model) = (BTreeMap::new(), BTreeMap::new());
    for e in &events {
        for skill in rules.observe(e) {
            println!("  t={:<5} rules  {}", e.t, skill.name());
            by_rules.insert(key(&skill), skill.name());
        }
        for skill in learned.observe(e)? {
            println!("  t={:<5} model  {}", e.t, skill.name());
            by_model.insert(key(&skill), skill.name());
        }
    }
    let both = by_rules.keys().filter(|k| by_model.contains_key(*k)).count();
    let only = |a: &BTreeMap<_, String>, b: &BTreeMap<_, String>| -> Vec<String> {
        a.iter().filter(|(k, _)| !b.contains_key(*k)).map(|(_, n)| n.clone()).collect()
    };
    println!("\nrules granted {}, model granted {}, both {both}", by_rules.len(), by_model.len());
    println!("model missed: {:?}", only(&by_rules, &by_model));
    println!("model added:  {:?}", only(&by_model, &by_rules));
    Ok(())
}

/// Does the trained model still follow the rules when skills change the game? Plays every named bot
/// twice per seed, once with no skills and once with the rule System's skills (and action costs) in
/// the loop, and scores the model's grants against the rules' on each stream.
pub fn loop_check(fights: u32, seeds: u32) -> Result<(), Box<dyn std::error::Error>> {
    let model = Learned::load("logs/skillnet.onnx", "logs/skillnet.vocab.json")?;
    let key = |s: &Skill| (s.effect, s.subject[0].clone(), s.tier);
    println!("{fights} fights per run, {seeds} seeds; grants compared by effect, subject and tier\n");
    println!(
        "{:<14} {:<10} {:>7} {:>7} {:>7} {:>10} {:>8}",
        "bot", "stream", "rules", "model", "both", "precision", "recall"
    );
    let mut all = BTreeMap::new();
    for policy in sim::policies() {
        for stream in ["no skills", "in loop"] {
            let (mut n_rules, mut n_model, mut n_both) = (0, 0, 0);
            for seed in 1..=seeds {
                let mut rng = StdRng::seed_from_u64(seed as u64);
                let events = if stream == "no skills" {
                    sim::run(0, &policy, fights, &mut rng)
                } else {
                    let mut system = rules::RuleSystem::new(rules::default_rules());
                    sim::play(0, &policy, fights, &mut rng, Some(&mut |e| system.observe(e)), None, true).events
                };
                let mut learned = LearnedSystem::new(&model);
                let mut rules = rules::RuleSystem::new(rules::default_rules());
                let (mut by_rules, mut by_model) = (BTreeSet::new(), BTreeSet::new());
                for e in &events {
                    by_rules.extend(rules.observe(e).iter().map(key));
                    by_model.extend(learned.observe(e)?.iter().map(key));
                }
                n_rules += by_rules.len();
                n_model += by_model.len();
                n_both += by_rules.intersection(&by_model).count();
            }
            let (p, r) = (n_both as f32 / n_model.max(1) as f32, n_both as f32 / n_rules.max(1) as f32);
            println!("{:<14} {:<10} {n_rules:>7} {n_model:>7} {n_both:>7} {p:>10.3} {r:>8.3}", policy.name, stream);
            let t: &mut [usize; 3] = all.entry(stream).or_insert([0; 3]);
            *t = [t[0] + n_rules, t[1] + n_model, t[2] + n_both];
        }
    }
    println!();
    for (stream, [r, m, b]) in all {
        println!("{stream:<10} precision {:.3}  recall {:.3}", b as f32 / m as f32, b as f32 / r as f32);
    }
    Ok(())
}
