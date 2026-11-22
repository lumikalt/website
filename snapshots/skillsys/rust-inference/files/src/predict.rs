use crate::{
    learned::{Learned, LearnedSystem},
    rules, sim,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::BTreeSet;

/// Plays one of the named bots and shows what the rule System and the trained model each grant.
/// Needs `logs/skillnet.onnx` and `logs/skillnet.vocab.json` from `python train/export.py`.
pub fn run(policy: &str, fights: u32, seed: u64) -> Result<(), Box<dyn std::error::Error>> {
    let policy = sim::policies().into_iter().find(|p| p.name == policy).ok_or("unknown policy")?;
    let events = sim::run(0, &policy, fights, &mut StdRng::seed_from_u64(seed));
    let model = Learned::load("logs/skillnet.onnx", "logs/skillnet.vocab.json")?;
    let mut learned = LearnedSystem::new(&model);
    let mut rules = rules::RuleSystem::new(rules::default_rules());

    println!("== {} ({} events)", policy.name, events.len());
    let (mut by_rules, mut by_model) = (BTreeSet::new(), BTreeSet::new());
    for e in &events {
        for skill in rules.observe(e) {
            println!("  t={:<5} rules  {}", e.t, skill.name());
            by_rules.insert(skill.name());
        }
        for skill in learned.observe(e)? {
            println!("  t={:<5} model  {}", e.t, skill.name());
            by_model.insert(skill.name());
        }
    }
    let both = by_rules.intersection(&by_model).count();
    println!("\nrules granted {}, model granted {}, both {both}", by_rules.len(), by_model.len());
    println!("model missed: {:?}", by_rules.difference(&by_model).collect::<Vec<_>>());
    println!("model added:  {:?}", by_model.difference(&by_rules).collect::<Vec<_>>());
    Ok(())
}
