use crate::{
    learned::{Learned, LearnedSystem},
    rules, sim,
    types::Skill,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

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
