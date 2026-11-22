use crate::{rules, sim};
use rand::{SeedableRng, rngs::StdRng};

/// Plays every named bot with no skills, with the rule System's skills, and with those skills
/// under a budget cap, averaged over `seeds` runs, to show whether skills change play.
pub fn run(fights: u32, seeds: u32, cap: f32) {
    println!("{fights} fights per run, mean of {seeds} seeds, budget cap {cap}\n");
    println!(
        "{:<14} {:<10} {:>7} {:>9} {:>7} {:>8} {:>7}",
        "bot", "skills", "deaths", "ticks", "skills", "refused", "budget"
    );
    for policy in sim::policies() {
        for (label, mode) in [("none", None), ("uncapped", Some(None)), ("capped", Some(Some(cap)))] {
            let mut sum = [0.0f32; 5]; // deaths, ticks, skills, refused, budget
            for seed in 1..=seeds {
                let mut rng = StdRng::seed_from_u64(seed as u64);
                let play = match mode {
                    None => sim::play(0, &policy, fights, &mut rng, None, None, false),
                    Some(cap) => {
                        let mut system = rules::RuleSystem::new(rules::default_rules());
                        sim::play(0, &policy, fights, &mut rng, Some(&mut |e| system.observe(e)), cap, false)
                    }
                };
                let deaths = play.events.iter().filter(|e| e.verb == "died_to").count();
                let ticks = play.events.last().map_or(0, |e| e.t);
                let stats = [deaths as f32, ticks as f32, play.grants.len() as f32, play.refused as f32];
                for (s, v) in sum.iter_mut().zip(stats.into_iter().chain([play.loadout.total()])) {
                    *s += v;
                }
            }
            let n = seeds as f32;
            println!(
                "{:<14} {:<10} {:>7.1} {:>9.0} {:>7.1} {:>8.1} {:>7.1}",
                policy.name,
                label,
                sum[0] / n,
                sum[1] / n,
                sum[2] / n,
                sum[3] / n,
                sum[4] / n
            );
        }
    }
}

/// How fast each bot earns skills under different per-encounter caps: the tick of its Poison
/// Resistance Lv 3 and of its 10th skill. The grinder should lose its head start over the swamp
/// brawler without the other bots slowing down much.
pub fn grind(fights: u32, seeds: u32) {
    println!(
        "{fights} fights per run, mean of {seeds} seeds; ticks until Poison Resistance Lv 3 (runs reaching it) / the 10th skill\n"
    );
    println!("{:<10} {:<14} {:>22} {:>10}", "cap", "bot", "Poison Resistance Lv 3", "10th skill");
    for cap in [None, Some(6), Some(4), Some(3), Some(2)] {
        for policy in sim::policies() {
            let (mut poison, mut reached, mut tenth, mut tenth_n) = (0.0, 0, 0.0, 0);
            for seed in 1..=seeds {
                let events = sim::run(0, &policy, fights, &mut StdRng::seed_from_u64(seed as u64));
                let encounter = cap.map(|max| rules::EncounterCap { end_verbs: rules::ENCOUNTER_ENDS, max });
                let mut system = rules::RuleSystem::new(rules::default_rules()).with_encounter_cap(encounter);
                let mut grants = 0;
                for e in &events {
                    for skill in system.observe(e) {
                        grants += 1;
                        if skill.name() == "Poison Resistance Lv 3" {
                            poison += e.t as f32;
                            reached += 1;
                        }
                        if grants == 10 {
                            tenth += e.t as f32;
                            tenth_n += 1;
                        }
                    }
                }
            }
            let mean = |sum: f32, n: u32| if n == 0 { "-".to_string() } else { format!("{:.0}", sum / n as f32) };
            println!(
                "{:<10} {:<14} {:>16} ({:>2}/{}) {:>10}",
                cap.map_or("none".to_string(), |c| c.to_string()),
                policy.name,
                mean(poison, reached),
                reached,
                seeds,
                mean(tenth, tenth_n)
            );
        }
        println!();
    }
}

/// With action costs on, what CostDown saves: hp paid per fight with no skills, with every skill, and
/// with every skill except CostDown.
pub fn costs(fights: u32, seeds: u32) {
    use crate::types::Effect;
    println!("{fights} fights per run, mean of {seeds} seeds, action costs on\n");
    println!("{:<14} {:<14} {:>14} {:>8} {:>8}", "bot", "skills", "hp paid/fight", "deaths", "ticks");
    for policy in sim::policies() {
        for (label, mode) in [("none", None), ("all", Some(true)), ("no CostDown", Some(false))] {
            let mut sum = [0.0f32; 3]; // hp paid per fight, deaths, ticks
            for seed in 1..=seeds {
                let mut rng = StdRng::seed_from_u64(seed as u64);
                let mut system = rules::RuleSystem::new(rules::default_rules());
                let keep_cost_down = mode == Some(true);
                let mut filtered = |e: &crate::types::Event| {
                    let mut skills = system.observe(e);
                    skills.retain(|s| keep_cost_down || s.effect != Effect::CostDown);
                    skills
                };
                let play =
                    sim::play(0, &policy, fights, &mut rng, mode.map(|_| &mut filtered as sim::System), None, true);
                let deaths = play.events.iter().filter(|e| e.verb == "died_to").count();
                let stats = [play.paid / fights as f32, deaths as f32, play.events.last().map_or(0, |e| e.t) as f32];
                sum.iter_mut().zip(stats).for_each(|(s, v)| *s += v);
            }
            let n = seeds as f32;
            println!("{:<14} {:<14} {:>14.2} {:>8.1} {:>8.0}", policy.name, label, sum[0] / n, sum[1] / n, sum[2] / n);
        }
    }
}
