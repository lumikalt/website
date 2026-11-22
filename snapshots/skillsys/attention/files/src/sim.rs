use crate::types::Event;
use rand::{Rng, rngs::StdRng};
use serde::Serialize;

/// A playstyle. Each bot is one set of these numbers.
#[derive(Debug, Clone, Serialize)]
pub struct Policy {
    pub name: String,
    pub biome: [f32; 3], // chance of swamp, volcano, forest
    pub sword: f32,      // chance to use sword instead of the fire spell
    pub heal_below: f32, // drink a potion under this hp fraction
    pub flee_below: f32, // run away under this hp fraction
}

pub fn policies() -> Vec<Policy> {
    vec![
        Policy { name: "swamp_brawler".into(), biome: [0.8, 0.1, 0.1], sword: 0.95, heal_below: 0.3, flee_below: 0.0 },
        Policy { name: "pyromancer".into(), biome: [0.1, 0.2, 0.7], sword: 0.05, heal_below: 0.5, flee_below: 0.1 },
        Policy { name: "coward".into(), biome: [0.3, 0.3, 0.4], sword: 0.6, heal_below: 0.2, flee_below: 0.45 },
        Policy { name: "daredevil".into(), biome: [0.2, 0.7, 0.1], sword: 0.5, heal_below: 0.1, flee_below: 0.0 },
        Policy { name: "forest_hunter".into(), biome: [0.05, 0.05, 0.9], sword: 0.9, heal_below: 0.3, flee_below: 0.0 },
        // Stays in the swamp and heals whenever it can, so the slime keeps hitting it.
        Policy { name: "grinder".into(), biome: [1.0, 0.0, 0.0], sword: 0.5, heal_below: 0.95, flee_below: 0.0 },
    ]
}

/// A random playstyle for training data. Spread is wide so the System hands out varied skills.
pub fn random_policy(id: u32, rng: &mut StdRng) -> Policy {
    let mut biome = [0.0f32; 3];
    for w in &mut biome {
        // Squared so some bots strongly favor one biome.
        *w = rng.random::<f32>().powi(2) + 0.01;
    }
    let sum: f32 = biome.iter().sum();
    biome.iter_mut().for_each(|w| *w /= sum);
    Policy {
        name: format!("bot_{id}"),
        biome,
        sword: rng.random(),
        heal_below: rng.random_range(0.05..0.6),
        flee_below: if rng.random_bool(0.5) { 0.0 } else { rng.random_range(0.05..0.5) },
    }
}

const BIOMES: [&str; 3] = ["swamp", "volcano", "forest"];
// (enemy, damage type it deals, hp, damage per hit), one per biome
const ENEMIES: [(&str, &str, f32, f32); 3] =
    [("slime", "poison", 30.0, 9.0), ("imp", "fire", 24.0, 12.0), ("wolf", "physical", 36.0, 8.0)];
const MAX_HP: f32 = 60.0;

/// Plays `fights` encounters with one bot and returns everything that happened.
pub fn run(actor: u32, p: &Policy, fights: u32, rng: &mut StdRng) -> Vec<Event> {
    let mut out = Vec::new();
    let mut t = 0u64;
    let mut hp = MAX_HP;

    for _ in 0..fights {
        let b = pick(&p.biome, rng);
        let (enemy, dmg_type, enemy_hp, enemy_dmg) = ENEMIES[b];
        let mut enemy_hp = enemy_hp;

        loop {
            t += 1;
            let frac = hp / MAX_HP;
            let mut ctx = vec![BIOMES[b].to_string()];
            if frac < 0.3 {
                ctx.push("low_hp".into());
            }
            let mut emit = |verb: &str, tag: &str, mag: f32| {
                out.push(Event { t, actor, verb: verb.into(), tags: vec![tag.into()], mag, ctx: ctx.clone() });
            };

            // The bot acts.
            if frac < p.flee_below {
                emit("fled", "escape", 1.0);
                break;
            } else if frac < p.heal_below {
                hp = (hp + 25.0).min(MAX_HP);
                emit("used", "potion", 25.0);
            } else {
                let weapon = if rng.random::<f32>() < p.sword { "sword" } else { "fire_spell" };
                let dmg = rng.random_range(5.0..11.0);
                enemy_hp -= dmg;
                emit("used", weapon, dmg);
                if enemy_hp <= 0.0 {
                    emit("killed", enemy, 1.0);
                    break;
                }
            }

            // The enemy acts.
            if rng.random::<f32>() < 0.7 {
                let dmg = enemy_dmg * rng.random_range(0.6..1.4);
                hp -= dmg;
                emit("damaged_by", dmg_type, dmg);
                if hp <= 0.0 {
                    emit("died_to", enemy, 1.0);
                    hp = MAX_HP; // respawn
                    break;
                }
            }
        }
        hp = (hp + 8.0).min(MAX_HP); // rest between fights
    }
    out
}

fn pick(weights: &[f32; 3], rng: &mut StdRng) -> usize {
    let mut x = rng.random::<f32>() * weights.iter().sum::<f32>();
    for (i, w) in weights.iter().enumerate() {
        if x < *w {
            return i;
        }
        x -= w;
    }
    weights.len() - 1
}
