use crate::loadout::{Grant, Loadout};
use crate::types::{Effect, Event, Skill};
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

/// What the game asks of a System after every event: any skills that event earned.
pub type System<'a> = &'a mut dyn FnMut(&Event) -> Vec<Skill>;

/// Each tier of a skill moves its effect by this fraction.
const STEP: f32 = 0.1;

/// Everything `play` produced.
pub struct Play {
    pub events: Vec<Event>,
    /// Granted skills with the index of the event that earned them.
    pub grants: Vec<(usize, Skill)>,
    /// Skills the System granted that the budget cap turned down.
    pub refused: u32,
    /// Hp spent on actions (zero unless the game charges costs).
    pub paid: f32,
    pub loadout: Loadout,
}

/// The game's side of the System: it logs events, hands them over, and files the skills it gets back.
struct World<'a> {
    actor: u32,
    play: Play,
    system: Option<System<'a>>,
}

impl World<'_> {
    fn emit(&mut self, t: u64, verb: &str, tag: &str, mag: f32, ctx: &[String]) {
        let e = Event { t, actor: self.actor, verb: verb.into(), tags: vec![tag.into()], mag, ctx: ctx.to_vec() };
        let earned = self.system.as_mut().map_or_else(Vec::new, |system| system(&e));
        let index = self.play.events.len();
        self.play.events.push(e);
        for skill in earned {
            match self.play.loadout.grant(&skill) {
                Grant::Granted => self.play.grants.push((index, skill)),
                Grant::OverBudget => self.play.refused += 1,
                Grant::Redundant => {}
            }
        }
    }

    /// Hp an action costs, after CostDown skills; records it in `paid`.
    fn pay(&mut self, action: &str, heat: bool, low_hp: bool) -> f32 {
        let base = match action {
            "sword" => 1.0,
            "fire_spell" => 3.0,
            "potion" => 2.0,
            _ => 5.0, // escape
        };
        let mut cut = self.bonus(Effect::CostDown, &[action]);
        if heat {
            cut += self.bonus(Effect::CostDown, &[action, "volcano"]);
        }
        if low_hp {
            cut += self.bonus(Effect::Trigger, &[action, "low_hp"]);
        }
        let cost = base * if heat { 2.0 } else { 1.0 } * (1.0 - cut).max(0.0);
        self.play.paid += cost;
        cost
    }

    /// How far the character's skills move an effect on this subject: tier * STEP.
    fn bonus(&self, effect: Effect, subject: &[&str]) -> f32 {
        STEP * self.play.loadout.tier(effect, subject) as f32
    }
}

/// Plays `fights` encounters with one bot and returns everything that happened. No skills are
/// granted, so this is the game as it was before the System existed.
pub fn run(actor: u32, p: &Policy, fights: u32, rng: &mut StdRng) -> Vec<Event> {
    play(actor, p, fights, rng, None, None, false).events
}

/// Like `run`, but every event goes to `system`, the skills it returns are filed in a loadout
/// capped at `cap`, and the skills then change play:
/// - Resist cuts damage taken from its damage type,
/// - Trigger (damage type, low_hp) cuts it further while at low health,
/// - Trigger (action, low_hp) cuts that action's hp cost while at low health (when `costs` is on),
/// - Amplify raises damage dealt with a weapon and against an enemy, and healing from a potion.
/// - CostDown cuts the hp an action costs (when `costs` is on): its own tier, plus the (action, volcano)
///   skill's tier for the extra heat of the volcano.
pub fn play(
    actor: u32,
    p: &Policy,
    fights: u32,
    rng: &mut StdRng,
    system: Option<System>,
    cap: Option<f32>,
    costs: bool,
) -> Play {
    let mut w = World {
        actor,
        play: Play { events: Vec::new(), grants: Vec::new(), refused: 0, paid: 0.0, loadout: Loadout::new(cap) },
        system,
    };
    let mut t = 0u64;
    let mut hp = MAX_HP;

    for _ in 0..fights {
        let b = pick(&p.biome, rng);
        let (enemy, dmg_type, enemy_hp, enemy_dmg) = ENEMIES[b];
        let mut enemy_hp = enemy_hp;

        loop {
            t += 1;
            let frac = hp / MAX_HP;
            let low_hp = frac < 0.3;
            let mut ctx = vec![BIOMES[b].to_string()];
            if low_hp {
                ctx.push("low_hp".into());
            }

            let heat = b == 1; // the volcano makes everything cost double
            // The bot acts.
            if frac < p.flee_below {
                if costs {
                    hp = (hp - w.pay("escape", heat, low_hp)).max(1.0);
                }
                w.emit(t, "fled", "escape", 1.0, &ctx);
                break;
            } else if frac < p.heal_below {
                let heal = 25.0 * (1.0 + w.bonus(Effect::Amplify, &["potion"]));
                hp = (hp + heal).min(MAX_HP);
                if costs {
                    hp = (hp - w.pay("potion", heat, low_hp)).max(1.0);
                }
                w.emit(t, "used", "potion", heal, &ctx);
            } else {
                let weapon = if rng.random::<f32>() < p.sword { "sword" } else { "fire_spell" };
                let dmg = rng.random_range(5.0..11.0)
                    * (1.0 + w.bonus(Effect::Amplify, &[weapon]))
                    * (1.0 + w.bonus(Effect::Amplify, &[enemy]));
                enemy_hp -= dmg;
                if costs {
                    hp = (hp - w.pay(weapon, heat, low_hp)).max(1.0);
                }
                w.emit(t, "used", weapon, dmg, &ctx);
                if enemy_hp <= 0.0 {
                    w.emit(t, "killed", enemy, 1.0, &ctx);
                    break;
                }
            }

            // The enemy acts.
            if rng.random::<f32>() < 0.7 {
                let mut dmg = enemy_dmg * rng.random_range(0.6..1.4) * (1.0 - w.bonus(Effect::Resist, &[dmg_type]));
                if low_hp {
                    dmg *= 1.0 - w.bonus(Effect::Trigger, &[dmg_type, "low_hp"]);
                }
                hp -= dmg;
                w.emit(t, "damaged_by", dmg_type, dmg, &ctx);
                if hp <= 0.0 {
                    w.emit(t, "died_to", enemy, 1.0, &ctx);
                    hp = MAX_HP; // respawn
                    break;
                }
            }
        }
        hp = (hp + 8.0).min(MAX_HP); // rest between fights
    }
    w.play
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
