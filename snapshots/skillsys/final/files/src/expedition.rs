//! The second toy game: gathering and crafting trips. Its vocabulary shares nothing with `sim.rs`,
//! and a region does not fix the hazard (so a context does not give the tag away).

use crate::rules::{EncounterCap, Rule, RuleSystem};
use crate::types::{Effect, Event};
use rand::{Rng, rngs::StdRng};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Policy {
    pub name: String,
    pub region: [f32; 3], // chance of mine, forest, meadow
    pub better_tool: f32, // chance to use the region's second tool
    pub rest_below: f32,  // rest under this stamina fraction
    pub retreat_below: f32,
    pub craft: f32, // chance to craft after a trip
    pub storm: f32, // chance a trip runs into a storm
}

pub fn random_policy(id: u32, rng: &mut StdRng) -> Policy {
    let mut region = [0.0f32; 3];
    for w in &mut region {
        *w = rng.random::<f32>().powi(2) + 0.01;
    }
    let sum: f32 = region.iter().sum();
    region.iter_mut().for_each(|w| *w /= sum);
    Policy {
        name: format!("scout_{id}"),
        region,
        better_tool: rng.random(),
        rest_below: rng.random_range(0.1..0.6),
        retreat_below: if rng.random_bool(0.5) { 0.0 } else { rng.random_range(0.05..0.4) },
        craft: rng.random_range(0.1..0.9),
        storm: rng.random_range(0.1..0.6),
    }
}

const REGIONS: [&str; 3] = ["mine", "forest", "meadow"];
const RESOURCES: [&str; 3] = ["ore", "timber", "herb"];
const TOOLS: [[&str; 2]; 3] = [["pickaxe", "hammer"], ["axe", "saw"], ["sickle", "gloves"]];
const HAZARDS: [[&str; 2]; 3] = [["dust", "rockfall"], ["cold", "thorns"], ["pollen", "cold"]];
const ITEMS: [&str; 3] = ["ingot", "plank", "tonic"];
const MAX_STAMINA: f32 = 100.0;

/// A trip begins when the character travels. Trips are longer than arena fights, so the cap is higher.
pub const CAP: EncounterCap = EncounterCap { start_verbs: &["traveled"], end_verbs: &[], max: 6 };

/// The rule System for the expedition, with its encounter cap on.
pub fn system() -> RuleSystem {
    RuleSystem::new(default_rules()).with_encounter_cap(Some(CAP))
}

pub fn default_rules() -> Vec<Rule> {
    vec![
        Rule { verb: "exposed_to", tag: None, ctx: None, effect: Effect::Resist, base: 10 },
        Rule { verb: "harvested", tag: None, ctx: None, effect: Effect::Amplify, base: 25 },
        Rule { verb: "worked_with", tag: None, ctx: None, effect: Effect::Amplify, base: 30 },
        Rule { verb: "crafted", tag: None, ctx: None, effect: Effect::CostDown, base: 8 },
        Rule { verb: "rested", tag: None, ctx: None, effect: Effect::CostDown, base: 12 },
        Rule { verb: "exposed_to", tag: None, ctx: Some("exhausted"), effect: Effect::Trigger, base: 5 },
        Rule { verb: "traveled", tag: None, ctx: Some("storm"), effect: Effect::CostDown, base: 6 },
    ]
}

/// Plays `trips` trips with one bot.
pub fn run(actor: u32, p: &Policy, trips: u32, rng: &mut StdRng) -> Vec<Event> {
    let mut events = Vec::new();
    let mut t = 0u64;
    let mut stamina = MAX_STAMINA;
    let mut emit = |t: u64, verb: &str, tag: &str, mag: f32, ctx: &[String]| {
        events.push(Event { t, actor, verb: verb.into(), tags: vec![tag.into()], mag, ctx: ctx.to_vec() });
    };

    for _ in 0..trips {
        let r = pick(&p.region, rng);
        let storm = rng.random::<f32>() < p.storm;
        let context = |stamina: f32| {
            let mut ctx = vec![REGIONS[r].to_string()];
            if storm {
                ctx.push("storm".into());
            }
            if stamina / MAX_STAMINA < 0.3 {
                ctx.push("exhausted".into());
            }
            ctx
        };

        t += 1;
        emit(t, "traveled", REGIONS[r], rng.random_range(1.0..5.0), &context(stamina));
        let mut gathered = 0;
        for _ in 0..rng.random_range(8..15) {
            t += 1;
            let frac = stamina / MAX_STAMINA;
            let ctx = context(stamina);
            if frac < p.retreat_below {
                emit(t, "retreated", "camp", 1.0, &ctx);
                break;
            } else if frac < p.rest_below {
                stamina = (stamina + 30.0).min(MAX_STAMINA);
                emit(t, "rested", "camp", 30.0, &ctx);
            } else {
                let tool = TOOLS[r][(rng.random::<f32>() < p.better_tool) as usize];
                emit(t, "worked_with", tool, 1.0, &ctx);
                emit(t, "harvested", RESOURCES[r], rng.random_range(1.0..4.0), &ctx);
                stamina -= 4.0;
                gathered += 1;
            }
            let hazard_chance = if storm { 0.7 } else { 0.4 };
            if rng.random::<f32>() < hazard_chance {
                let hazard = HAZARDS[r][rng.random_range(0..2)];
                let cost = rng.random_range(4.0..14.0);
                stamina = (stamina - cost).max(1.0);
                emit(t, "exposed_to", hazard, cost, &context(stamina));
            }
        }
        if gathered > 0 && rng.random::<f32>() < p.craft {
            t += 1;
            emit(t, "crafted", ITEMS[r], gathered as f32, &context(stamina));
        }
        stamina = (stamina + 20.0).min(MAX_STAMINA);
    }
    events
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
