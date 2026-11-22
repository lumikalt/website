use crate::{
    expedition,
    rules::{self, Counts, EncounterCap},
    sim,
    types::{Event, Skill},
};
use rand::{SeedableRng, rngs::StdRng};
use serde::Serialize;
use std::{collections::BTreeMap, fs, io::Write};

#[derive(Serialize)]
struct Grant {
    t: u64,
    event: usize, // index into `events` of the event that earned it
    skill: Skill,
}

/// Counter state after an event, as model input: [count, rate, counted] for the event's (verb, tag)
/// overall and for each context tag the event carried. Uses the event's first tag.
#[derive(Serialize)]
pub(crate) struct Features {
    pub(crate) any: [f32; 3],
    pub(crate) ctx: BTreeMap<String, [f32; 3]>,
}

pub(crate) fn features(counts: &mut Counts, e: &Event) -> Features {
    counts.begin(e);
    let mut touch = |ctx: &str| {
        let key = (e.verb.clone(), e.tags[0].clone(), ctx.to_string());
        // A capped event leaves the counter as it was; `counted` tells the model whether this one counted,
        // since otherwise the event that crossed a threshold looks like the capped ones after it.
        let counted = counts.count(&key, e);
        let c = counts.counters.entry(key).or_default();
        [c.count as f32, c.rate_at(e.t, rules::HALF_LIFE), counted as u8 as f32]
    };
    let any = touch("");
    let features = Features { any, ctx: e.ctx.iter().map(|c| (c.clone(), touch(c))).collect() };
    counts.finish(e);
    features
}

/// One bot's whole life: the model input (`events`) and the labels (`grants`).
#[derive(Serialize)]
struct Record {
    actor: u32,
    policy: serde_json::Value,
    events: Vec<Event>,
    grants: Vec<Grant>,
    features: Vec<Features>, // parallel to `events`
    /// How the labels and features were capped, so the training side can count the same way.
    encounter: EncounterCap,
}

/// Writes `logs/dataset/{train,test}.jsonl`, one bot per line. The split is by bot, so the
/// test set only holds playstyles the model has never seen.
pub fn generate(game: &str, bots: u32, fights: u32, seed: u64) -> std::io::Result<()> {
    let dir = if game == "expedition" { "logs/dataset_expedition" } else { "logs/dataset" };
    fs::create_dir_all(dir)?;
    let mut train = fs::File::create(format!("{dir}/train.jsonl"))?;
    let mut test = fs::File::create(format!("{dir}/test.jsonl"))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let test_from = bots - bots / 5; // last 20% of bots

    let (mut n_events, mut n_grants) = (0, 0);
    for actor in 0..bots {
        let (policy, events, mut system, encounter) = if game == "expedition" {
            let p = expedition::random_policy(actor, &mut rng);
            let events = expedition::run(actor, &p, fights, &mut rng);
            (serde_json::to_value(p)?, events, expedition::system(), expedition::CAP)
        } else {
            let p = sim::random_policy(actor, &mut rng);
            let events = sim::run(actor, &p, fights, &mut rng);
            (serde_json::to_value(p)?, events, rules::arena_system(), rules::ARENA_CAP)
        };
        let mut grants = Vec::new();
        let mut counts = Counts::new(Some(encounter));
        let mut feats = Vec::new();
        for (event, e) in events.iter().enumerate() {
            feats.push(features(&mut counts, e));
            grants.extend(system.observe(e).into_iter().map(|skill| Grant { t: e.t, event, skill }));
        }
        n_events += events.len();
        n_grants += grants.len();
        let file = if actor >= test_from { &mut test } else { &mut train };
        writeln!(
            file,
            "{}",
            serde_json::to_string(&Record { actor, policy, events, grants, features: feats, encounter })?
        )?;
    }
    println!("{bots} bots ({} train, {} test), {n_events} events, {n_grants} grants", test_from, bots - test_from);
    println!("Wrote {dir}/train.jsonl and {dir}/test.jsonl");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::EncounterCap;

    #[test]
    fn features_stop_counting_at_the_encounter_cap() {
        let hit =
            |t| Event { t, actor: 0, verb: "damaged_by".into(), tags: vec!["poison".into()], mag: 1.0, ctx: vec![] };
        let mut counts = Counts::new(Some(EncounterCap { start_verbs: &[], end_verbs: &["killed"], max: 2 }));
        let seen: Vec<f32> = (1..=5).map(|t| features(&mut counts, &hit(t)).any[0]).collect();
        assert_eq!(seen, [1.0, 2.0, 2.0, 2.0, 2.0]);
        let kill = Event { verb: "killed".into(), ..hit(6) };
        features(&mut counts, &kill);
        assert_eq!(features(&mut counts, &hit(7)).any[0], 3.0, "a new encounter counts again");
    }
}
