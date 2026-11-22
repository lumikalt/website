use crate::types::{Counter, Effect, Event, Skill, Tag};
use std::collections::{BTreeMap, BTreeSet};

/// "When `verb` has happened `base` times for a tag, grant `effect` on that tag."
/// If `ctx` is set, only events carrying that context tag count.
pub struct Rule {
    pub verb: &'static str,
    pub ctx: Option<&'static str>,
    pub effect: Effect,
    pub base: u32,
}

pub fn default_rules() -> Vec<Rule> {
    vec![
        Rule { verb: "damaged_by", ctx: None, effect: Effect::Resist, base: 10 },
        Rule { verb: "used", ctx: None, effect: Effect::Amplify, base: 25 },
        Rule { verb: "fled", ctx: None, effect: Effect::CostDown, base: 8 },
        Rule { verb: "damaged_by", ctx: Some("low_hp"), effect: Effect::Trigger, base: 5 },
        // Kills of an enemy type: "Wolf Mastery" (the name template has no "Slayer" suffix).
        Rule { verb: "killed", ctx: None, effect: Effect::Amplify, base: 5 },
        // Compound: acting while in the volcano.
        Rule { verb: "used", ctx: Some("volcano"), effect: Effect::CostDown, base: 15 },
    ]
}

/// Anti-grind: within one encounter, each counter counts at most `max` events. An encounter lasts
/// until an event whose verb is in `end_verbs`.
pub struct EncounterCap {
    pub end_verbs: &'static [&'static str],
    pub max: u32,
}

/// The toy game's encounters end with a kill, a death or a flight.
pub const ENCOUNTER_ENDS: &[&str] = &["killed", "died_to", "fled"];

const MAX_TIER: u8 = 3;
pub const HALF_LIFE: f32 = 200.0;

/// The baseline System for one character: counters plus threshold rules.
pub struct RuleSystem {
    rules: Vec<Rule>,
    /// Keyed by (verb, tag, context filter). The filter is "" for "any context".
    pub counters: BTreeMap<(Tag, Tag, Tag), Counter>,
    granted: BTreeSet<(Effect, Vec<Tag>, u8)>,
    /// Anti-grind: an event is ignored while its counter's decayed `rate` is above this.
    rate_cap: Option<f32>,
    encounter: Option<EncounterCap>,
    /// Events counted so far in the current encounter, per counter.
    in_encounter: BTreeMap<(Tag, Tag, Tag), u32>,
}

impl RuleSystem {
    pub fn new(rules: Vec<Rule>) -> Self {
        Self {
            rules,
            counters: BTreeMap::new(),
            granted: BTreeSet::new(),
            rate_cap: None,
            encounter: None,
            in_encounter: BTreeMap::new(),
        }
    }

    pub fn with_rate_cap(mut self, cap: Option<f32>) -> Self {
        self.rate_cap = cap;
        self
    }

    pub fn with_encounter_cap(mut self, cap: Option<EncounterCap>) -> Self {
        self.encounter = cap;
        self
    }

    /// Feed one event, get back any skills it earned.
    pub fn observe(&mut self, e: &Event) -> Vec<Skill> {
        let mut out = Vec::new();
        for rule in self.rules.iter().filter(|r| r.verb == e.verb) {
            let ctx_key = match rule.ctx {
                Some(c) if !e.ctx.iter().any(|x| x == c) => continue,
                Some(c) => c.to_string(),
                None => String::new(),
            };
            for tag in &e.tags {
                // A contextual rule qualifies its subject, so it stays distinct from a plain rule on the same tag.
                let subject: Vec<Tag> = std::iter::once(tag.clone()).chain(rule.ctx.map(str::to_string)).collect();
                let key = (e.verb.clone(), tag.clone(), ctx_key.clone());
                if let Some(cap) = &self.encounter {
                    let n = self.in_encounter.entry(key.clone()).or_default();
                    if *n >= cap.max {
                        continue;
                    }
                    *n += 1;
                }
                let counter = self.counters.entry(key).or_default();
                if self.rate_cap.is_some_and(|cap| counter.rate_at(e.t, HALF_LIFE) > cap) {
                    continue;
                }
                counter.update(e, HALF_LIFE);

                // Tier n needs base * 3^(n-1) events: 10, 30, 90 for base 10.
                for tier in 1..=MAX_TIER {
                    let needed = rule.base * 3u32.pow(tier as u32 - 1);
                    if counter.count >= needed && self.granted.insert((rule.effect, subject.clone(), tier)) {
                        out.push(Skill { subject: subject.clone(), effect: rule.effect, tier, budget: tier as f32 });
                    }
                }
            }
        }
        if self.encounter.as_ref().is_some_and(|cap| cap.end_verbs.contains(&e.verb.as_str())) {
            self.in_encounter.clear();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(t: u64, ctx: &[&str]) -> Event {
        Event {
            t,
            actor: 0,
            verb: "damaged_by".into(),
            tags: vec!["poison".into()],
            mag: 1.0,
            ctx: ctx.iter().map(|c| c.to_string()).collect(),
        }
    }

    fn feed(system: &mut RuleSystem, events: &[Event]) -> Vec<Skill> {
        events.iter().flat_map(|e| system.observe(e)).collect()
    }

    /// Two rules with the same effect on the same tag, one context-free and one for a context.
    fn overlapping() -> RuleSystem {
        RuleSystem::new(vec![
            Rule { verb: "damaged_by", ctx: None, effect: Effect::Resist, base: 2 },
            Rule { verb: "damaged_by", ctx: Some("swamp"), effect: Effect::Resist, base: 2 },
        ])
    }

    #[test]
    fn same_effect_and_tag_in_different_contexts_are_both_granted() {
        let skills = feed(&mut overlapping(), &[hit(1, &["swamp"]), hit(2, &["swamp"])]);
        assert_eq!(skills.len(), 2, "{skills:?}");
    }

    #[test]
    fn contextual_skills_are_named_apart_from_plain_ones() {
        let skills = feed(&mut overlapping(), &[hit(1, &["swamp"]), hit(2, &["swamp"])]);
        let mut names: Vec<_> = skills.iter().map(Skill::name).collect();
        names.sort();
        assert_eq!(names, ["Poison Resistance (Swamp) Lv 1", "Poison Resistance Lv 1"]);
    }

    #[test]
    fn an_encounter_cap_limits_events_counted_until_the_encounter_ends() {
        let rules = vec![Rule { verb: "damaged_by", ctx: None, effect: Effect::Resist, base: 3 }];
        let mut system =
            RuleSystem::new(rules).with_encounter_cap(Some(EncounterCap { end_verbs: &["killed"], max: 2 }));
        let hits: Vec<_> = (1..=5).map(|t| hit(t, &[])).collect();
        assert!(feed(&mut system, &hits).is_empty(), "5 hits in one encounter count as 2");
        let kill = Event { verb: "killed".into(), ..hit(6, &[]) };
        assert!(system.observe(&kill).is_empty());
        let more: Vec<_> = (7..=8).map(|t| hit(t, &[])).collect();
        assert_eq!(feed(&mut system, &more).len(), 1, "a new encounter counts again");
    }

    #[test]
    fn default_rules_name_their_context() {
        let mut system = RuleSystem::new(default_rules());
        let events: Vec<_> = (1..=5).map(|t| hit(t, &["low_hp"])).collect();
        let mut names: Vec<_> = feed(&mut system, &events).iter().map(Skill::name).collect();
        names.sort();
        assert_eq!(names, ["Poison Survivor (Low Hp) Lv 1"]);
    }
}
