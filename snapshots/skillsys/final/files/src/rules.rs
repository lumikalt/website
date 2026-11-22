use crate::types::{Counter, Effect, Event, Skill, Tag};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// "When `verb` has happened `base` times for a tag, grant `effect` on that tag."
/// If `ctx` is set, only events carrying that context tag count.
#[derive(Clone, Copy)]
pub struct Rule {
    pub verb: &'static str,
    /// If set, only events about this tag count.
    pub tag: Option<&'static str>,
    pub ctx: Option<&'static str>,
    pub effect: Effect,
    pub base: u32,
}

pub fn default_rules() -> Vec<Rule> {
    vec![
        Rule { verb: "damaged_by", tag: None, ctx: None, effect: Effect::Resist, base: 10 },
        Rule { verb: "used", tag: None, ctx: None, effect: Effect::Amplify, base: 25 },
        Rule { verb: "fled", tag: None, ctx: None, effect: Effect::CostDown, base: 8 },
        Rule { verb: "damaged_by", tag: None, ctx: Some("low_hp"), effect: Effect::Trigger, base: 5 },
        // The teacher also read low health on other verbs as a habit: drinking, fleeing.
        Rule { verb: "used", tag: None, ctx: Some("low_hp"), effect: Effect::Trigger, base: 10 },
        Rule { verb: "fled", tag: None, ctx: Some("low_hp"), effect: Effect::Trigger, base: 5 },
        // Kills of an enemy type: "Wolf Mastery" (the name template has no "Slayer" suffix).
        Rule { verb: "killed", tag: None, ctx: None, effect: Effect::Amplify, base: 5 },
        // Compound: acting while in the volcano.
        Rule { verb: "used", tag: None, ctx: Some("volcano"), effect: Effect::CostDown, base: 15 },
        // Potions cost hp to drink; the teacher read heavy use as a habit on 5 of 8 fresh bots.
        Rule { verb: "used", tag: Some("potion"), ctx: None, effect: Effect::CostDown, base: 20 },
    ]
}

/// Anti-grind: within one encounter, each counter counts at most `max` events. A game says where its
/// encounters begin and end, since that is game vocabulary: an encounter begins at an event whose verb
/// is in `start_verbs` and lasts until one in `end_verbs` has happened.
#[derive(Clone, Copy, Serialize)]
pub struct EncounterCap {
    pub start_verbs: &'static [&'static str],
    pub end_verbs: &'static [&'static str],
    pub max: u32,
}

/// The arena's encounters end with a kill, a death or a flight. A cap of 4 removes the grinder's head
/// start at almost no cost to other bots (`cargo run -- grind`).
pub const ARENA_CAP: EncounterCap =
    EncounterCap { start_verbs: &[], end_verbs: &["killed", "died_to", "fled"], max: 4 };

/// The rule System for the arena, with its encounter cap on.
pub fn arena_system() -> RuleSystem {
    RuleSystem::new(default_rules()).with_encounter_cap(Some(ARENA_CAP))
}

const MAX_TIER: u8 = 3;
pub const HALF_LIFE: f32 = 200.0;

/// The key of a counter: (verb, tag, context filter). The filter is "" for "any context".
pub type CounterKey = (Tag, Tag, Tag);

/// Counters with the anti-grind caps. The rule System and the model's counter features both count
/// through this, so a model trained on capped labels sees the counts the rules saw.
#[derive(Default)]
pub struct Counts {
    pub counters: BTreeMap<CounterKey, Counter>,
    encounter: Option<EncounterCap>,
    /// Events counted so far in the current encounter, per counter.
    in_encounter: BTreeMap<CounterKey, u32>,
    /// Anti-grind: an event is ignored while its counter's decayed `rate` is above this.
    rate_cap: Option<f32>,
}

impl Counts {
    pub fn new(encounter: Option<EncounterCap>) -> Self {
        Self { encounter, ..Self::default() }
    }

    /// Call before counting an event: a start verb opens a new encounter.
    pub fn begin(&mut self, e: &Event) {
        if self.encounter.is_some_and(|cap| cap.start_verbs.contains(&e.verb.as_str())) {
            self.in_encounter.clear();
        }
    }

    /// Counts the event once on a counter, unless a cap turns it away. False if it was not counted.
    pub fn count(&mut self, key: &CounterKey, e: &Event) -> bool {
        if let Some(cap) = &self.encounter {
            let n = self.in_encounter.entry(key.clone()).or_default();
            if *n >= cap.max {
                return false;
            }
            *n += 1;
        }
        let counter = self.counters.entry(key.clone()).or_default();
        if self.rate_cap.is_some_and(|cap| counter.rate_at(e.t, HALF_LIFE) > cap) {
            return false;
        }
        counter.update(e, HALF_LIFE);
        true
    }

    /// Call after counting an event: an end verb closes the encounter.
    pub fn finish(&mut self, e: &Event) {
        if self.encounter.is_some_and(|cap| cap.end_verbs.contains(&e.verb.as_str())) {
            self.in_encounter.clear();
        }
    }
}

/// The baseline System for one character: counters plus threshold rules.
pub struct RuleSystem {
    rules: Vec<Rule>,
    counts: Counts,
    granted: BTreeSet<(Effect, Vec<Tag>, u8)>,
}

impl RuleSystem {
    pub fn new(rules: Vec<Rule>) -> Self {
        Self { rules, counts: Counts::default(), granted: BTreeSet::new() }
    }

    pub fn with_rate_cap(mut self, cap: Option<f32>) -> Self {
        self.counts.rate_cap = cap;
        self
    }

    pub fn with_encounter_cap(mut self, cap: Option<EncounterCap>) -> Self {
        self.counts.encounter = cap;
        self
    }

    /// Feed one event, get back any skills it earned.
    pub fn observe(&mut self, e: &Event) -> Vec<Skill> {
        let mut out = Vec::new();
        self.counts.begin(e);
        // Rules may share a counter (same verb, tag and context); it counts each event only once.
        let mut counted: BTreeMap<CounterKey, bool> = BTreeMap::new();
        for i in 0..self.rules.len() {
            let rule = self.rules[i];
            if rule.verb != e.verb {
                continue;
            }
            let ctx_key = match rule.ctx {
                Some(c) if !e.ctx.iter().any(|x| x == c) => continue,
                Some(c) => c.to_string(),
                None => String::new(),
            };
            for tag in e.tags.iter().filter(|t| rule.tag.is_none_or(|only| only == t.as_str())) {
                // A contextual rule qualifies its subject, so it stays distinct from a plain rule on the same tag.
                let subject: Vec<Tag> = std::iter::once(tag.clone()).chain(rule.ctx.map(str::to_string)).collect();
                let key = (e.verb.clone(), tag.clone(), ctx_key.clone());
                let counted = match counted.get(&key) {
                    Some(c) => *c,
                    None => {
                        let c = self.counts.count(&key, e);
                        counted.insert(key.clone(), c);
                        c
                    }
                };
                if !counted {
                    continue;
                }
                let counter = &self.counts.counters[&key];

                // Tier n needs base * 3^(n-1) events: 10, 30, 90 for base 10.
                for tier in 1..=MAX_TIER {
                    let needed = rule.base * 3u32.pow(tier as u32 - 1);
                    if counter.count >= needed && self.granted.insert((rule.effect, subject.clone(), tier)) {
                        out.push(Skill { subject: subject.clone(), effect: rule.effect, tier, budget: tier as f32 });
                    }
                }
            }
        }
        self.counts.finish(e);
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
            Rule { verb: "damaged_by", tag: None, ctx: None, effect: Effect::Resist, base: 2 },
            Rule { verb: "damaged_by", tag: None, ctx: Some("swamp"), effect: Effect::Resist, base: 2 },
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
        let rules = vec![Rule { verb: "damaged_by", tag: None, ctx: None, effect: Effect::Resist, base: 3 }];
        let mut system = RuleSystem::new(rules).with_encounter_cap(Some(EncounterCap {
            start_verbs: &[],
            end_verbs: &["killed"],
            max: 2,
        }));
        let hits: Vec<_> = (1..=5).map(|t| hit(t, &[])).collect();
        assert!(feed(&mut system, &hits).is_empty(), "5 hits in one encounter count as 2");
        let kill = Event { verb: "killed".into(), ..hit(6, &[]) };
        assert!(system.observe(&kill).is_empty());
        let more: Vec<_> = (7..=8).map(|t| hit(t, &[])).collect();
        assert_eq!(feed(&mut system, &more).len(), 1, "a new encounter counts again");
    }

    #[test]
    fn low_health_habits_other_than_damage_earn_a_trigger() {
        let mut system = RuleSystem::new(default_rules());
        let drink = |t| Event { verb: "used".into(), tags: vec!["potion".into()], ..hit(t, &["low_hp"]) };
        let events: Vec<_> = (1..=10).map(drink).collect();
        let names: Vec<_> = feed(&mut system, &events).iter().map(Skill::name).collect();
        assert_eq!(names, ["Potion Survivor (Low Hp) Lv 1"]);
    }

    #[test]
    fn default_rules_give_potions_a_cost_down_without_doubling_their_mastery() {
        let mut system = RuleSystem::new(default_rules());
        let drink = |t| Event { verb: "used".into(), tags: vec!["potion".into()], ..hit(t, &[]) };
        let names = |events: Vec<Event>, system: &mut RuleSystem| -> Vec<String> {
            feed(system, &events).iter().map(Skill::name).collect()
        };
        assert_eq!(names((1..=20).map(drink).collect(), &mut system), ["Potion Efficiency Lv 1"]);
        assert_eq!(names((21..=25).map(drink).collect(), &mut system), ["Potion Mastery Lv 1"]);
    }

    #[test]
    fn rules_sharing_a_counter_count_each_event_once() {
        let mut system = RuleSystem::new(vec![
            Rule { verb: "damaged_by", tag: None, ctx: None, effect: Effect::Resist, base: 3 },
            Rule { verb: "damaged_by", tag: Some("poison"), ctx: None, effect: Effect::CostDown, base: 3 },
        ]);
        assert!(feed(&mut system, &[hit(1, &[]), hit(2, &[])]).is_empty(), "2 events must not reach a base of 3");
        assert_eq!(feed(&mut system, &[hit(3, &[])]).len(), 2);
    }

    #[test]
    fn a_rule_with_a_tag_ignores_other_tags() {
        let mut system = RuleSystem::new(vec![Rule {
            verb: "damaged_by",
            tag: Some("fire"),
            ctx: None,
            effect: Effect::Resist,
            base: 1,
        }]);
        assert!(feed(&mut system, &[hit(1, &[])]).is_empty());
    }

    #[test]
    fn a_start_verb_opens_a_new_encounter() {
        let rules = vec![Rule { verb: "damaged_by", tag: None, ctx: None, effect: Effect::Resist, base: 3 }];
        let cap = EncounterCap { start_verbs: &["traveled"], end_verbs: &[], max: 2 };
        let mut system = RuleSystem::new(rules).with_encounter_cap(Some(cap));
        let hits: Vec<_> = (1..=4).map(|t| hit(t, &[])).collect();
        assert!(feed(&mut system, &hits).is_empty(), "4 hits before any trip start count as 2");
        let trip = Event { verb: "traveled".into(), ..hit(5, &[]) };
        assert!(system.observe(&trip).is_empty());
        assert_eq!(feed(&mut system, &[hit(6, &[])]).len(), 1, "the new trip counts again");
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
