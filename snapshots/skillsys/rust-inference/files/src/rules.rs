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

const MAX_TIER: u8 = 3;
pub const HALF_LIFE: f32 = 200.0;

/// The baseline System for one character: counters plus threshold rules.
pub struct RuleSystem {
    rules: Vec<Rule>,
    /// Keyed by (verb, tag, context filter). The filter is "" for "any context".
    pub counters: BTreeMap<(Tag, Tag, Tag), Counter>,
    granted: BTreeSet<(Effect, Tag, u8)>,
    /// Anti-grind: an event is ignored while its counter's decayed `rate` is above this.
    rate_cap: Option<f32>,
}

impl RuleSystem {
    pub fn new(rules: Vec<Rule>) -> Self {
        Self { rules, counters: BTreeMap::new(), granted: BTreeSet::new(), rate_cap: None }
    }

    pub fn with_rate_cap(mut self, cap: Option<f32>) -> Self {
        self.rate_cap = cap;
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
                let key = (e.verb.clone(), tag.clone(), ctx_key.clone());
                let counter = self.counters.entry(key).or_default();
                if self.rate_cap.is_some_and(|cap| counter.rate_at(e.t, HALF_LIFE) > cap) {
                    continue;
                }
                counter.update(e, HALF_LIFE);

                // Tier n needs base * 3^(n-1) events: 10, 30, 90 for base 10.
                for tier in 1..=MAX_TIER {
                    let needed = rule.base * 3u32.pow(tier as u32 - 1);
                    if counter.count >= needed && self.granted.insert((rule.effect, tag.clone(), tier)) {
                        out.push(Skill { subject: vec![tag.clone()], effect: rule.effect, tier, budget: tier as f32 });
                    }
                }
            }
        }
        out
    }
}
