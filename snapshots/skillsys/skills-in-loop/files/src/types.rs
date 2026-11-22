use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub type Tag = String;

/// One thing that happened. This is the whole interface between a game and the System.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub t: u64,         // tick
    pub actor: u32,     // who it happened to / who did it
    pub verb: Tag,      // "damaged_by", "used", "killed", "fled"
    pub tags: Vec<Tag>, // "poison", "sword", "slime"
    pub mag: f32,       // damage, amount, distance
    pub ctx: Vec<Tag>,  // "low_hp", "swamp"
}

/// Long-term memory for one (verb, tag) pair.
#[derive(Debug, Clone, Default)]
pub struct Counter {
    pub count: u32,
    pub sum_mag: f32,
    pub rate: f32, // exponentially decayed count: "how much lately"
    pub last_t: u64,
    pub ctx_seen: BTreeSet<Tag>,
}

impl Counter {
    /// `half_life` is in ticks.
    pub fn update(&mut self, e: &Event, half_life: f32) {
        let dt = e.t.saturating_sub(self.last_t) as f32;
        self.rate = self.rate * 0.5f32.powf(dt / half_life) + 1.0;
        self.count += 1;
        self.sum_mag += e.mag;
        self.last_t = e.t;
        self.ctx_seen.extend(e.ctx.iter().cloned());
    }

    /// `rate` decayed forward to tick `t`, without recording an event.
    pub fn rate_at(&self, t: u64, half_life: f32) -> f32 {
        let dt = t.saturating_sub(self.last_t) as f32;
        self.rate * 0.5f32.powf(dt / half_life)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Effect {
    Resist,   // take less of the subject
    Amplify,  // do more with the subject
    CostDown, // the subject costs less
    Trigger,  // something fires when the subject's condition holds
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skill {
    /// The thing the skill is about, then any qualifiers (contexts) that narrow it: ["poison", "low_hp"].
    pub subject: Vec<Tag>,
    pub effect: Effect,
    pub tier: u8,
    pub budget: f32, // power cost; the game caps the total per character
}

impl Skill {
    pub fn name(&self) -> String {
        let words = |s: &str| s.split('_').map(capitalize).collect::<Vec<_>>().join(" ");
        let suffix = match self.effect {
            Effect::Resist => "Resistance",
            Effect::Amplify => "Mastery",
            Effect::CostDown => "Efficiency",
            Effect::Trigger => "Survivor",
        };
        let (subject, qualifiers) = self.subject.split_first().map_or(("", &[][..]), |(s, q)| (s, q));
        let qualifiers = if qualifiers.is_empty() {
            String::new()
        } else {
            format!(" ({})", qualifiers.iter().map(|q| words(q)).collect::<Vec<_>>().join(", "))
        };
        format!("{} {suffix}{qualifiers} Lv {}", words(subject), self.tier)
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}
