use crate::types::{Effect, Skill, Tag};
use std::collections::BTreeMap;

#[derive(Debug, PartialEq)]
pub enum Grant {
    Granted,
    /// The character already holds this skill at this tier or higher.
    Redundant,
    /// Holding it would take the character over the budget cap.
    OverBudget,
}

/// The skills a character holds, and the game's cap on their total cost. It sits between a System
/// and the game, so the rules and the learned model are capped the same way.
#[derive(Debug, Clone, Default)]
pub struct Loadout {
    cap: Option<f32>,
    /// (effect, subject) -> (tier held, its cost). A higher tier replaces the lower one.
    held: BTreeMap<(Effect, Vec<Tag>), (u8, f32)>,
}

impl Loadout {
    pub fn new(cap: Option<f32>) -> Self {
        Self { cap, held: BTreeMap::new() }
    }

    pub fn total(&self) -> f32 {
        self.held.values().map(|(_, cost)| cost).sum()
    }

    /// The tier held for this effect and subject, 0 if none.
    pub fn tier(&self, effect: Effect, subject: &[&str]) -> u8 {
        self.held.get(&(effect, subject.iter().map(|s| s.to_string()).collect())).map_or(0, |(tier, _)| *tier)
    }

    /// Tries to give the character a skill. Upgrading a skill only costs the difference.
    pub fn grant(&mut self, skill: &Skill) -> Grant {
        let key = (skill.effect, skill.subject.clone());
        let (held_tier, held_cost) = self.held.get(&key).copied().unwrap_or((0, 0.0));
        if skill.tier <= held_tier {
            return Grant::Redundant;
        }
        if self.cap.is_some_and(|cap| self.total() - held_cost + skill.budget > cap) {
            return Grant::OverBudget;
        }
        self.held.insert(key, (skill.tier, skill.budget));
        Grant::Granted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(tag: &str, effect: Effect, tier: u8) -> Skill {
        Skill { subject: vec![tag.into()], effect, tier, budget: tier as f32 }
    }

    #[test]
    fn without_a_cap_everything_is_granted() {
        let mut l = Loadout::new(None);
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 1)), Grant::Granted);
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 3)), Grant::Granted);
        assert_eq!(l.tier(Effect::Resist, &["poison"]), 3);
    }

    #[test]
    fn an_upgrade_costs_only_the_difference() {
        let mut l = Loadout::new(Some(3.0));
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 1)), Grant::Granted);
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 2)), Grant::Granted);
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 3)), Grant::Granted);
        assert_eq!(l.total(), 3.0);
    }

    #[test]
    fn grants_over_the_cap_are_refused() {
        let mut l = Loadout::new(Some(3.0));
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 3)), Grant::Granted);
        assert_eq!(l.grant(&skill("sword", Effect::Amplify, 1)), Grant::OverBudget);
        assert_eq!(l.tier(Effect::Amplify, &["sword"]), 0);
        assert_eq!(l.total(), 3.0);
    }

    #[test]
    fn a_lower_or_equal_tier_is_redundant() {
        let mut l = Loadout::new(None);
        l.grant(&skill("poison", Effect::Resist, 2));
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 2)), Grant::Redundant);
        assert_eq!(l.grant(&skill("poison", Effect::Resist, 1)), Grant::Redundant);
    }

    #[test]
    fn qualified_subjects_are_separate_skills() {
        let mut l = Loadout::new(None);
        l.grant(&skill("poison", Effect::Trigger, 1));
        let qualified =
            Skill { subject: vec!["poison".into(), "low_hp".into()], ..skill("poison", Effect::Trigger, 2) };
        assert_eq!(l.grant(&qualified), Grant::Granted);
        assert_eq!(l.tier(Effect::Trigger, &["poison"]), 1);
        assert_eq!(l.tier(Effect::Trigger, &["poison", "low_hp"]), 2);
    }
}
