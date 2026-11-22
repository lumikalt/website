use crate::dataset::features;
use crate::rules::{Counts, EncounterCap};
use crate::types::{Effect, Event, Skill, Tag};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::{fs, path::Path, sync::Arc};
use tract_onnx::prelude::*;

type Net = TypedRunnableModel;

/// What the Python export wrote next to the ONNX file: the id lists the model was trained with.
#[derive(Deserialize)]
struct Meta {
    verbs: Vec<String>,
    tags: Vec<String>,
    ctx: Vec<String>,
    effects: Vec<Effect>,
    n_feat: usize,
    d: usize,
}

/// A trained SkillNet. Shared by every character; each one gets its own `LearnedSystem`.
#[derive(Clone)]
pub struct Learned {
    net: Arc<Net>,
    meta: Arc<Meta>,
}

impl Learned {
    pub fn load(onnx: impl AsRef<Path>, vocab: impl AsRef<Path>) -> TractResult<Self> {
        let meta: Meta = serde_json::from_str(&fs::read_to_string(vocab)?)?;
        let one = |dims: &[usize]| f32::fact(dims).into();
        let net = tract_onnx::onnx()
            .model_for_path(onnx)?
            .with_input_fact(0, i64::fact([1, 1]).into())?
            .with_input_fact(1, i64::fact([1, 1]).into())?
            .with_input_fact(2, one(&[1, 1, meta.ctx.len()]))?
            .with_input_fact(3, one(&[1, 1, 1]))?
            .with_input_fact(4, one(&[1, 1, meta.n_feat]))?
            .with_input_fact(5, one(&[1, 1, meta.d]))?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { net, meta: Arc::new(meta) })
    }
}

/// The learned counterpart of `RuleSystem` for one character. Its whole memory is the GRU state
/// `h` plus the counters, so it can be stored in a save file and restored.
pub struct LearnedSystem {
    model: Learned,
    h: Vec<f32>,
    counts: Counts,
    granted: BTreeSet<(Effect, Tag, u8)>,
}

impl LearnedSystem {
    /// `cap` is the game's encounter cap: the counter features must count the way the rules the model
    /// was trained on counted.
    pub fn new(model: &Learned, cap: Option<EncounterCap>) -> Self {
        Self { h: vec![0.0; model.meta.d], model: model.clone(), counts: Counts::new(cap), granted: BTreeSet::new() }
    }

    /// Feed one event, get back any skills the model thinks it earned. Like the rules, each
    /// (effect, subject, tier) is granted once; the model may keep firing around a threshold.
    pub fn observe(&mut self, e: &Event) -> TractResult<Vec<Skill>> {
        let meta = &*self.model.meta;
        let tag = &e.tags[0];
        // Update the counters even for events the model cannot read, to keep them consistent.
        let feats = features(&mut self.counts, e);
        let (Some(verb), Some(tag_id)) =
            (meta.verbs.iter().position(|v| *v == e.verb), meta.tags.iter().position(|t| t == tag))
        else {
            return Ok(Vec::new());
        };

        let mut ctx = vec![0.0f32; meta.ctx.len()];
        let mut feat = vec![0.0f32; meta.n_feat];
        let mut put = |slot: usize, [count, rate, counted]: [f32; 3]| {
            feat[4 * slot..4 * slot + 4].copy_from_slice(&[count.ln_1p(), count / 100.0, rate.ln_1p(), counted]);
        };
        put(0, feats.any);
        for (name, v) in &feats.ctx {
            if let Some(i) = meta.ctx.iter().position(|c| c == name) {
                ctx[i] = 1.0;
                put(1 + i, *v);
            }
        }

        let inputs = tvec![
            Tensor::from_shape(&[1, 1], &[verb as i64])?.into(),
            Tensor::from_shape(&[1, 1], &[tag_id as i64])?.into(),
            Tensor::from_shape(&[1, 1, meta.ctx.len()], &ctx)?.into(),
            Tensor::from_shape(&[1, 1, 1], &[e.mag / 25.0])?.into(),
            Tensor::from_shape(&[1, 1, meta.n_feat], &feat)?.into(),
            Tensor::from_shape(&[1, 1, meta.d], &self.h)?.into(),
        ];
        let out = self.model.net.run(inputs)?;
        let grant = out[0].to_plain_array_view::<f32>()?[[0, 0]];
        let effect = out[1].to_plain_array_view::<f32>()?;
        let tier = out[2].to_plain_array_view::<i64>()?;
        self.h = out[3].to_plain_array_view::<f32>()?.iter().copied().collect();

        let mut skills = Vec::new();
        if grant > 0.5 {
            let probs: Vec<f32> = (0..meta.effects.len()).map(|k| effect[[0, 0, k]]).collect();
            let mut chosen: Vec<usize> = (0..probs.len()).filter(|&k| probs[k] > 0.5).collect();
            if chosen.is_empty() {
                // A grant with no effect above threshold still names its most likely effect.
                chosen.push((0..probs.len()).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap());
            }
            for k in chosen {
                let (effect, tier) = (meta.effects[k], tier[[0, 0, k]] as u8 + 1);
                if self.granted.insert((effect, tag.clone(), tier)) {
                    skills.push(Skill { subject: vec![tag.clone()], effect, tier, budget: tier as f32 });
                }
            }
        }
        Ok(skills)
    }
}
