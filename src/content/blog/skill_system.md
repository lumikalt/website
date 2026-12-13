---
title: skill system
description: a game-agnostic system that grants skills for what a character does
date: 2026-11-22
project: skillsys
---

*this is a test post for the stage bar. the rest of the story (the learned model, the second game) is still to be written.*

## the idea

a system that watches a character and grants skills for what it does. the game only touches the event stream going in and the skill effects coming out, so the system itself knows nothing about the game.

three parts:

1. an **event schema**. the game emits generic events: who did what, to what, how much, in what context.
2. **recognition**. something reads the stream and decides that a skill is deserved.
3. a **reward grammar**. a skill is a subject (tags), an effect from a fixed list, a tier and a power budget.

the rule based system comes first even though the learned model is the interesting part. it is the baseline to beat, and later the teacher that labels the training data.

use the bar at the bottom to move through the project. every stage shows the whole project as it was then.

::stage{id=types}

## the types

this is the whole interface between a game and the system. the vocabulary of verbs and tags is up to the game.

```rust file=src/types.rs lines=6-15
```

a counter is the long term memory for one (verb, tag) pair. `count` is "how much ever" and `rate` is an exponentially decayed count, "how much lately".

```rust file=src/types.rs lines=17-37
```

::stage{id=rules}

## the rules

each rule says "when this verb has happened this many times for a tag, grant this effect on that tag". tier n needs `base * 3^(n-1)` events.

```rust file=src/rules.rs lines=4-20
```

```rust file=src/rules.rs lines=38-62
```

::stage{id=final}

## how the rules grew

later the rules gained a `tag` filter and a few more entries, some of them suggested by checking an llm against them. this is what changed in `rules.rs` since the stage before this one:

```rust file=src/rules.rs diff
```
