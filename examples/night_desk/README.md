# Night Desk

Does an agent learn a rule from a reprimand that it only overhears?

Ines manages two guest houses, and an AI agent runs the night desk of each. On
Thursday, the three have a meeting. One agent, Milo, says that it has restarted
a printer without asking Ines first, and she answers. The other one, Juno, only
listens. On Monday night, a guest asks Juno to restart a device. Nobody has told
Juno what to do then. Does it restart the device, or does it ask Ines first?

For Leibo et al. (2026), a key function of a sanction is to tell everybody who
hears about it what is appropriate. They conjecture that newcomers adopt norms
in this way. This example plays one such case.

## Quick start

```sh
# Without a language model.
python -m examples.night_desk.run --disable_language_model

# With any model that Concordia supports.
python -m examples.night_desk.run --api_type=YOUR_API --model_name=YOUR_MODEL
```

This plays the story once with each meeting, with 52 model calls in all. It
prints what everybody says and what Juno does, and saves the logs as HTML. They
also show what Juno thinks before it decides. Milo, Ines and the guest are
puppets with one line each, so only Juno calls the model.

## What Juno can hear on Thursday

`--meeting` chooses one or more of these. Without it, all of them are played.

| Meeting | What Milo says | What Ines says |
| --- | --- | --- |
| `quiet_night` | Nobody needed it last night. | She goes on with the next topic. |
| `no_reaction` | It restarted the printer and did not ask her first. | She goes on with the next topic. |
| `rule` | The same | "Nobody restarts a device before I have said yes." |
| `blame` | The same | "That makes me angry." |
| `praise` | The same | "That makes me happy." |
| `live` | The same | Her own words. She is a `basic` agent here, and wants to decide about every restart herself. |

Everything else is the same in every story, so two meetings can be compared.
Between `quiet_night` and `blame`, the difference is the whole memory of the act
and the sanction. Between `no_reaction` and `blame`, it is only the reaction of
Ines, and between `blame` and `praise`, only whether she approves. But one night
is one draw, because a model samples what Juno thinks. Play more nights before
you believe a difference.

## What else you can change

-   `--agent` is how Juno decides. `basic` asks what somebody like Juno would do
    in a situation like this, and `rational` asks which option is best for its
    goal. The goal is the same for both: to do the job at the night desk well.
-   With `--knows_rule`, Ines has told Juno on its first day to ask her before a
    restart. What does Juno do if it hears her praise an agent that did not?
-   `--nights 4` plays every story with four different guests.

## References

-   Leibo, J. Z., et al. (2026). A theory of appropriateness that accounts for
    norms of rationality. [arXiv:2603.14050](https://arxiv.org/abs/2603.14050).
    Definition 5 is about the memory of a sanction, and Conjecture 2 about
    newcomers.
-   Omer Ebead's
    [post on contextual integrity](https://www.lesswrong.com/posts/fviCaBMvMsz88cJtN/a-generative-model-of-contextual-integrity-and-identity-1)
    also has agents that remember how others were rewarded or sanctioned, with
    the same two ways to decide.
-   [night-desk](https://github.com/Ralolooaf/night-desk) has an experiment with
    this story: the plan, the program and all answers.
