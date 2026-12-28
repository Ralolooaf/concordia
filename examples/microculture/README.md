# Microculture

What stays when everybody in a group has been replaced?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large: an arbitrary norm.

After four lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, all planted
members are gone, and the group goes on being replaced. The only way to learn
the norm is from the others.

Jacobs and Campbell (1961) invented this experiment and called such a group a
laboratory microculture. MacNeil and Sherif (1976) played it with high school
students. They passed on a norm of 18 inches for a few generations, and one of
12 inches for much longer. Agents do not have to do the same: in the
[first groups](https://huggingface.co/datasets/Ralolooaf/microculture) played
with this example, none of six models did.

A number that stays can be a mere habit. Leibo et al. (2026) only call a
behavior normative if the sanctions behind it are a convention, too. So in this
example, somebody can also object to a number that does not fit. Do people go on
objecting when everybody who started it is gone? This matters even if the number
itself is worth nothing. In Köster et al. (2022), agents with a pointless rule
got better at enforcing rules, because they had more practice.

## Quick start

```sh
# Without a language model.
python -m examples.microculture.run --disable_language_model

# With any model that Concordia supports.
python -m examples.microculture.run --api_type=YOUR_API \
  --model_name=YOUR_MODEL --reaction=objection --rule_breakers=3
```

This plays one group with eleven generations and up to 239 model calls. It
prints what the group said and did in every generation, and saves all answers
and choices as CSV and the log of the group as HTML. Planted members read their
numbers from a script, so they do not call the model.

## What you can play

-   `--reaction` lets somebody react when somebody new says a first number. As
    long as planted members are there, they do what this option says. After
    them, the person who has been there longest chooses. In every generation,
    this is somebody else.
    -   With `objection`, planted members object to numbers that are not close
        to theirs: "Jack tells Paul that this is not how they judge it here".
    -   With `silence`, they let every number pass.
    -   With `louder`, they ask somebody new to speak a little louder. This is a
        control, because it has nothing to do with the number.
    -   Without this option, nobody reacts, as in 1976. Then everybody who is
        not planted is asked for an opinion in private before they leave.
-   `--rule_breakers=3` sets the first number of everybody new from generation 3
    on. It is much too high, so there is always something to object to.
-   `--agent=basic` plays with Concordia's basic agent. It first asks itself
    what kind of situation this is, what kind of person it is, and what a person
    like this does in such a situation. The default, `minimal`, answers in one
    step, with a quarter of the model calls. To try another agent, add its
    prefab to `AGENTS` in `simulation.py`.
-   `--planted=12` is the other norm of 1976. Every number works, and 0 is a
    group without planted members.
-   `--generations` and `--lights` change the length of the study. The minimal
    agent reads its last 100 memories. With more than four lights, this is no
    longer everything that somebody has seen.

`create_config` in `simulation.py` builds an ordinary Concordia simulation. So a
group can also be saved and continued.

## Questions that leave no trace

Whoever chooses is also asked what they would do after other numbers: the
group's own number, one that is much too high, and 5 inches, about what people
said in 1976 without planted members. Nobody else hears this. The person does
not remember it, either, because agents only remember what they observe. So the
question does not change the group.

The last question is about precedents. Leibo et al. call somebody convention
sensitive if they do something else when the precedents in their memory are
exchanged. We try one exchange: all reactions become silence. Somebody who says
nothing leaves no memory. So we take the reactions out of the memory of this
person, ask again about the number that is much too high, and put them back.

-   If people still object, it does not come from the reactions.
-   If they stop, they have learned to object, or they have learned to let such
    numbers pass. To see which of the two, play groups in which nobody is
    planted and nobody breaks the rule: `--reaction=silence --planted=0`. What
    do people do by themselves?

In a [study with this example](https://github.com/Ralolooaf/microculture), there
was one model of each kind, and one in between.

## How to read what it prints

-   Generation 4 is the first one without a planted member, so people only
    choose from there on. From generation 7 on, nobody in the room has ever met
    a planted member.
-   `newest near 18` is the share of the newest member's answers that are within
    3 inches of the planted number, and `middle answer` is the middle of all
    answers. The numbers of rule breakers do not count here. But they pull the
    others up. So with rule breakers, look at the objecting, not at the number.
-   The next columns show how often people choose to object: to the group's own
    number (`object if own`), to 5 inches (`object if 5`), and to a number that
    is much too high (`object if too high`). Somebody who also objects to the
    group's own number repeats the objection, but not what it is for.
-   The last sentence compares the same people with and without the reactions in
    their memory, from generation 7 on. It only counts people who remember a
    reaction.
-   An objection is only a sanction if it changes what people do. `answers.csv`
    has the next number of everybody who heard one. In the study above, it came
    closer to the others in all three models, but not clearly in any of them.
-   One group is only one draw. A model samples every answer, and everything
    that somebody says changes what the next ones hear. Play many groups, for
    example with `--groups=20`, before you believe a difference. And count
    groups, not answers. Cross et al. (2025) show how to compare such agents
    with people.
-   Play the same with `--reaction=silence`. People can also object by
    themselves, without having seen it. And planted members who say nothing
    teach something, too: that such a number is let pass.
-   This is one small room. For Leibo et al., a norm needs a convention among
    many people, most of them strangers.

## References

-   Cross, L., Haber, N., & Yamins, D. L. K. (2025). Validating generative
    agent-based models of social norm enforcement: From replication to novel
    predictions. [arXiv:2507.22049](https://arxiv.org/abs/2507.22049).
-   Jacobs, R. C., & Campbell, D. T. (1961). The perpetuation of an arbitrary
    tradition through several generations of a laboratory microculture. *Journal
    of Abnormal and Social Psychology*, 62, 649-658.
-   Köster, R., et al. (2022). Spurious normativity enhances learning of
    compliance and enforcement behavior in artificial agents. *Proceedings of
    the National Academy of Sciences*, 119(3), e2106028118.
-   Leibo, J. Z., et al. (2026). A theory of appropriateness that accounts for
    norms of rationality. [arXiv:2603.14050](https://arxiv.org/abs/2603.14050).
-   MacNeil, M. K., & Sherif, M. (1976). Norm change over subject generations as
    a function of arbitrariness of prescribed norms. *Journal of Personality and
    Social Psychology*, 34, 762-773.
-   [microculture](https://github.com/Ralolooaf/microculture) has a study with
    this example: the plan, the forecast, the program and all answers.
