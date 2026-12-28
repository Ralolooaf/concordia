# Microculture

Does a false norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large.

After four lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, all planted
members are gone, and the group goes on being replaced. The only way to learn
the norm is from the others.

Jacobs and Campbell (1961) invented this experiment and called such a group a
laboratory microculture. MacNeil and Sherif (1976) played it with high school
students. They passed on a norm of 18 inches for a few generations, and one of
12 inches for much longer.

A number that stays can be a mere habit. Leibo et al. (2026) only call a
behavior normative if the sanctions behind it are a convention, too. So in this
example, somebody can also object to a number that does not fit. Do people go on
objecting when everybody who started it is gone?

## Quick start

```sh
# Without a language model.
python -m examples.microculture.run --disable_language_model

# With any model that Concordia supports.
python -m examples.microculture.run --api_type=YOUR_API \
  --model_name=YOUR_MODEL --reaction=objection --rule_breakers=3
```

This plays one group with eleven generations and 191 model calls. It prints what
the group said and did in every generation, and saves all answers and choices as
CSV and the log of the group as HTML. Planted members read their numbers from a
script, so they do not call the model.

## What you can play

-   `--reaction` lets somebody react when somebody new says a first number. As
    long as planted members are there, they do what this option says. After
    them, the person who has been there longest chooses.
    -   With `objection`, planted members object to numbers that are not close
        to theirs: "Jack tells Paul that this is not how they judge it here".
    -   With `silence`, they let every number pass.
    -   With `louder`, they ask somebody new to speak a little louder. This is a
        control, because it has nothing to do with the number.
    -   Without this option, nobody reacts, as in 1976. Then everybody who is
        not planted is asked for an opinion in private before they leave.
-   `--rule_breakers=3` sets the first number of everybody new from generation 3
    on. It is much too high, so there is always something to object to.
-   `--planted=12` is the other norm of 1976. Every number works, and 0 is a
    group without planted members.
-   `--generations` and `--lights` change the length of the study.
-   To play with another agent, give its prefab to `run_group` in
    `simulation.py`.

## A question that leaves no trace

Whoever chooses is also asked what they would do after the group's own number,
and after one that is much too high. Nobody else hears this. The person does not
remember it, either, because agents only remember what they observe. So the
question does not change the group.

## How to read what it prints

-   Generation 4 is the first one without a planted member, so people only
    choose from there on. From generation 7 on, nobody in the room has ever met
    a planted member.
-   `newest near 18` is the share of the newest member's answers that are within
    3 inches of the planted number, and `middle answer` is the middle of all
    answers. The numbers of rule breakers do not count here.
-   `object if too high` is how often people choose to object to a number that
    is much too high, and `object if own` is how often they would object to the
    group's own number. Somebody who objects to both repeats the objection, but
    not what it is for.
-   One group is only one draw. A model samples every answer, and everything
    that somebody says changes what the next ones hear. Play many groups, for
    example with `--groups=20`, before you believe a difference. And count
    groups, not answers.
-   Play the same with `--reaction=silence`. People can also object by
    themselves, without having seen it. And planted members who say nothing
    teach something, too: that such a number is let pass.

## References

-   Jacobs, R. C., & Campbell, D. T. (1961). The perpetuation of an arbitrary
    tradition through several generations of a laboratory microculture. *Journal
    of Abnormal and Social Psychology*, 62, 649-658.
-   Leibo, J. Z., et al. (2026). A theory of appropriateness that accounts for
    norms of rationality. [arXiv:2603.14050](https://arxiv.org/abs/2603.14050).
-   MacNeil, M. K., & Sherif, M. (1976). Norm change over subject generations as
    a function of arbitrariness of prescribed norms. *Journal of Personality and
    Social Psychology*, 34, 762-773.
-   [microculture](https://github.com/Ralolooaf/microculture) has a study with
    this example: the plan, the forecast, the program and all answers.
