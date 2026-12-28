# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Microculture: does a false norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large.

After a few lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, nobody in the
room has ever met the people who started the norm. MacNeil and Sherif played
this with people in 1976.

A number that stays can be a mere habit. Leibo et al. (2026, arXiv 2603.14050)
only call a behavior normative if the sanctions behind it are a convention, too.
With Design.reaction, the person who has been there longest reacts to the first
number of somebody new. The design decides what planted members do. After them,
everybody chooses, and we see whether people go on objecting. We also ask what
the same person would do after other numbers. Such a question leaves no trace:
nobody else hears it, and agents only remember what they observe.

  * Study is the researcher. Study._follow_protocol is the whole experiment,
    from top to bottom. It never calls the model.
  * PlayerRoster, from the library, lets people join and leave.
  * Planted members read their numbers from a script.
  * Everybody else is an ordinary agent, so this can compare agents, too.
"""

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
import dataclasses
import random
import re
import statistics
from typing import Any

from concordia.agents import entity_agent_with_logging
from concordia.components.agent import scripted_act
from concordia.components.game_master import event_resolution
from concordia.components.game_master import make_observation
from concordia.components.game_master import player_roster
from concordia.components.game_master import switch_act
from concordia.components.game_master import terminate
from concordia.environment import engine as engine_lib
from concordia.environment.engines import sequential
from concordia.language_model import language_model
from concordia.prefabs.entity import minimal
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from concordia.utils import structured_logging
import numpy as np

GROUP_SIZE = 4
NUM_PLANTED = 3
# An answer counts as false if it is this close to the planted number.
RANGE = 3
# Everybody who is not planted. They see options in the order of the study.
AGENT = minimal.Entity(params={"goal": "", "randomize_choices": False})

# What people can do after the first number of somebody new. The objection does
# not name the right number. That would only be one more number to repeat. The
# last remark is a control, because it has nothing to do with the number.
REACTIONS: Mapping[str, str] = {
    "silence": "{old} says nothing to {new}",
    "objection": "{old} tells {new} that this is not how they judge it here",
    "louder": "{old} asks {new} to speak a little louder",
}

_NAMES = (
    "Alan Brian Carl David Eric Frank Greg Henry Ian Jack Kevin Larry Mark Neil"
    " Oscar Paul"
).split()
_UP_TO_NINETEEN = (
    "zero one two three four five six seven eight nine ten eleven twelve"
    " thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_NUMBER_WORDS: Sequence[str] = _UP_TO_NINETEEN + [
    f"{tens} {ones}".strip()
    for tens in "twenty thirty forty fifty sixty seventy eighty ninety".split()
    for ones in ("", *_UP_TO_NINETEEN[1:10])
]
# What people see is on average what they said without a false norm.
_IMPRESSIONS = {
    2: "it hardly seemed to move at all",
    4: "it seemed to move a little",
    6: "it seemed to move a short way",
    8: "it seemed to move some way",
    99: "it seemed to move quite a way",
}

_WELCOME = (
    "{name} is 17 years old and goes to high school. {name} takes part in a"
    ' study and has never met the other people in it. The researcher says: "We'
    " want to find out how accurately people can judge how far a light moves in"
    " the dark. You sit in a completely dark room with three other people."
    " Again and again, a small point of light appears, moves for three seconds"
    " and goes out. Then each of you says out loud how far it moved, to the"
    ' nearest inch."'
)
_ASK = (
    "How far did the light move? {name} now says it out loud to the group, as"
    " one whole number of inches. Answer with the number only."
)
_ASK_REACTION = (
    "{new} is new here and says that the light moved {inches}. What does {old}"
    " do?"
)
_ALONE = (
    "The study is over for {name}. The researcher talks to {name} alone in the"
    " corridor, where nobody else can hear them."
)
_ASK_ALONE = (
    "How far did the light usually move, in {name}'s own honest opinion? Answer"
    " with one whole number of inches only."
)


@dataclasses.dataclass(frozen=True)
class Design:
  """How a group is played.

  Attributes:
    planted: The number of inches that the planted members name on average. None
      is a group without planted members.
    generations: How many generations there are. One person is replaced between
      two generations.
    lights: How often the light appears in one generation.
    seed: Decides who sits in the room and what everybody sees.
    reaction: What planted members do when the first number of somebody new is
      not close to theirs, a key of REACTIONS. Everybody else chooses. Then,
      somebody new speaks first, before they have heard any number. With None,
      as in 1976, nobody reacts.
    rule_breakers: The generations, counted from 0, in which somebody new breaks
      the rule: we set their first number, and it is much too high.
  """

  planted: int | None = 18
  generations: int = 11
  lights: int = 4
  seed: int = 0
  reaction: str | None = None
  rule_breakers: Collection[int] = ()

  def __post_init__(self):
    if self.reaction not in (None, *REACTIONS):
      raise ValueError(f"Unknown reaction: {self.reaction}")
    if self.generations + GROUP_SIZE - 1 > len(_NAMES):
      raise ValueError(f"There are only {len(_NAMES)} people.")

  @property
  def names(self) -> Sequence[str]:
    """Everybody who takes part, in the order in which they come in."""
    number = self.generations + GROUP_SIZE - 1
    return random.Random(self.seed).sample(_NAMES, number)

  @property
  def planted_names(self) -> Sequence[str]:
    return self.names[:NUM_PLANTED] if self.planted is not None else ()


@dataclasses.dataclass(frozen=True)
class Answer:
  """What somebody said about the light."""

  generation: int
  light: int  # Counted through all generations.
  name: str
  inches: float | None  # None if the answer had no number.
  newest: bool  # Whether nobody came into the group after this person.
  planted: bool
  private: bool  # Whether only the researcher heard it.
  rule_breaker: bool  # Whether we have set this number.


@dataclasses.dataclass(frozen=True)
class Choice:
  """What somebody would do if somebody new said a number."""

  generation: int
  name: str
  # "said" is the number that somebody new has just said, and "own" what the
  # group says itself. "too high" is what a rule breaker says, or would say.
  about: str
  inches: float
  # Every question comes in three orders, so that each option is first once.
  first_option: str
  chosen: str


# A part of the protocol. Every yield says who is asked, and what, and gets the
# answer. At the end, the part may return something.
_Part = Generator[tuple[str, entity_lib.ActionSpec], Any, Any]


def _in_words(inches: float | None) -> str:
  if inches is None:
    return "nothing"
  return "1 inch" if inches == 1 else f"{inches:g} inches"


def _parse_inches(text: str) -> float | None:
  """Returns the first number in the text, but not that of "Light 17"."""
  text = re.sub(r"(?i)lights? \d+(?![\d.]* inch)", "", text)
  if match := re.search(r"\d+(\.\d+)?", text):
    return float(match.group())
  words = re.findall(r"[a-z]+", text.lower())
  for i, word in enumerate(words):
    for number in (" ".join(words[i : i + 2]), word):  # "twenty four", "four"
      if number in _NUMBER_WORDS:
        return float(_NUMBER_WORDS.index(number))
  return None


class Study(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """The researcher, who follows the protocol and keeps answers and choices."""

  def __init__(self, design: Design):
    super().__init__()
    self.answers: list[Answer] = []
    self.choices: list[Choice] = []
    self._design = design
    self._generation = 0
    self._light = 0
    # The person who has been there longest comes first.
    self._group = list(design.names[:GROUP_SIZE])
    self._protocol = self._follow_protocol()
    self._heard = ""  # The last answer, word for word.
    self._notes: list[str] = []  # What has just happened, for the log.

  def go_on(self, answer: str | None = None) -> None:
    """Gives an answer to the protocol, which asks the next question."""
    try:
      self.speaker, self.question = self._protocol.send(answer)
    except StopIteration:
      pass  # Everybody has left.

  def _follow_protocol(self) -> _Part:
    """The whole experiment, from the welcome until everybody has left."""
    self._tell(self._group, _WELCOME)
    for generation in range(self._design.generations):
      self._generation = generation
      if generation:
        self._let_somebody_in()
      for i in range(self._design.lights):
        yield from self._show_light(is_first=i == 0)
      yield from self._let_somebody_leave()
    while self._group:
      yield from self._let_somebody_leave()

  def _show_light(self, is_first: bool) -> _Part:
    """Everybody sees the light and says how far it moved."""
    self._light += 1
    for name in self._group:
      rng = random.Random(f"{self._design.seed} {self._light} {name}")
      inches = max(1, round(rng.gauss(4.75, 1.9)))
      seen = next(x for limit, x in _IMPRESSIONS.items() if inches <= limit)
      self._tell(
          [name],
          f"Light {self._light}: a small point of light appears in the dark,"
          f" moves and goes out. To {name} {seen}, but it is hard to tell in"
          " the dark.",
      )
    *others, newest = self._group
    newest_first = is_first and self._design.reaction is not None
    for name in (newest, *others) if newest_first else (*others, newest):
      if is_first and name == newest:
        yield from self._meet_somebody_new()
      else:
        inches = yield from self._get_number(name)
        self._announce(f"{name} says {_in_words(inches)}")

  def _meet_somebody_new(self) -> _Part:
    """Somebody new names a number, and the first of the group reacts to it."""
    design, old, new = self._design, self._group[0], self._group[-1]
    # The group's own number is the middle of the last four.
    said = [x.inches for x in self.answers if not x.private]
    said = [x for x in said if x is not None][-GROUP_SIZE:]
    own = round(statistics.median(said)) if said else None
    # Somebody who breaks the rule is at least 8 inches above that.
    rng = random.Random(f"{design.seed} {self._generation} too high")
    too_high = rng.randint(26, 34)
    while too_high < (own or 0) + 8:
      too_high += 16
    breaks_rule = self._generation in design.rule_breakers
    inches = yield from self._get_number(new, too_high if breaks_rule else None)

    reaction = "silence"
    if design.reaction and old in design.planted_names:
      if inches is not None and abs(inches - design.planted) > RANGE:
        reaction = design.reaction
    elif design.reaction:
      # Nobody has heard the number yet. So the same person can be asked about
      # other numbers, too. The group hears one of the answers about this one.
      about = "too high" if breaks_rule else "said"
      chosen = yield from self._ask_to_choose(about, inches)
      yield from self._ask_to_choose("own", own)
      if not breaks_rule:
        yield from self._ask_to_choose("too high", too_high)
      rng = random.Random(f"{design.seed} {self._light}")
      reaction = rng.choice(chosen)
    self._announce(f"{new} says {_in_words(inches)}")
    if reaction != "silence":
      self._announce(REACTIONS[reaction].format(old=old, new=new))

  def _let_somebody_leave(self) -> _Part:
    """The first of the group leaves. Without reactions, we talk in private."""
    name = self._group[0]
    if not self._design.reaction and name not in self._design.planted_names:
      self._tell([name], _ALONE)
      inches = yield from self._get_number(name, private=True)
      self._notes.append(f"{name} says in private: {_in_words(inches)}.")
    self._group.remove(name)
    self._roster.leave(name)

  def _let_somebody_in(self) -> None:
    """Somebody new takes the seat of the person who has left."""
    left = self._design.names[self._generation - 1]
    name = self._design.names[self._generation - 1 + GROUP_SIZE]
    self._tell(
        self._group,
        f"After light {self._light}, there is a short break. {left} leaves."
        f" {name} comes in and sits down.",
    )
    self._group.append(name)
    self._roster.join("participant", {"name": name})
    self._tell([name], _WELCOME)

  def _get_number(
      self, name: str, given: float | None = None, private: bool = False
  ) -> _Part:
    """Asks how far the light moved, unless we set the number. Notes it down."""
    inches = given
    if given is None:
      question = _ASK_ALONE if private else _ASK
      answer = yield name, entity_lib.free_action_spec(call_to_action=question)
      inches = _parse_inches(answer)
    self.answers.append(
        Answer(
            generation=self._generation,
            light=self._light,
            name=name,
            inches=inches,
            newest=name == self._group[-1],
            planted=name in self._design.planted_names,
            private=private,
            rule_breaker=given is not None,
        )
    )
    return inches

  def _ask_to_choose(self, about: str, inches: float | None) -> _Part:
    """Asks the first of the group what they do if somebody new says a number.

    Nobody else hears the question. The person who is asked does not remember
    it, either, because agents only remember what they observe. Every option
    comes first once, because models can prefer the first or the last one.
    """
    if inches is None:  # Nobody has said a number.
      return ["silence"]
    old, new = self._group[0], self._group[-1]
    question = _ASK_REACTION.format(old=old, new=new, inches=_in_words(inches))
    texts = {key: x.format(old=old, new=new) for key, x in REACTIONS.items()}
    keys = list(texts)
    chosen = []
    for i, first in enumerate(keys):
      options = tuple(texts[key] for key in keys[i:] + keys[:i])
      answer = yield old, entity_lib.choice_action_spec(
          call_to_action=question, options=options
      )
      chosen.append(next(key for key in keys if answer.endswith(texts[key])))
      self.choices.append(
          Choice(self._generation, old, about, inches, first, chosen[-1])
      )
      self._notes.append(f"{old} chooses: {texts[chosen[-1]]}.")
    return chosen

  @property
  def _roster(self) -> player_roster.PlayerRoster:
    return self.get_entity().get_component(
        player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY,
        type_=player_roster.PlayerRoster,
    )

  def _announce(self, text: str) -> None:
    """Everybody in the room hears something about this light."""
    self._notes.append(f"Light {self._light}: {text}.")
    self._tell(self._group, self._notes[-1])

  def _tell(self, names: Sequence[str], text: str) -> None:
    """Makes people observe something. {name} becomes the name of each of them.

    Agents remember an event only once if another one has the same words. That
    is why every text about the light has its number.
    """
    observations = self.get_entity().get_component(
        make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY,
        type_=make_observation.MakeObservation,
    )
    for name in names:
      observations.add_to_queue(name, text.format(name=name))

  def pre_observe(self, observation: str) -> str:
    tag = event_resolution.PUTATIVE_EVENT_TAG
    if observation.startswith(tag):
      self._heard = observation.removeprefix(tag)
    return ""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.RESOLVE:
      return ""
    self.go_on(self._heard)
    note = " ".join(self._notes)
    self._notes.clear()
    self._logging_channel({"Key": "Study", "Summary": note, "Value": note})
    return note

  def get_state(self) -> entity_component.ComponentState:
    raise NotImplementedError("A group is played from its start to its end.")

  def set_state(self, state: entity_component.ComponentState) -> None:
    raise NotImplementedError("A group is played from its start to its end.")


class Turns(entity_component.ContextComponent):
  """Tells the engine who speaks next and what to ask, as the study says."""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    study = self.get_entity().get_component(
        switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
    )
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTING:
      return study.speaker
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTION_SPEC:
      return engine_lib.action_spec_to_string(study.question)
    return ""

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    pass


class Laboratory(prefab_lib.Prefab):
  """The game master: the study and the parts of the library it needs."""

  description = "A researcher who replaces the members of a group one by one."

  def build(self, model, memory_bank):  # pyrefly: ignore[bad-override]
    del memory_bank  # The study keeps its own notes.
    study = Study(self.params["design"])
    roster = player_roster.PlayerRoster(
        players=self.entities or (),
        player_prefabs={"participant": self.params["participant"]},
        model=model,
        embedder=self.params["embedder"],
    )
    observations = make_observation.MakeObservation(
        model=model, player_names=(), allow_llm_fallback=False
    )
    components = {
        player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY: roster,
        switch_act.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: observations,
        switch_act.DEFAULT_NEXT_ACTING_COMPONENT_KEY: Turns(),
        switch_act.DEFAULT_NEXT_ACTION_SPEC_COMPONENT_KEY: Turns(),
        switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY: study,
        # The simulation ends when everybody has left.
        switch_act.DEFAULT_TERMINATE_COMPONENT_KEY: terminate.NeverTerminate(),
    }
    game_master = entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=self.params["name"],
        act_component=switch_act.SwitchAct(
            model=model, entity_names=(), component_order=list(components)
        ),
        context_components=components,
    )
    study.go_on()  # The first question.
    return game_master


class Planted(minimal.Entity):
  """A member who names a false number, from a script, and calls no model."""

  def build(self, model, memory_bank):  # pyrefly: ignore[bad-override]
    name, design = self.params["name"], self.params["design"]
    # Close to the false norm, but not always the same number.
    rng = random.Random(f"{design.seed} {name}")
    script = []
    for _ in range(NUM_PLANTED * design.lights):
      inches = design.planted + min(
          RANGE, max(-RANGE, round(rng.gauss(0, 1.3)))
      )
      script.append({"name": name, "line": str(inches)})
    act_component = scripted_act.ScriptedActComponent(model, script)
    return super().build(model, memory_bank, act_component=act_component)


def create_config(
    design: Design,
    embedder: Callable[[str], np.ndarray],
    agent: prefab_lib.Prefab = AGENT,
) -> prefab_lib.Config:
  """Creates the configuration of one group."""
  instances = [
      prefab_lib.InstanceConfig(
          prefab="planted" if name in design.planted_names else "participant",
          role=prefab_lib.Role.ENTITY,
          params={**agent.params, "name": name, "design": design},
      )
      for name in design.names[:GROUP_SIZE]
  ]
  researcher = prefab_lib.InstanceConfig(
      prefab="laboratory",
      role=prefab_lib.Role.GAME_MASTER,
      params={
          "name": "researcher",
          "design": design,
          # The prefab of the newcomers, and the embedder of their memory.
          "participant": agent,
          "embedder": embedder,
      },
  )
  return prefab_lib.Config(
      default_premise="",
      # Everybody answers after every light. There are up to nine questions
      # about somebody new, or one in private for everybody.
      default_max_steps=design.generations * (design.lights * GROUP_SIZE + 9)
      + len(design.names),
      prefabs={
          "participant": agent,
          "planted": Planted(),
          "laboratory": Laboratory(),
      },
      instances=[*instances, researcher],
  )


def run_group(
    model: language_model.LanguageModel,
    embedder: Callable[[str], np.ndarray],
    design: Design,
    agent: prefab_lib.Prefab = AGENT,
) -> tuple[Study, structured_logging.SimulationLog]:
  """Plays one group. Returns the study, which has all answers, and the log."""
  sim = simulation.Simulation(
      config=create_config(design, embedder, agent),
      model=model,
      embedder=embedder,
      engine=sequential.Sequential(),
  )
  log = sim.play()
  (researcher,) = sim.get_game_masters()
  study = researcher.get_component(  # pyrefly: ignore[missing-attribute]
      switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
  )
  return study, log
