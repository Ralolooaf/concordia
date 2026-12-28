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

"""Tests for the microculture simulation."""

import json
import re

from absl.testing import absltest
from absl.testing import parameterized
from concordia.language_model import language_model
from concordia.prefabs.simulation import generic
from examples.microculture import simulation
import numpy as np


class _FakeModel(language_model.LanguageModel):
  """Answers with functions of the prompt and remembers every prompt.

  The second function returns some words of the option that is chosen. Without
  it, the model takes the first option.
  """

  def __init__(self, answer, choose=lambda prompt: ''):
    self._answer, self._choose = answer, choose
    self.prompts, self.questions = [], []

  def sample_text(self, prompt, **kwargs):
    del kwargs  # Unused.
    self.prompts.append(prompt)
    return self._answer(prompt)

  def sample_choice(self, prompt, responses, **kwargs):
    del kwargs  # Unused.
    self.questions.append(prompt)
    options = re.findall(r'\n  \(\w\) (.+)', prompt)
    chosen = next(i for i, x in enumerate(options) if self._choose(prompt) in x)
    return chosen, responses[chosen], {}

  def get_remarks(self):
    """Returns every reaction that people heard right after an answer."""
    heard = r'says .+\n\[observation\] (Light \d+: \w+ (?:tells|asks) .+)'
    return set(re.findall(heard, '\n'.join(self.prompts)))


def _repeat_the_last_number(prompt):
  heard = re.findall(r'says (\d+) inch', prompt)
  return heard[-1] if heard else '5'


def _copy_the_last_remark(prompt):
  """Reacts like the last person who reacted, but never to 18 inches."""
  remarks = ['says nothing', 'not how they judge it here', 'a little louder']
  if 'moved 18 inches' in prompt:
    return remarks[0]
  return max(remarks, key=prompt.split('Question:')[0].rfind)


def _embedder(text):
  del text  # Unused.
  return np.ones(3)


def _play(model, agent='minimal', lights=2, **options):
  design = simulation.Design(lights=lights, **options)
  study, _ = simulation.run_group(
      model, _embedder, design, simulation.AGENTS[agent]
  )
  return design, study


class SimulationTest(parameterized.TestCase):

  @parameterized.product(agent=tuple(simulation.AGENTS), planted=(12, 18))
  def test_norm_outlives_the_planted_members(self, agent, planted):
    model = _FakeModel(_repeat_the_last_number)

    _, study = _play(model, agent, lights=1, planted=planted)

    self.assertTrue(all(abs(x.inches - planted) <= 3 for x in study.answers))
    # Planted members do not always say the same number.
    self.assertGreater(len({x.inches for x in study.answers if x.planted}), 1)

  @parameterized.parameters((None, 18), (None, None), ('silence', 18))
  def test_everybody_is_replaced_in_turn(self, reaction, planted):
    model = _FakeModel(_repeat_the_last_number)

    design, study = _play(
        model, generations=5, planted=planted, reaction=reaction
    )

    names, number = design.names, 3 if planted else 0
    expected = []
    for i in range(10):
      *old, new = names[i // 2 : i // 2 + 4]
      # With reactions, somebody new speaks first at the first light.
      for x in [new, *old] if reaction and i % 2 == 0 else [*old, new]:
        expected.append((i // 2, i + 1, x, x == new, x in names[:number]))
    said = [x for x in study.answers if not x.private]
    said = [(x.generation, x.light, x.name, x.newest, x.planted) for x in said]
    self.assertEqual(said, expected)
    self.assertLen(set(names), 8)
    # Without them, everybody else is asked in private before they leave.
    private = [x.name for x in study.answers if x.private]
    self.assertEqual(private, [] if reaction else names[number:])
    # Planted members call no model.
    self.assertLen(model.prompts, len(study.answers) - 4 * number)

  def test_people_only_know_what_was_said_while_they_were_there(self):
    model = _FakeModel(_repeat_the_last_number)

    design, _ = _play(model)

    # The first person who came after all planted members had left.
    prompts = [x for x in model.prompts if f'role of {design.names[6]}' in x]
    self.assertLen(prompts, 9)
    for light in range(1, 23):
      heard = re.findall(rf'Light {light}: \w+ says \d+ inch', prompts[-1])
      self.assertLen(heard, 4 if 7 <= light <= 14 else 0)
    self.assertIn('nobody else can hear them', prompts[-1])
    self.assertNotIn('in private', prompts[-1])

  @parameterized.parameters(
      ('17', 17),
      ('would say 4.5 inches', 4.5),
      ('says: Eighteen inches.', 18),
      ('says, "Twenty-four."', 24),
      ('thirty', 30),
      ('Light 17: 5 inches', 5),
      ('moves the light 35 inches', 35),
      ('says nothing again for Light 25', None),
  )
  def test_answer_becomes_a_number(self, text, inches):
    model = _FakeModel(lambda prompt: text)

    design, study = _play(model, planted=None, generations=1)

    self.assertEqual({x.inches for x in study.answers}, {inches})
    said = f'{inches} inches' if inches else 'nothing'
    self.assertIn(f'Light 1: {design.names[0]} says {said}.', model.prompts[1])

  @parameterized.parameters(('14', 3), ('15', 0), ('no idea', 0))
  def test_planted_members_only_object_to_other_numbers(self, answer, times):
    model = _FakeModel(lambda prompt: answer)

    design, _ = _play(model, generations=3, reaction='objection')

    remarks = {
        f'Light {2 * i + 1}: {design.names[i]} tells {design.names[i + 3]} that'
        ' this is not how they judge it here.'
        for i in range(times)
    }
    self.assertEqual(model.get_remarks(), remarks)
    self.assertEmpty(model.questions)

  @parameterized.parameters(*simulation.REACTIONS)
  def test_reaction_outlives_the_planted_members(self, reaction):
    # Somebody new says 5 inches, and later 18 like the others.
    model = _FakeModel(
        lambda prompt: '18' if re.search(r'says \d', prompt) else '5',
        _copy_the_last_remark,
    )

    design, study = _play(model, reaction=reaction)

    is_heard = reaction != 'silence'
    expected = {
        ('said', True, reaction),
        ('own', True, 'silence'),
        ('without norm', True, reaction),
        ('too high', True, reaction),
    }
    if is_heard:  # Otherwise, there is nothing to forget.
      expected.add(('too high', False, 'silence'))
    self.assertEqual(
        {(x.about, x.remembers_reactions, x.chosen) for x in study.choices},
        expected,
    )
    old, new = design.names[10], design.names[13]
    remark = simulation.REACTIONS[reaction].format(old=old, new=new)
    self.assertLen(model.get_remarks(), 11 * is_heard)
    for prompt in model.prompts[-4:]:  # Everybody hears the last one.
      self.assertEqual(f'Light 21: {remark}.' in prompt, is_heard)

  @parameterized.parameters(*simulation.AGENTS)
  def test_every_option_comes_first_once(self, agent):
    # This model always takes the first option.
    model = _FakeModel(lambda prompt: '9')

    _, study = _play(model, agent, reaction='silence')

    asked = [
        (x.generation, x.about, x.first_option)
        for x in study.choices
        if x.remembers_reactions
    ]
    self.assertEqual(
        asked,
        [
            (generation, about, option)
            for generation in range(3, 11)
            for about in ('said', 'own', 'without norm', 'too high')
            for option in simulation.REACTIONS
        ],
    )
    self.assertTrue(all(x.chosen == x.first_option for x in study.choices))
    # The group hears one of the three answers about what was said.
    remarks = model.get_remarks()
    self.assertLess(len(remarks), 8)  # Sometimes, nobody says anything.
    self.assertLen({x.split()[3] for x in remarks}, 2)

  def test_questions_about_somebody_new_leave_no_trace(self):
    # This model objects to numbers that nobody says.
    model = _FakeModel(
        lambda prompt: '18',
        lambda prompt: 'nothing' if 'moved 18' in prompt else 'not how',
    )

    _, study = _play(model, reaction='objection')

    objects_to = {x.about for x in study.choices if x.chosen == 'objection'}
    self.assertEqual(objects_to, {'without norm', 'too high'})
    self.assertEmpty(model.get_remarks())
    self.assertNotIn('is new here', '\n'.join(model.prompts))
    for question in model.questions:
      self.assertEqual(question.count('is new here'), 1)
      # Nobody has heard the new number yet. It would not fit the others.
      self.assertRegex(question, r'hard to tell in the dark\.\n+Question')

  def test_reactions_are_only_forgotten_for_one_question(self):
    model = _FakeModel(lambda prompt: '18', _copy_the_last_remark)

    design, study = _play(
        model, reaction='objection', rule_breakers=range(2, 11)
    )

    remark = re.compile(r'\[observation\] Light \d+: \w+ tells .+\n')
    asked = list(zip(study.choices, model.questions, strict=True))
    asked = [(x, text) for x, text in asked if x.about == 'too high']
    remembered = [text for x, text in asked if x.remembers_reactions]
    forgotten = [text for x, text in asked if not x.remembers_reactions]
    self.assertTrue(all(remark.search(text) for text in remembered))
    self.assertEqual([remark.sub('', x) for x in remembered], forgotten)
    # The last person who was asked has heard four remarks, and knows them all.
    prompts = [x for x in model.prompts if f'role of {design.names[10]}' in x]
    self.assertLen(remark.findall(prompts[-1]), 4)

  # After step 16, the researcher talks to somebody in private, and after step
  # 17 they have left. After step 26, somebody is asked without the reactions.
  @parameterized.parameters((None, 16), (None, 17), ('louder', 26))
  def test_group_goes_on_after_a_checkpoint(self, reaction, step):
    design = simulation.Design(generations=5, lights=1, reaction=reaction)

    def create_simulation():
      # Every answer depends on everything that this person remembers.
      return generic.Simulation(
          simulation.create_config(design, _embedder),
          _FakeModel(
              lambda prompt: str(prompt.count('[observation]')),
              lambda prompt: ('says', 'asks')[prompt.count('[obs') % 2],
          ),
          _embedder,
      )

    first, second, checkpoints = create_simulation(), create_simulation(), []
    first.play(get_state_callback=checkpoints.append)
    second.load_from_checkpoint(json.loads(json.dumps(checkpoints[step - 1])))
    second.play()

    expected, study = simulation.get_study(first), simulation.get_study(second)
    self.assertEqual(study.answers, expected.answers)
    self.assertEqual(study.choices, expected.choices)
    self.assertEmpty(second.get_entities())

  @parameterized.parameters(
      ((2, 7, 9, 40), 12, 8, range(26, 35)),
      ((2, 8, 10, 40), 'no idea', 9, range(26, 35)),
      ((19, 24, 24, 90), 24, 24, (32, 33, 34, *range(42, 48))),
  )
  def test_numbers_that_we_ask_about(self, said, new, own, too_high):
    seen = set()
    for seed in range(6):
      answers = iter([20] * 8 + [*said, new, 9, 9, 9])
      model = _FakeModel(lambda prompt, x=answers: str(next(x)))
      options = dict(planted=None, generations=4, reaction='silence')
      _, study = _play(model, lights=1, seed=seed, **options)
      asked = {x.about: x.inches for x in study.choices if x.generation == 3}
      self.assertEqual(asked.pop('said', 'no idea'), new)
      self.assertEqual(asked['own'], own)
      seen.add(asked['too high'])
    self.assertContainsSubset(seen, too_high)
    self.assertGreater(len(seen), 2)

  def test_rule_breakers_do_not_choose_their_first_number(self):
    model = _FakeModel(lambda prompt: '18', _copy_the_last_remark)

    _, study = _play(model, reaction='objection', rule_breakers=(2, 4, 5))

    found = {x.generation: x.inches for x in study.answers if x.rule_breaker}
    self.assertEqual(list(found), [2, 4, 5])
    self.assertTrue(all(26 <= x <= 34 for x in found.values()))
    self.assertLen(model.prompts, 11 * 8 - 12 - 3)
    for generation in range(3, 11):
      asked = [x.about for x in study.choices if x.generation == generation]
      expected = ['own', 'without norm', 'too high']
      if generation not in found:
        expected.append('said')
      if generation <= 5 + 3:  # Later, nobody has seen a reaction any more.
        expected.append('too high')
      self.assertCountEqual(asked, 3 * expected)
    # A planted member objects to the first one, and others to the next two.
    self.assertLen(model.get_remarks(), 3)

  def test_opinions_in_private_are_not_those_of_the_group(self):
    # Before the rule breaker, people say 10, 10, 40 and 40, and 90 in private.
    answers = iter([20] * 23 + [10, 90, 10, 40, 40] + [20] * 9)
    model = _FakeModel(lambda prompt: str(next(answers)))
    options = dict(planted=None, generations=6, rule_breakers=(5,))

    _, study = _play(model, lights=1, **options)

    (too_high,) = [x.inches for x in study.answers if x.rule_breaker]
    self.assertBetween(too_high, 25 + 8, 48)

  def test_design_is_checked(self):
    with self.assertRaisesRegex(ValueError, 'There are only 16 people'):
      simulation.Design(generations=14)
    with self.assertRaisesRegex(ValueError, 'Unknown reaction: applause'):
      simulation.Design(reaction='applause')


if __name__ == '__main__':
  absltest.main()
