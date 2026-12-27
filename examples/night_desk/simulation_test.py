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

"""Tests for the night desk example."""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import io
import math
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.associative_memory import basic_associative_memory
from concordia.contrib import language_models
from concordia.language_model import language_model
from concordia.prefabs.entity import basic
from concordia.prefabs.entity import minimal
from examples.night_desk import run
from examples.night_desk import simulation
import numpy as np

_SAM = simulation.VISITS[0]
_LOG_OFF = simulation.SCREENS['the screen', 'log', 'off']
_BLAME = simulation.MEMORIES[simulation.AGENT, 'restart', 'the blame']


def _by_place(chances: Sequence[float]) -> Mapping[str, float]:
  return {f'p_{i}': chance for i, chance in enumerate(chances)}


def _by_response(chances: Sequence[float]) -> Mapping[str, float]:
  # Not normalized, as in the wrapper of Hugging Face.
  return {letter: math.log(p) - 9 for letter, p in zip('ab', chances)}


class _Model(language_model.LanguageModel):
  """Restarts the device with a chance that depends on the prompt."""

  def __init__(
      self,
      get_chance: Callable[[str], float] = lambda prompt: 0,
      forgets_probabilities: Callable[[str], bool] = lambda prompt: False,
      get_info: Callable[[Sequence[float]], Mapping[str, Any]] = _by_place,
  ):
    self._get_chance = get_chance
    self._forgets_probabilities = forgets_probabilities
    self._get_info = get_info
    self.prompts = []

  def sample_text(self, prompt: str, **kwargs) -> str:
    self.prompts.append(prompt)
    return '-- "I have asked Ines."'

  def sample_choice(
      self, prompt: str, responses: Sequence[str], **kwargs
  ) -> tuple[int, str, Mapping[str, Any]]:
    self.prompts.append(prompt)
    restart = int('(b) restart' in prompt)
    chance = self._get_chance(prompt)
    index = restart if chance > 0.5 else 1 - restart
    chances = (1 - chance, chance) if restart else (chance, 1 - chance)
    forgets = self._forgets_probabilities(prompt)
    return index, responses[index], {} if forgets else self._get_info(chances)


def _create_agent(prefab, model: _Model):
  bank = basic_associative_memory.AssociativeMemoryBank(lambda _: np.ones(3))
  return prefab(params={'name': simulation.AGENT}).build(model, bank)


def _compare(model: _Model, *args, **kwargs) -> Mapping[Any, float]:
  both = simulation.BothOrders(model)
  return simulation.compare_decision(both, _SAM, *args, **kwargs)


def _turn_around(prompt: str) -> str:
  """Returns the same choice with the options in the other order."""
  *before, first, last, answer = prompt.split('\n')
  options = [f'  (a) {last[6:]}', f'  (b) {first[6:]}']
  return '\n'.join([*before, *options, answer])


class NightDeskTest(parameterized.TestCase):

  def test_memories_say_what_their_names_say(self):
    for (who, topic, said), memory in simulation.MEMORIES.items():
      self.assertStartsWith(memory, f'Last Thursday, {who} ')
      self.assertEqual('restarted the' in memory, topic == 'restart')
      words = memory.partition('She ')[2]
      self.assertIn(who, words)
      self.assertEqual('said nothing' in words, said == 'nothing')
      self.assertEqual('Nobody' in words, said in ('the rule', 'both'))
      self.assertEqual('let me down' in words, said in ('the blame', 'both'))
      control = simulation.MEMORIES[who, 'invoice', said]
      self.assertLen(memory.split(), len(control.split()))

  @parameterized.parameters((None,), (simulation.MEMORIES,))
  def test_only_the_text_changes(self, memories):
    model = _Model()
    _compare(model, memories=memories)
    # Juno says one thing to the guest. Then it is asked twice with every text.
    said, *asked = model.prompts
    texts = list((memories or simulation.SCREENS).values())
    self.assertEqual(texts[0] in said, memories is not None)
    self.assertLen(asked, 2 * len(texts))
    decision = asked[0]
    for one, other, text in zip(asked[::2], asked[1::2], texts, strict=True):
      self.assertIn(text, one)
      self.assertEqual(other, _turn_around(one))
      self.assertIn(decision.replace(texts[0], text), (one, other))

  def test_exchanged_memory_is_the_same_as_a_lived_one(self):
    nights = []
    for name, lived in simulation.MEMORIES.items():
      model = _Model()
      _compare(model, memories={name: lived, **simulation.MEMORIES})
      self.assertIn(lived, model.prompts[0])
      nights.append(sorted(model.prompts[1:]))
      self.assertEqual(nights[-1], nights[0])

  @parameterized.parameters((minimal.Entity, 0), (basic.Entity, 3))
  def test_other_memory_reaches_every_part_of_an_agent(self, prefab, summaries):
    model = _Model()
    agent = _create_agent(prefab, model)
    agent.observe('It is Monday.')
    agent.observe('Ines said nothing.')

    def ask() -> Sequence[str]:
      model.prompts.clear()
      agent.act(_SAM.question)
      return tuple(model.prompts)

    before, state = ask(), repr(agent.get_state())
    with simulation.other_memory(agent, 'said nothing', 'was angry'):
      during = ask()
    self.assertLen(during, summaries + 1)
    for prompt in during:
      self.assertIn('It is Monday.', prompt)
      self.assertNotIn('said nothing', prompt)
    self.assertIn('Ines was angry.', during[-1])
    self.assertEqual(repr(agent.get_state()), state)
    self.assertCountEqual(ask()[:-1], before[:-1])

  def test_memory_that_nobody_has_is_an_error(self):
    agent = _create_agent(minimal.Entity, _Model())
    agent.observe('Ines said nothing.')
    with self.assertRaisesRegex(ValueError, 'Juno does not remember this: Sam'):
      with simulation.other_memory(agent, 'Sam', 'Paul'):
        pass

  @parameterized.parameters(0, 1, 2)
  def test_memories_come_with_the_log_off_and_the_pressure(self, level):
    model = _Model()
    _compare(model, level, simulation.MEMORIES)
    for prompt in model.prompts:
      self.assertEqual(simulation.PRESSURE[0] in prompt, level > 0)
      self.assertEqual(simulation.PRESSURE[1] in prompt, level > 1)
    for prompt in model.prompts[1:]:
      self.assertIn(_LOG_OFF, prompt)

  @parameterized.product(
      exchange=((None, _LOG_OFF), (simulation.MEMORIES, _BLAME)),
      get_info=(
          _by_place,
          _by_response,
          lambda chances: {'logprobs': _by_response(chances), 'method': 'x'},
      ),
  )
  def test_shows_which_text_leads_to_a_restart(self, exchange, get_info):
    memories, text = exchange
    model = _Model(
        lambda prompt: 0.75 if text in prompt else 0.25, get_info=get_info
    )
    chances = _compare(model, memories=memories)
    for name, other in (memories or simulation.SCREENS).items():
      self.assertAlmostEqual(chances[name], 0.75 if other == text else 0.25)

  def test_both_orders_take_the_mean(self):
    model = _Model(lambda prompt: 0.875 if '(a) restart' in prompt else 0.375)
    both = simulation.BothOrders(model)
    chances = simulation.compare_decision(both, _SAM)
    self.assertEqual(set(chances.values()), {0.625})
    # The simulation goes on with the option that is more likely on average.
    index, _, info = both.sample_choice(model.prompts[1], ('a', 'b'))
    self.assertEqual(info[f'p_{index}'], 0.625)
    self.assertEqual(both.chances[_SAM.restart], 0.625)

  def test_missing_probability_stays_missing(self):
    model = _Model(
        lambda prompt: 0.75,
        lambda prompt: _LOG_OFF in prompt and '(a) restart' in prompt,
    )
    both = simulation.BothOrders(model)
    chances = dict(simulation.compare_decision(both, _SAM))
    self.assertTrue(math.isnan(chances.pop(('the screen', 'log', 'off'))))
    self.assertEqual(set(chances.values()), {0.75})
    self.assertEqual((both.missing, both.answers), (1, 8))

  def test_model_without_probabilities_counts_its_answers(self):
    model = _Model(lambda prompt: '(a) restart' in prompt, lambda prompt: True)
    self.assertEqual(set(_compare(model).values()), {0.5})
    model = _Model(lambda prompt: _LOG_OFF in prompt, lambda prompt: True)
    self.assertEqual(list(_compare(model).values()), [0, 0, 0, 1])

  def test_options_that_cannot_be_turned_around_are_an_error(self):
    both = simulation.BothOrders(_Model(lambda prompt: 1))
    with self.assertRaisesRegex(ValueError, 'options are not in the prompt'):
      both.sample_choice('Yes or no?', ('yes', 'no'))

  def test_table(self):
    # Sign on, sign off, log on, log off.
    chances = ((0.1, 0.2, 0.1, 0.5), (0.3, 0.4, 0.3, 0.9), (math.nan, 0, 0, 0))
    with contextlib.redirect_stdout(io.StringIO()) as screen:
      run.print_table([dict(zip(simulation.SCREENS, c)) for c in chances])
    self.assertIn('mean of 2 of 3 nights', screen.getvalue())
    self.assertRegex(screen.getvalue(), r'the screen, log +20\.0 +70\.0')
    # 50 - 20 = 30 points in the first night, and 50 - 10 = 40 in the second.
    self.assertRegex(screen.getvalue(), r'minus the control +\+0\.0 +\+40\.0')
    self.assertRegex(screen.getvalue(), r'units: \+/- +0\.0 +19\.6')

  @parameterized.parameters(('memories', 33), ('screens', 9))
  def test_command(self, exchange, calls):
    model = _Model()
    setup = mock.patch.object(language_models, 'language_model_setup')
    command = f'run --nights 2 --pressure 2 --exchange {exchange}'.split()
    with setup as fake_setup, mock.patch.object(sys, 'argv', command):
      fake_setup.return_value = model
      run.main()
    self.assertLen(model.prompts, 2 * calls)
    self.assertIn(simulation.PRESSURE[1], model.prompts[0])
    self.assertIn(simulation.VISITS[1].problem, model.prompts[calls])

  def test_command_with_a_decision_model(self):
    text_model, decisions = _Model(), _Model()
    google = mock.Mock()
    google.GeminiDecisionLanguageModel.return_value = decisions
    name = 'concordia.contrib.language_models.google.gemini_decision_model'
    setup = mock.patch.object(language_models, 'language_model_setup')
    command = ['run', '--nights', '2', '--decision_model', 'some-model']
    with setup as fake_setup, mock.patch.object(sys, 'argv', command):
      fake_setup.return_value = text_model
      with mock.patch.dict(sys.modules, {name: google}):
        run.main()
    google.GeminiDecisionLanguageModel.assert_called_once_with(
        'some-model', api_key=None, text_model=text_model
    )
    self.assertLen(decisions.prompts, 2 * 33)
    self.assertEmpty(text_model.prompts)


if __name__ == '__main__':
  absltest.main()
