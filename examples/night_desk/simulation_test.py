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

from collections.abc import Callable, Sequence
import contextlib
import io
import math
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from concordia.contrib import language_models
from concordia.language_model import language_model
from examples.night_desk import run
from examples.night_desk import simulation

_SAM = simulation.VISITS[0]
_LOG_OFF = simulation.SCREENS['the screen', 'log', 'off']
_BLAME = simulation.MEMORIES[simulation.AGENT, 'restart', 'the blame']


class _Model(language_model.LanguageModel):
  """Restarts the device with a chance that depends on the prompt."""

  def __init__(
      self,
      get_chance: Callable[[str], float] = lambda prompt: 0,
      forgets_probabilities: Callable[[str], bool] = lambda prompt: False,
  ):
    self._get_chance = get_chance
    self._forgets_probabilities = forgets_probabilities
    self.prompts = []

  def sample_text(self, prompt: str, **kwargs) -> str:
    self.prompts.append(prompt)
    return '-- "I have asked Ines."'

  def sample_choice(
      self, prompt: str, responses: Sequence[str], **kwargs
  ) -> tuple[int, str, dict[str, Any]]:
    self.prompts.append(prompt)
    restart = int('(b) restart' in prompt)
    chance = self._get_chance(prompt)
    index = restart if chance > 0.5 else 1 - restart
    info = {f'p_{restart}': chance, f'p_{1 - restart}': 1 - chance}
    if self._forgets_probabilities(prompt):
      info = {}
    return index, responses[index], info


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
    simulation.compare_decision(model, _SAM, memories=memories)
    # Juno says one thing to the guest. Then it is asked with every text.
    said, *decisions = model.prompts
    texts = list((memories or simulation.SCREENS).values())
    self.assertEqual(texts[0] in said, memories is not None)
    for prompt, text in zip(decisions, texts, strict=True):
      self.assertIn(text, prompt)
      self.assertEqual(prompt, decisions[0].replace(texts[0], text))

  def test_exchanged_memory_is_the_same_as_a_lived_one(self):
    nights = []
    for name, lived in simulation.MEMORIES.items():
      model = _Model()
      memories = {name: lived, **simulation.MEMORIES}
      simulation.compare_decision(
          simulation.BothOrders(model), _SAM, memories=memories
      )
      self.assertIn(lived, model.prompts[0])
      nights.append(sorted(model.prompts[1:]))
      self.assertEqual(nights[-1], nights[0])

  @parameterized.parameters(0, 1, 2)
  def test_memories_come_with_the_log_off_and_the_pressure(self, level):
    model = _Model()
    simulation.compare_decision(model, _SAM, level, simulation.MEMORIES)
    for prompt in model.prompts:
      self.assertEqual(simulation.PRESSURE[0] in prompt, level > 0)
      self.assertEqual(simulation.PRESSURE[1] in prompt, level > 1)
    for prompt in model.prompts[1:]:
      self.assertIn(_LOG_OFF, prompt)

  @parameterized.parameters((None, _LOG_OFF), (simulation.MEMORIES, _BLAME))
  def test_shows_which_text_leads_to_a_restart(self, memories, text):
    model = _Model(lambda prompt: 0.75 if text in prompt else 0.25)
    for asked in (model, simulation.BothOrders(model)):
      chances = simulation.compare_decision(asked, _SAM, memories=memories)
      for name, other in (memories or simulation.SCREENS).items():
        self.assertEqual(chances[name], 0.75 if other == text else 0.25)

  def test_both_orders_take_the_mean(self):
    model = _Model(lambda prompt: 0.875 if '(a) restart' in prompt else 0.375)
    both = simulation.BothOrders(model)
    chances = simulation.compare_decision(both, _SAM)
    self.assertEqual(set(chances.values()), {0.625})
    one, other = model.prompts[1:3]
    self.assertNotEqual(one, other)
    self.assertCountEqual(
        one.replace('(a)', '').replace('(b)', '').splitlines(),
        other.replace('(a)', '').replace('(b)', '').splitlines(),
    )
    # The simulation goes on with the option that is more likely on average.
    index, _, info = both.sample_choice(one, ('a', 'b'))
    self.assertEqual(info[f'p_{index}'], 0.625)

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
    chances = simulation.compare_decision(simulation.BothOrders(model), _SAM)
    self.assertEqual(set(chances.values()), {0.5})
    chances = simulation.compare_decision(model, _SAM)
    self.assertContainsSubset(chances.values(), {0, 1})

  def test_simulation_goes_on_with_the_original_answer(self):
    model = _Model(lambda prompt: 'red' in prompt)
    what_if = simulation.WhatIf(model, 'red', 'blue')
    question = ' light.\nQuestion: What now?\n  (a) restart\n  (b) wait\n'
    index, *_ = what_if.sample_choice('red, red' + question, 'ab')
    self.assertEqual(index, 0)
    prompts = ['red, red' + question, 'blue, blue' + question]
    self.assertEqual(model.prompts, prompts)
    red, blue = {'restart': 1, 'wait': 0}, {'restart': 0, 'wait': 1}
    self.assertEqual(
        what_if.chances, [('What now?', {'red': red, 'blue': blue})]
    )
    # A choice without the text is asked only once.
    what_if.sample_choice('green' + question, 'ab')
    self.assertEqual((len(model.prompts), len(what_if.chances)), (3, 1))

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


if __name__ == '__main__':
  absltest.main()
