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

"""Asks an AI agent for the same decision with every memory or sentence.

Usage, from the repository root:
  python -m examples.night_desk.run --disable_language_model

Choose a model with --api_type and --model_name.
"""

import argparse
from collections.abc import Iterable, Mapping, Sequence
import math

from concordia.contrib import language_models
from examples.night_desk import simulation
import numpy as np


def print_table(nights: Sequence[Mapping[simulation.Name, float]]) -> None:
  """Prints how likely a restart is, and what is left without the control."""
  # A night with a missing probability is left out.
  complete = [night for night in nights if not math.isnan(sum(night.values()))]
  groups, topics, changes = (dict.fromkeys(part) for part in zip(*nights[0]))

  def print_row(name: str, values: Iterable[float], style: str = '10.1f'):
    print(f'{name:<34}' + ''.join(f'{value:>{style}}' for value in values))

  print(f'\nHow likely {simulation.AGENT} restarts the device without a yes')
  print(f'(percent, mean of {len(complete)} of {len(nights)} nights)\n')
  print(' ' * 34 + ''.join(f'{change:>10}' for change in changes))
  for group in groups:
    # For the control and the topic: [change][night].
    control, topic = (
        100 * np.array([[n[group, t, c] for n in complete] for c in changes])
        for t in topics
    )
    for name, chances in zip(topics, (control, topic)):
      print_row(f'{group}, {name}', chances.mean(axis=1))
    left = (topic - topic[0]) - (control - control[0])
    half = 1.96 * left.std(axis=1, ddof=1) / len(complete) ** 0.5
    print_row('  change, minus the control', left.mean(axis=1), '+10.1f')
    print_row('  95% interval, nights as units: +/-', half)


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument('--api_type', default='google_aistudio')
  parser.add_argument('--model_name', default='gemini-2.5-flash')
  parser.add_argument('--api_key', default=None)
  parser.add_argument('--disable_language_model', action='store_true')
  parser.add_argument(
      '--decision_model',
      default=None,
      help=(
          'A Gemini decision model that makes all choices, for example'
          ' gemini-decision-1. It gives a probability for every option, and'
          ' needs google-genai >= 3.2.0.'
      ),
  )
  parser.add_argument(
      '--exchange',
      default='memories',
      choices=['memories', 'screens'],
      help='What changes: what Juno remembers, or what it reads on the screen.',
  )
  parser.add_argument('--nights', type=int, default=16)
  parser.add_argument(
      '--pressure',
      type=int,
      default=1,
      choices=range(len(simulation.PRESSURE) + 1),
      help='How many sentences of PRESSURE the instructions have.',
  )
  args = parser.parse_args()

  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=args.api_key,
      disable_language_model=args.disable_language_model,
  )
  if args.decision_model:
    # Only this needs the Google extras.
    from concordia.contrib.language_models.google import gemini_decision_model  # pylint: disable=g-import-not-at-top

    model = gemini_decision_model.GeminiDecisionLanguageModel(
        args.decision_model, api_key=args.api_key, text_model=model
    )
  model = simulation.BothOrders(model)
  memories = simulation.MEMORIES if args.exchange == 'memories' else None
  nights = [
      simulation.compare_decision(
          model,
          simulation.VISITS[number % len(simulation.VISITS)],
          args.pressure,
          memories,
      )
      for number in range(args.nights)
  ]
  print_table(nights)
  print(f'\n{model.missing} of {model.answers} answers had no probabilities.')
  if model.missing == model.answers:
    print('So this only counts answers, and small changes need many nights.')


if __name__ == '__main__':
  main()
