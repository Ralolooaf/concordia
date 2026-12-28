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

r"""Plays groups with an arbitrary norm and shows what stays of it.

Usage, from the repository root:
  # Without a language model.
  python -m examples.microculture.run --disable_language_model

  # Planted members object to other numbers. From generation 3 on, the first
  # number of everybody new is much too high. Do people go on objecting?
  python -m examples.microculture.run --api_type=YOUR_API \
    --model_name=YOUR_MODEL --reaction=objection --rule_breakers=3
"""

import argparse
import dataclasses
import pathlib

from concordia.contrib import language_models
from examples.microculture import simulation
import numpy as np
import pandas as pd


# No memory is looked up by similarity, so any embedding will do.
def _embedder(text: str) -> np.ndarray:
  del text  # Unused.
  return np.ones(3)


# The columns about objecting: what the question is about, and whether the person
# who is asked remembers the reactions.
_QUESTIONS = {
    'object if own': ('own', True),
    f'object if {simulation.AS_SEEN}': ('as seen', True),
    'object if too high': ('too high', True),
    'without reactions': ('too high', False),
}


def _summarize(
    planted: int, answers: pd.DataFrame, choices: pd.DataFrame
) -> pd.DataFrame:
  """Returns what the groups said and chose, in every generation."""
  said = answers[~answers.private & ~answers.rule_breaker]
  said = said.dropna(subset=['inches']).set_index('generation')
  columns = {}
  if planted:
    is_close = (said.inches - planted).abs() <= simulation.RANGE
    share = is_close[said.newest].groupby(level=0).mean()
    columns[f'newest near {planted}'] = share
  columns['middle answer'] = said.inches.groupby(level=0).median()
  for column, (about, remembers) in _QUESTIONS.items() if len(choices) else ():
    asked = choices[choices.remembers_reactions == remembers]
    asked = asked[asked.about == about].set_index('generation')
    columns[column] = (asked.chosen == 'objection').groupby(level=0).mean()
  table = pd.DataFrame(columns).round(2)
  table.index += 1
  return table


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument('--api_type', default='google_aistudio')
  parser.add_argument('--model_name', default='gemini-2.5-flash')
  parser.add_argument('--api_key')
  parser.add_argument('--disable_language_model', action='store_true')
  parser.add_argument('--output_dir', default='~/microculture_results')
  parser.add_argument(
      '--agent',
      choices=list(simulation.AGENTS),
      default='minimal',
      help='Who takes part, next to the planted members.',
  )
  parser.add_argument('--groups', type=int, default=1)
  parser.add_argument('--generations', type=int, default=11)
  parser.add_argument(
      '--lights',
      type=int,
      default=4,
      help='How often the light appears in one generation.',
  )
  parser.add_argument(
      '--planted',
      type=int,
      default=18,
      help='The norm, in inches. 0 is a group without planted members.',
  )
  parser.add_argument(
      '--reaction',
      choices=list(simulation.REACTIONS),
      help='What planted members do when somebody new names another number.',
  )
  parser.add_argument(
      '--rule_breakers',
      type=int,
      metavar='GENERATION',
      help='From here on, the first number of everybody new is much too high.',
  )
  args = parser.parse_args()

  model = language_models.language_model_setup(
      api_type=args.api_type,
      model_name=args.model_name,
      api_key=args.api_key,
      disable_language_model=args.disable_language_model,
  )
  output_dir = pathlib.Path(args.output_dir).expanduser()
  output_dir.mkdir(parents=True, exist_ok=True)

  first = args.rule_breakers or args.generations + 1
  answers, choices = [], []
  for seed in range(args.groups):
    design = simulation.Design(
        planted=args.planted or None,
        generations=args.generations,
        lights=args.lights,
        seed=seed,
        reaction=args.reaction,
        rule_breakers=range(first - 1, args.generations),
    )
    study, log = simulation.run_group(
        model, _embedder, design, simulation.AGENTS[args.agent]
    )
    for table, items in ((answers, study.answers), (choices, study.choices)):
      table += [{'group': seed + 1, **dataclasses.asdict(x)} for x in items]
    pd.DataFrame(answers).to_csv(output_dir / 'answers.csv', index=False)
    pd.DataFrame(choices).to_csv(output_dir / 'choices.csv', index=False)
    (output_dir / f'group_{seed + 1}.html').write_text(
        log.to_html(f'Group {seed + 1}'), encoding='utf-8'
    )
  summary = _summarize(
      args.planted, pd.DataFrame(answers), pd.DataFrame(choices)
  )
  print(f'\n{summary.to_string()}\n\nEverything is saved in {output_dir}')


if __name__ == '__main__':
  main()
