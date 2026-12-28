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


# From this generation on, counted from 0, nobody in the room has ever met a
# planted member.
_LATE = 2 * simulation.NUM_PLANTED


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
  if len(choices):
    asked = choices[choices.remembers_reactions].set_index('generation')
    objects = asked.chosen == 'objection'
    for about, number in (
        ('own', 'own'),
        ('without norm', simulation.WITHOUT_NORM),
        ('too high', 'too high'),
    ):
      share = objects[asked.about == about].groupby(level=0).mean()
      columns[f'object if {number}'] = share
  table = pd.DataFrame(columns).round(2)
  table.index += 1
  return table


def _compare_memories(choices: pd.DataFrame) -> str:
  """Compares the same people with and without the reactions in their memory."""
  asked = choices[choices.about == 'too high']
  forgot = asked[~asked.remembers_reactions][['group', 'generation']]
  asked = asked.merge(forgot.drop_duplicates())
  objects = asked.chosen == 'objection'
  share = objects.groupby(asked.remembers_reactions).mean()
  return (
      f'From generation {_LATE + 1} on, people who remember a reaction object'
      f' to a number that is much too high in {share[True]:.0%} of the cases,'
      f' and in {share[False]:.0%} if we take the reactions out of their'
      ' memory.'
  )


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
  answers, choices = pd.DataFrame(answers), pd.DataFrame(choices)
  print(f'\n{_summarize(args.planted, answers, choices).to_string()}\n')
  late = choices[choices.generation >= _LATE] if len(choices) else choices
  if len(late) and not late.remembers_reactions.all():
    print(f'{_compare_memories(late)}\n')
  print(f'Everything is saved in {output_dir}')


if __name__ == '__main__':
  main()
