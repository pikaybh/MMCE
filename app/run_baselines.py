from __future__ import annotations

"""Baseline execution module.

Exposes:
  - baseline_random
  - baseline_freq
  - baseline_strat
  - run_baseline_sequentially (runs all three and updates README/leaderboard)
"""

import os

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

from update_readme import update_readme
from update_records import build_leaderboard, build_html_from_json
from apis.make_baselines import RuleBasedAPI

from utils.logs import set_logger


logger = set_logger(__name__ + '.run_each_baselines')


def _init_api(locale: str, prompt: str, prompt_version: str, seed: int | None):
	return RuleBasedAPI(locale=locale, prompt=prompt, prompt_version=prompt_version, seed=seed)


def baseline_random(subset: str | None = None, split: str = "test", locale: str = "en", prompt: str = "mcqa", prompt_version: str = "latest", seed: int | None = None, calculate_difficulty: bool = False):
	api = _init_api(locale, prompt, prompt_version, seed)
	return api.random_choice(subset=subset, split=split, calculate_difficulty=calculate_difficulty)


def baseline_freq(subset: str | None = None, split: str = "test", locale: str = "en", prompt: str = "mcqa", prompt_version: str = "latest", seed: int | None = None, calculate_difficulty: bool = False):
	api = _init_api(locale, prompt, prompt_version, seed)
	return api.frequent_choice(subset=subset, split=split, calculate_difficulty=calculate_difficulty)


def baseline_strat(subset: str | None = None, split: str = "test", locale: str = "en", prompt: str = "mcqa", prompt_version: str = "latest", seed: int | None = None, calculate_difficulty: bool = False):
	api = _init_api(locale, prompt, prompt_version, seed)
	return api.stratified_random_choice(subset=subset, split=split, calculate_difficulty=calculate_difficulty)


def run_each_baselines(**kwargs):
	"""Run all baseline methods across requested subsets & splits; then update README & leaderboard.

	Args (kwargs):
		subset: str | None = None (all subsets if None)
		split: str = 'test' (ignored if splits provided; if neither given -> run dev,val,test)
		splits: optional comma-separated list (overrides split); if omitted AND split omitted -> defaults to dev,val,test
		max_workers: parallel workers per (subset, split) baseline trio
		override: bool = False (if False and result.json exists for a baseline, skip that baseline)
		locale/prompt/prompt_version/seed/calculate_difficulty: forwarded to RuleBasedAPI
	Returns:
		dict: Nested results index
	"""

	subset = kwargs.pop('subset', None)
	split = kwargs.pop('split', None)  # allow None to trigger all splits
	splits_arg = kwargs.pop('splits', None)
	max_workers = int(kwargs.pop('max_workers', 1)) or 1
	override = bool(kwargs.pop('override', False))
	calculate_difficulty = bool(kwargs.get('calculate_difficulty', False))
	seed = kwargs.get('seed', None)
	locale = kwargs.get('locale', 'en')
	prompt = kwargs.get('prompt', 'mcqa')
	prompt_version = kwargs.get('prompt_version', 'latest')

	api = _init_api(locale, prompt, prompt_version, seed)

	# Determine subsets
	subsets = api._all_subsets() if subset is None else [subset]

	# Determine splits precedence: splits_arg > split > default list
	if splits_arg:
		splits = [s.strip() for s in splits_arg.split(',') if s.strip()]
	elif split:
		splits = [split]
	else:
		splits = ["dev", "val", "test"]

	# Pre-compute total tasks for progress bar (each baseline per subset per split)
	baseline_tags = ["random_choice", "frequent_choice", "stratified_random_choice"]
	total_tasks = len(subsets) * len(splits) * len(baseline_tags)
	completed = 0

	def progress_bar():
		width = 40
		filled = int(width * completed / total_tasks) if total_tasks else width
		bar = '#' * filled + '-' * (width - filled)
		print(f"[{bar}] {completed}/{total_tasks} ({(completed/total_tasks*100 if total_tasks else 100):.1f}%)", end='\r')

	results_index: Dict[str, Dict[str, Any]] = {}
	for sp in splits:
		results_index[sp] = {}
		for sub in subsets:
			# Build skip map based on existing outputs
			base_dir = os.path.join(api.output_path, api.prompt_name, api.locale)
			def existing(tag: str) -> bool:
				result_path = os.path.join(base_dir, tag, sp, sub, 'result.json')
				return os.path.exists(result_path)

			def _wrap(fn, tag):
				if (not override) and existing(tag):
					return tag, {"skipped": True, "reason": "exists", "path": os.path.join(base_dir, tag, sp, sub)}
				return tag, fn()

			def _run_random():
				return _wrap(lambda: api.random_choice(subset=sub, split=sp, calculate_difficulty=calculate_difficulty), 'random_choice')

			def _run_freq():
				return _wrap(lambda: api.frequent_choice(subset=sub, split=sp, calculate_difficulty=calculate_difficulty), 'frequent_choice')

			def _run_strat():
				return _wrap(lambda: api.stratified_random_choice(subset=sub, split=sp, calculate_difficulty=calculate_difficulty), 'stratified_random_choice')

			runners = [_run_random, _run_freq, _run_strat]
			sub_result: Dict[str, Any] = {}
			if max_workers > 1:
				with ThreadPoolExecutor(max_workers=min(max_workers, len(runners))) as ex:
					fmap = {ex.submit(fn): fn for fn in runners}
					for fut in as_completed(fmap):
						try:
							tag, paths = fut.result()
							sub_result[tag] = paths
						except Exception as e:  # store errors instead of failing entire run
							name = fmap[fut].__name__
							sub_result[f"error_{name}"] = str(e)
						finally:
							completed += 1
							progress_bar()
			else:
				for fn in runners:
					try:
						tag, paths = fn()
						sub_result[tag] = paths
					except Exception as e:
						sub_result[f"error_{fn.__name__}"] = str(e)
					finally:
						completed += 1
						progress_bar()
			results_index[sp][sub] = sub_result

	# Final newline after progress bar
	print()
	return results_index


__all__ = [
	'baseline_random',
	'baseline_freq',
	'baseline_strat',
	'run_each_baselines'
]
