import os, random, collections
from typing import Dict, List, Tuple

from models import APIBase
from utils.logs import set_logger
from utils.eval import evaluate, evaluate_difficulties, parse_multi_choice_response
from utils.ds import call_features
from datasets import load_dataset

logger = set_logger(__name__)


class RuleBasedAPI(APIBase):
    """Baseline rule-based predictors for MCQA.

    Exposes three baseline inference strategies:
      - random_choice: Uniform over options per question.
      - frequent_choice: Pick single most frequent option (A/B/C/..) across dataset.
      - stratified_random_choice: Weighted sampling using per-option frequency, stratified by number of options per question.
    """

    def __init__(self, *args, seed: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._seed = seed if seed is not None else int(os.getenv("BASELINE_SEED", 42))
        random.seed(self._seed)
        logger.info(f"RuleBasedAPI initialized with seed={self._seed}")

    # ------------- Core dataset loading (reuse APIBase style) -------------
    def _load_split(self, subset: str, split: str):
        return load_dataset(
            path=self.ds_path,
            name=subset,
            split=split,
            cache_dir=self.ds_cache_path,
            verification_mode="no_checks",
            features=call_features(subset),
        )

    def _all_subsets(self) -> List[str]:
        from datasets import get_dataset_config_names
        if not self.ds_path:
            raise ValueError("DS_PATH not set; cannot enumerate subsets.")
        subsets = get_dataset_config_names(self.ds_path)
        if not subsets:
            raise ValueError("No dataset config names found for given DS_PATH.")
        logger.info(f"[baseline] auto-detected subsets: {subsets}")
        return subsets

    # ------------- Utility helpers -------------
    @staticmethod
    def _extract_option_mapping(sample, locale: str, subset: str) -> Dict[str, str]:
        if subset == "Standard_Nomenclature":
            raw = sample['options']
        else:
            raw = sample[f'{locale}_options']
        if isinstance(raw, list):
            option_list = raw
        else:
            import json as _json
            option_list = _json.loads(raw)
        return {chr(65 + i): opt for i, opt in enumerate(option_list)}

    @staticmethod
    def _count_options(option_dict: Dict[str, str]) -> int:
        return len(option_dict)

    # ------------- Baseline strategies -------------
    def random_choice(self, subset: str | None, split: str, override: bool = False, calculate_difficulty: bool = False):
        """Uniform random choice per sample.

        If subset is None: run across all dataset configs and return mapping {subset: paths}.
        """
        subsets = [subset] if subset else self._all_subsets()
        aggregate = {}
        for sub in subsets:
            ds = self._load_split(sub, split)
            results = []
            for sample in ds:
                options = self._extract_option_mapping(sample, self.locale, sub)
                choice = random.choice(list(options.keys()))
                handler = {
                    'id': sample['id'],
                    'question_type': sample['question_type'],
                    'question': sample[f'{self.locale}_question'] if sub != 'Standard_Nomenclature' else sample['question'],
                    'options': options,
                    'ground_truth': {'answer': {sample['answer_key']: sample[f'{self.locale}_answer'] if sub != 'Standard_Nomenclature' else sample['answer']}, 'explanation': sample.get(f'{self.locale}_explanation', '') if sub != 'Standard_Nomenclature' else sample.get('explanation', '')},
                    'model_answer': choice,
                }
                handler['parsed_pred'] = choice
                results.append(handler)
            aggregate[sub] = self._finalize_baseline(results, sub, split, 'random_choice', calculate_difficulty)
        return aggregate if len(aggregate) > 1 else next(iter(aggregate.values()))

    def frequent_choice(self, subset: str | None, split: str, override: bool = False, calculate_difficulty: bool = False):
        """Pick the single most frequent option label across the dataset (by gold answers).

        If subset is None: run across all dataset configs.
        """
        subsets = [subset] if subset else self._all_subsets()
        aggregate = {}
        for sub in subsets:
            ds = self._load_split(sub, split)
            freq = collections.Counter()
            cache = []
            for sample in ds:
                answer_key = sample['answer_key']
                freq.update([answer_key])
                cache.append(sample)
            if not freq:
                raise ValueError("Empty dataset for frequent_choice baseline.")
            dominant, _ = freq.most_common(1)[0]
            logger.info(f"[frequent_choice] subset={sub} split={split} dominant={dominant} count={freq[dominant]}")
            results = []
            for sample in cache:
                options = self._extract_option_mapping(sample, self.locale, sub)
                handler = {
                    'id': sample['id'],
                    'question_type': sample['question_type'],
                    'question': sample[f'{self.locale}_question'] if sub != 'Standard_Nomenclature' else sample['question'],
                    'options': options,
                    'ground_truth': {'answer': {sample['answer_key']: sample[f'{self.locale}_answer'] if sub != 'Standard_Nomenclature' else sample['answer']}, 'explanation': sample.get(f'{self.locale}_explanation', '') if sub != 'Standard_Nomenclature' else sample.get('explanation', '')},
                    'model_answer': dominant,
                }
                handler['parsed_pred'] = dominant
                results.append(handler)
            aggregate[sub] = self._finalize_baseline(results, sub, split, 'frequent_choice', calculate_difficulty)
        return aggregate if len(aggregate) > 1 else next(iter(aggregate.values()))

    def stratified_random_choice(self, subset: str | None, split: str, override: bool = False, calculate_difficulty: bool = False):
        """Weighted random choice based on per-option empirical frequencies, stratified by option-count.

        If subset is None: run across all dataset configs.
        """
        subsets = [subset] if subset else self._all_subsets()
        aggregate = {}
        for sub in subsets:
            ds = self._load_split(sub, split)
            by_k: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
            cache = []
            for sample in ds:
                options = self._extract_option_mapping(sample, self.locale, sub)
                k = self._count_options(options)
                by_k[k].update([sample['answer_key']])
                cache.append(sample)
            prob_tables: Dict[int, List[Tuple[str, float]]] = {}
            for k, counter in by_k.items():
                total = sum(counter.values())
                probs = [(label, counter[label] / total) for label in sorted(counter.keys())]
                prob_tables[k] = probs
                logger.info(f"[stratified_random_choice] subset={sub} split={split} k={k} prob_table={probs}")
            results = []
            for sample in cache:
                options = self._extract_option_mapping(sample, self.locale, sub)
                k = self._count_options(options)
                table = prob_tables[k]
                labels, weights = zip(*table)
                r = random.random()
                cum = 0.0
                chosen = labels[-1]
                for lbl, w in zip(labels, weights):
                    cum += w
                    if r <= cum:
                        chosen = lbl
                        break
                handler = {
                    'id': sample['id'],
                    'question_type': sample['question_type'],
                    'question': sample[f'{self.locale}_question'] if sub != 'Standard_Nomenclature' else sample['question'],
                    'options': options,
                    'ground_truth': {'answer': {sample['answer_key']: sample[f'{self.locale}_answer'] if sub != 'Standard_Nomenclature' else sample['answer']}, 'explanation': sample.get(f'{self.locale}_explanation', '') if sub != 'Standard_Nomenclature' else sample.get('explanation', '')},
                    'model_answer': chosen,
                }
                handler['parsed_pred'] = chosen
                results.append(handler)
            aggregate[sub] = self._finalize_baseline(results, sub, split, 'stratified_random_choice', calculate_difficulty)
        return aggregate if len(aggregate) > 1 else next(iter(aggregate.values()))

    # ------------- Finalization -------------
    def _finalize_baseline(self, results: List[dict], subset: str, split: str, tag: str, calculate_difficulty: bool):
        output_dir = os.path.join(self.output_path, self.prompt_name, self.locale, tag, split, subset)
        os.makedirs(output_dir, exist_ok=True)
        from utils.data import save_json
        output_file = os.path.join(output_dir, 'output.json')
        eval_file = os.path.join(output_dir, 'evaluation.json')
        result_file = os.path.join(output_dir, 'result.json')

        # Evaluate
        judge_dict, metric_dict = evaluate(results)
        for r in results:
            r.update({'judge': judge_dict[r['id']]['judge']})
        if calculate_difficulty:
            metric_dict.update({'difficulties': evaluate_difficulties(judge_dict)})

        save_json(output_file, results)
        save_json(eval_file, judge_dict)
        save_json(result_file, metric_dict)
        logger.info(f"Baseline '{tag}' saved: output={output_file}")
        return {
            'evaluation': eval_file,
            'output': output_file,
            'result': result_file
        }

__all__ = ["RuleBasedAPI"]