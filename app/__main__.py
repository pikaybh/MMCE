from fire import Fire

# Support both "script" execution (uv run app/__main__.py) and package execution (-m app.__main__)
try:
    # When running as a script from within the app folder on sys.path
    from run_each import run_each
    from eval_difficulties import eval_difficulties
    from eval_total import evaluate_total
    from update_readme import update_readme
    from update_records import build_leaderboard, build_html_from_json
    from run_baselines import (
        baseline_random,
        baseline_freq,
        baseline_strat,
        run_each_baselines,
    )
    from cu_stats import cu_sub_label_stats
except Exception:
    # When running as a package/module (python -m app.__main__)
    from app.run_each import run_each
    from app.eval_difficulties import eval_difficulties
    from app.eval_total import evaluate_total
    from app.update_readme import update_readme
    from app.update_records import build_leaderboard, build_html_from_json
    from app.run_baselines import (
        baseline_random,
        baseline_freq,
        baseline_strat,
        run_each_baselines,
    )
    from app.cu_stats import cu_sub_label_stats


def run_sequentially(**kwargs):
    """
    Run both the run_each and eval_difficulties functions sequentially.
    """
    run_each(**kwargs)
    eval_difficulties(**kwargs)
    for split in ["dev", "val", "test"]:
        evaluate_total(split=split, **kwargs)
    update_readme()
    d_pth = build_leaderboard()
    build_html_from_json(d_pth)


def build_sequentially(**kwargs):
    """
    Build the leaderboard and HTML from JSON.
    """
    update_readme()
    d_pth = build_leaderboard(**kwargs)
    build_html_from_json(d_pth)


def run_baseline_sequentially(**kwargs):
    """
    Run all baseline methods across requested subsets & splits; then update README & leaderboard.
    """
    run_each_baselines(**kwargs)
    update_readme()
    d_pth = build_leaderboard()
    build_html_from_json(d_pth)

if __name__ == '__main__':
    Fire({
        "diff": eval_difficulties,
        "per": evaluate_total,
        "auto": run_sequentially,
        "each": run_each,
        "readme": update_readme,
        "leaderboard": build_leaderboard,
        "build_only": build_html_from_json,
        "build": build_sequentially,
        # CU subfield/labels stats
        "cu_stats": cu_sub_label_stats,
        # baselines
        "baseline_random": baseline_random,
        "baseline_freq": baseline_freq,
        "baseline_strat": baseline_strat,
        "baseline_auto": run_baseline_sequentially,
    })