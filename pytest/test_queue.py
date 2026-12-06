"""us queue: chains run in order, a failed step skips the rest of its chain only, bad lines are refused."""
import pytest

from evaluation import queue


def write(tmp_path, text):
    p = tmp_path / "q.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_chains_stop_at_a_failure_items_go_on(tmp_path):
    q = write(tmp_path, '- [exp engines --songs 3, exp engines --songs 15]\n'
                        '- tune --groups "note merging" --songs 15\n'
                        '- [rescore engines, exp engines --songs 15]\n')
    ran = []

    def runner(argv):
        ran.append(" ".join(argv))
        return 1 if argv[0] == "tune" or argv == ["exp", "engines", "--songs", "3"] else 0
    assert queue.run(q, str(tmp_path / "results"), runner=runner) == 1
    assert ran == ["exp engines --songs 3", "tune --groups note merging --songs 15", "rescore engines", "exp engines --songs 15"]
    summary = next((tmp_path / "results" / "queue").glob("*.md")).read_text()
    assert "skipped (an earlier step failed)" in summary and summary.count("| ok |") == 2


def test_a_stop_ends_the_queue(tmp_path):
    q = write(tmp_path, "- exp engines --songs 3\n- exp engines --songs 15\n")
    ran = []

    def runner(argv):
        ran.append(argv)
        raise KeyboardInterrupt
    assert queue.run(q, str(tmp_path), runner=runner) == 130 and len(ran) == 1


def test_only_long_runs_that_parse(tmp_path):
    with pytest.raises(SystemExit):
        queue.load(write(tmp_path, "- cache --clear\n"))
    with pytest.raises(SystemExit):
        queue.load(write(tmp_path, "- exp engines --no-such-flag\n"))
    assert queue.load(write(tmp_path, "- us exp engines --songs 3\n")) == [[["exp", "engines", "--songs", "3"]]]


def test_the_overnight_queue_is_valid(tmp_path):
    import os

    from evaluation import plan as plan_mod
    path = os.path.join(os.path.dirname(__file__), "..", "queues", "overnight.yaml")
    assert queue.run(path, str(tmp_path), dry=True, plan=plan_mod.load()) == 0


def test_names_the_plan_does_not_know_are_refused_before_anything_runs(tmp_path):
    from evaluation import plan as plan_mod
    p = plan_mod.load()
    for line in ('tune --groups "no such group"', 'exp no_such_experiment',
                 'tune --groups "segmentation with edges (ROSVOT)" --songs 3'):     # needs its --with
        with pytest.raises(SystemExit):
            queue.check(queue.load(write(tmp_path, f"- {line}\n")), p)
