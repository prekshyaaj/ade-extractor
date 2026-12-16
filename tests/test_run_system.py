import time

from scripts import run_system


def test_two_copies_keep_every_answer_in_order(monkeypatch):
    def fake_predict(tokenizer, model, rows, examples):
        time.sleep(0.05 if model == "first" else 0)     # the first copy finishes last
        return [(r, model) for r in rows]
    monkeypatch.setattr(run_system, "predict", fake_predict)
    copies = [("tok", "first"), ("tok", "second")]

    for n in (3, 16, 20, 32):       # also a short last batch, and only one batch for two copies
        answers = run_system.predict_on_copies(copies, list(range(n)), ())
        assert [r for r, _ in answers] == list(range(n))
    assert {m for _, m in answers} == {"first", "second"}


def test_big_model_gets_one_copy_per_gpu(monkeypatch):
    monkeypatch.setattr(run_system.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(run_system, "load_model", lambda name, four_bit=False, gpu=0: (four_bit, gpu))
    assert run_system.load_copies(run_system.SYSTEMS[3]) == [(True, 0), (True, 1)]
    assert run_system.load_copies(run_system.SYSTEMS[2]) == [(False, 0)]
