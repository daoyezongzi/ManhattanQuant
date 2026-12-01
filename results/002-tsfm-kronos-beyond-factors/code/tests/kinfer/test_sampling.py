import numpy as np
import pandas as pd
import torch

from kinfer.sampling import PRED_LEN, SAMPLE_COUNT, draw_categorical, series_uniforms


def test_series_draws_repeat_and_follow_keys_across_batches():
    date = pd.Timestamp("2026-08-07")
    codes = ["sh.600000", "sz.000001"]
    first = series_uniforms(codes, date)
    repeated = series_uniforms(codes, date)
    reversed_batch = series_uniforms(codes[::-1], date)
    changed_date = series_uniforms(codes, date + pd.Timedelta(days=7))

    assert first.shape == (PRED_LEN, 2, 2, SAMPLE_COUNT)
    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(first, reversed_batch[:, :, ::-1])
    np.testing.assert_array_equal(first[:, :, :1], series_uniforms(codes[:1], date))
    assert not np.array_equal(first, changed_date)
    assert not np.array_equal(first[:, :, 0], first[:, :, 1])

    logits = torch.zeros((2, 64))
    first_tokens = draw_categorical(logits, torch.from_numpy(first[0, 0]))
    repeated_tokens = draw_categorical(logits, torch.from_numpy(repeated[0, 0]))
    assert torch.equal(first_tokens, repeated_tokens)
    assert first_tokens[0].unique().numel() > 1


def test_categorical_draws_keep_zero_probability_tokens_excluded():
    logits = torch.tensor([[-float("inf"), 0.0, 0.0, -float("inf")]])
    uniforms = torch.tensor([[0.25, 0.5, 0.75, 1.0]])
    assert torch.equal(draw_categorical(logits, uniforms), torch.tensor([[1, 1, 2, 2]]))
