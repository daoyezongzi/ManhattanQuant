import json
import os
from datetime import date
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline


OUT = Path(__file__).resolve().parent / "out"
DAILY = Path(os.environ["PLUTUS_ROOT"]) / "finData" / "cn_ashare" / "daily"
MODEL = "amazon/chronos-bolt-small"
MODEL_REVISION = "772f3d25d38aec6d914c8949dab4462e2d46f5d8"
CONTEXT_LENGTH = 64
MIN_CONTEXT = 61
HORIZON = 5
BATCH_SIZE = 32
SAMPLE_STOCKS = 100
INFERENCE_REPEATS = 5
TRAIN_BATCHES_PER_DATE = 6
SEED = 42
LAMBDA = 0.01
INFERENCE_DATES = tuple(date.fromisoformat(day) for day in (
    "2026-07-24", "2026-07-31", "2026-08-07",
))


def read_history(start_year, cutoff):
    history = pd.concat([
        pd.read_parquet(
            DAILY / f"{year}.parquet",
            columns=["trade_date", "ticker", "close", "adj_factor", "is_suspended"],
            filters=[("trade_date", "<=", cutoff)],
        )
        for year in range(start_year, cutoff.year + 1)
    ], ignore_index=True)
    close = history["close"]
    factor = history["adj_factor"]
    valid = ~history["is_suspended"] & np.isfinite(close) & (close > 0)
    valid &= np.isfinite(factor) & (factor > 0)
    history = history.loc[valid, ["trade_date", "ticker"]].copy()
    history["adjusted_close"] = close[valid] * factor[valid]
    return history.sort_values("trade_date")


def histories_at(history, cutoff):
    current = history["trade_date"].eq(cutoff)
    keep = history["trade_date"].le(cutoff) & history["ticker"].isin(history.loc[current, "ticker"])
    grouped = history.loc[keep].groupby("ticker", sort=False)
    recent = grouped.tail(CONTEXT_LENGTH)
    eligible = grouped.size().loc[lambda size: size >= MIN_CONTEXT].index
    return recent.loc[recent["ticker"].isin(eligible)]


def contexts(history, tickers):
    result = np.full((len(tickers), CONTEXT_LENGTH), np.nan, dtype=np.float32)
    prices = history.loc[history["ticker"].isin(tickers)].groupby("ticker")["adjusted_close"]
    ordered = prices.agg(list).reindex(tickers)
    for row, values in enumerate(ordered):
        values = np.asarray(values)
        result[row, -len(values):] = values / values[-1]
    assert np.isfinite(result[:, -MIN_CONTEXT:]).all()
    return torch.from_numpy(result)


def time_inference(pipeline, inputs):
    latencies = []
    for _ in range(INFERENCE_REPEATS + 1):
        torch.cuda.synchronize()
        start = perf_counter()
        forecasts = []
        for one_date in inputs:
            for batch in one_date.split(BATCH_SIZE):
                forecasts.append(pipeline.predict(batch, prediction_length=HORIZON))
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
        assert sum(len(batch) for batch in forecasts) == len(inputs) * SAMPLE_STOCKS
        assert all(output.shape[-1] == HORIZON and torch.isfinite(output).all() for output in forecasts)
    return latencies[1:]


def time_training(model, inputs):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    median_index = model.chronos_config.quantiles.index(0.5)

    def step(cpu_context):
        context = cpu_context.to("cuda")
        # 计时标签是输入窗口内已经观测的历史收益。
        historical = context[:, -1] / context[:, -1 - HORIZON] - 1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            quantiles = model(context=context).quantile_preds
        predicted = quantiles[:, median_index, HORIZON - 1].float() / context[:, -1] - 1
        pred_centered = predicted - predicted.mean()
        hist_centered = historical - historical.mean()
        corr = torch.dot(pred_centered, hist_centered) / (
            pred_centered.norm() * hist_centered.norm()
        ).clamp_min(1e-12)
        loss = (predicted - historical).square().mean() + LAMBDA * (1 - corr)
        loss.backward()
        optimizer.step()
        return loss.detach()

    for batch in inputs[0].split(BATCH_SIZE)[:3]:
        step(batch)
    torch.cuda.synchronize()
    times = []
    losses = []
    for one_date in inputs:
        start = perf_counter()
        for batch in one_date.split(BATCH_SIZE):
            losses.append(step(batch))
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    assert torch.isfinite(torch.stack(losses)).all()
    return times


def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    market = pd.read_csv(OUT / "coverage_weekly.csv", parse_dates=["trade_date"])
    market_counts = market.loc[market["week_last_session"], "eligible"]
    training_counts = market.loc[market["train_origin"], "eligible"]
    start = perf_counter()
    inference_history = read_history(INFERENCE_DATES[0].year - 1, INFERENCE_DATES[-1])
    snapshots = [histories_at(inference_history, cutoff) for cutoff in INFERENCE_DATES]
    common = sorted(set.intersection(*(set(frame["ticker"]) for frame in snapshots)))
    tickers = rng.choice(common, size=SAMPLE_STOCKS, replace=False)
    inference_inputs = [contexts(frame, tickers) for frame in snapshots]
    inference_prep_seconds = perf_counter() - start
    del inference_history, snapshots

    start = perf_counter()
    eligible_dates = market.loc[market["train_origin"] & market["eligible"].gt(0), "trade_date"]
    train_dates = eligible_dates.iloc[np.linspace(0, len(eligible_dates) - 1, 12, dtype=int)].dt.date
    train_history = read_history(2019, train_dates.max())
    train_inputs = []
    for cutoff in train_dates:
        snapshot = histories_at(train_history, cutoff)
        tickers = rng.choice(sorted(snapshot["ticker"].unique()), BATCH_SIZE * TRAIN_BATCHES_PER_DATE, replace=False)
        train_inputs.append(contexts(snapshot, tickers))
    training_prep_seconds = perf_counter() - start
    del train_history

    cache = OUT / "hf_cache" / "hub"
    pipeline = BaseChronosPipeline.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        device_map="cuda",
        dtype=torch.float32,
        cache_dir=cache,
        local_files_only=True,
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seconds = time_inference(pipeline, inference_inputs)
    inference_peak_mib = torch.cuda.max_memory_allocated() / 2**20

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    training_times = time_training(pipeline.model, train_inputs)
    training_peak_mib = torch.cuda.max_memory_allocated() / 2**20

    training_batches = int(((training_counts + BATCH_SIZE - 1) // BATCH_SIZE).sum())
    inference_batches = int(((market_counts + BATCH_SIZE - 1) // BATCH_SIZE).sum())
    calendar_weeks = len(pd.date_range("2019-01-01", "2026-12-31", freq="W-FRI"))
    nominal_count = 5000 * calendar_weeks
    infer_examples = len(inference_inputs) * SAMPLE_STOCKS
    infer_batches = len(inference_inputs) * ((SAMPLE_STOCKS + BATCH_SIZE - 1) // BATCH_SIZE)
    train_steps = len(train_inputs) * TRAIN_BATCHES_PER_DATE
    result = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "chronos": version("chronos-forecasting"),
        "transformers": version("transformers"),
        "weight_dtype": "float32",
        "autocast_dtype": "bfloat16",
        "model_parameters": sum(param.numel() for param in pipeline.model.parameters()),
        "context_length": CONTEXT_LENGTH,
        "minimum_observations": MIN_CONTEXT,
        "horizon": HORIZON,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "inference_dates": [day.isoformat() for day in INFERENCE_DATES],
        "inference_stocks": SAMPLE_STOCKS,
        "inference_examples_per_pass": infer_examples,
        "inference_batches_per_pass": infer_batches,
        "inference_seconds_each": seconds,
        "inference_median_seconds": median(seconds),
        "inference_examples_per_second": infer_examples / median(seconds),
        "inference_prep_seconds": inference_prep_seconds,
        "inference_peak_mib": inference_peak_mib,
        "nominal_market_weeks": calendar_weeks,
        "nominal_market_stocks": nominal_count // calendar_weeks,
        "nominal_inference_examples": nominal_count,
        "nominal_inference_gpu_hours": nominal_count * median(seconds) / infer_examples / 3600,
        "eligible_inference_examples": int(market_counts.sum()),
        "eligible_inference_batches": inference_batches,
        "eligible_inference_gpu_hours": int(market_counts.sum()) * median(seconds) / infer_examples / 3600,
        "training_dates": [day.isoformat() for day in train_dates],
        "training_lambda": LAMBDA,
        "training_batches_per_date": TRAIN_BATCHES_PER_DATE,
        "training_batches_measured": train_steps,
        "training_examples_measured": train_steps * BATCH_SIZE,
        "training_seconds_each_date": training_times,
        "training_seconds_per_batch": sum(training_times) / train_steps,
        "training_prep_seconds": training_prep_seconds,
        "training_peak_mib": training_peak_mib,
        "training_eligible_examples": int(training_counts.sum()),
        "training_eligible_batches": training_batches,
        "training_epoch_gpu_hours": training_batches * sum(training_times) / train_steps / 3600,
    }
    report = json.dumps(result, indent=2)
    (OUT / "gpu_benchmark.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
