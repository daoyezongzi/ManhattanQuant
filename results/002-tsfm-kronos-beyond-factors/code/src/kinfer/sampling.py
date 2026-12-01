import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


FEATURES = ["open", "high", "low", "close", "volume", "amount"]
LOOKBACK = 90
PRED_LEN = 5
SAMPLE_COUNT = 20
MAX_CONTEXT = 512
TEMPERATURE = 1.0
TOP_P = 0.9
EPSILON = 1e-5


def load_predictor(root: Path, model_name: str):
    if not torch.cuda.is_available():
        raise RuntimeError(f"Kronos requires CUDA-enabled PyTorch (found {torch.__version__})")

    third_party = root / "third_party"
    hf_home = third_party / "hf_cache"
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_XET_CACHE", str(hf_home / "xet"))
    sys.path.insert(0, str(third_party / "Kronos"))

    from model import Kronos, KronosPredictor, KronosTokenizer

    cache_options = {"cache_dir": hf_home / "hub", "local_files_only": True}
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base", **cache_options)
    model = Kronos.from_pretrained(f"NeoQuasar/Kronos-{model_name}", **cache_options)
    return KronosPredictor(model.eval(), tokenizer.eval(), device="cuda:0", max_context=MAX_CONTEXT)


def series_uniforms(codes: list[str], date: pd.Timestamp) -> np.ndarray:
    draws = []
    for code in codes:
        key = f"{code}\0{date.date().isoformat()}".encode("utf-8")
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        rng = np.random.Generator(np.random.PCG64(seed))
        draws.append(1.0 - rng.random((PRED_LEN, 2, SAMPLE_COUNT), dtype=np.float32))
    return np.stack(draws).transpose(1, 2, 0, 3).copy()


def draw_categorical(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    cdf = logits.float().softmax(dim=-1).cumsum(dim=-1)
    return torch.searchsorted(cdf, uniform * cdf[:, -1:])


@torch.inference_mode()
def predict_paths(
    predictor,
    windows: list[pd.DataFrame],
    future_dates: pd.DatetimeIndex,
    codes: list[str],
    date: pd.Timestamp,
) -> np.ndarray:
    from model.kronos import calc_time_stamps, top_k_top_p_filtering

    if len(windows) != len(codes) or any(len(window) != LOOKBACK for window in windows):
        raise ValueError("Kronos requires one 90-bar window per code")
    if len(future_dates) != PRED_LEN:
        raise ValueError("Kronos requires five forecast timestamps")

    device = predictor.device
    model = predictor.model
    tokenizer = predictor.tokenizer
    observations = [window[FEATURES].to_numpy(dtype=np.float32) for window in windows]
    if any(not np.isfinite(values).all() for values in observations):
        raise ValueError(f"Kronos input contains a non-finite value on {date.date()}")
    means = np.stack([values.mean(axis=0) for values in observations])
    scales = np.stack([values.std(axis=0) + EPSILON for values in observations])
    normalized = (np.stack(observations) - means[:, None]) / scales[:, None]
    normalized = np.clip(normalized, -predictor.clip, predictor.clip)
    history_stamps = np.stack([
        calc_time_stamps(window["date"]).to_numpy(dtype=np.int64) for window in windows
    ])
    forecast_stamps = calc_time_stamps(pd.Series(future_dates)).to_numpy(dtype=np.int64)
    stamps = torch.as_tensor(
        np.concatenate([history_stamps, np.broadcast_to(forecast_stamps, (len(codes), PRED_LEN, 5))], axis=1),
        device=device,
    )
    uniforms = torch.as_tensor(series_uniforms(codes, date), device=device)
    time_embedding = model.time_emb(stamps)
    pre, post = tokenizer.encode(torch.as_tensor(normalized, device=device), half=True)

    # 90 条历史和 5 条预测均在 512 条上下文以内。
    for step in range(PRED_LEN):
        sequence_length = LOOKBACK + step
        context = model.embedding([pre, post]) + time_embedding[:, :sequence_length]
        context = model.token_drop(context)
        for layer in model.transformer:
            context = layer(context)
        context = model.norm(context)

        # 只投影最后一个位置。第一步的 s1 分布和上下文由同一股票的 20 条路径共用。
        logits = top_k_top_p_filtering(model.head(context[:, -1]) / TEMPERATURE, top_p=TOP_P)
        if step == 0:
            next_pre = draw_categorical(logits, uniforms[step, 0]).reshape(-1, 1)
            context = context.repeat_interleave(SAMPLE_COUNT, dim=0)
            pre = pre.repeat_interleave(SAMPLE_COUNT, dim=0)
            post = post.repeat_interleave(SAMPLE_COUNT, dim=0)
            time_embedding = time_embedding.repeat_interleave(SAMPLE_COUNT, dim=0)
        else:
            next_pre = draw_categorical(logits, uniforms[step, 0].reshape(-1, 1))

        # 上游 decode_s2 使用单个 s1 查询，再将注意力输出广播到每个历史位置。
        sibling = model.embedding.emb_s1(next_pre)
        attention = model.dep_layer.cross_attn(sibling, context, context)
        last = model.dep_layer.norm(context[:, -1:] + attention)
        logits = top_k_top_p_filtering(model.head.cond_forward(last[:, 0]) / TEMPERATURE, top_p=TOP_P)
        next_post = draw_categorical(logits, uniforms[step, 1].reshape(-1, 1))
        pre = torch.cat([pre, next_pre], dim=1)
        post = torch.cat([post, next_post], dim=1)
        del context

    normalized_closes = tokenizer.decode([pre, post], half=True)[:, -PRED_LEN:, 3]
    normalized_closes = normalized_closes.cpu().numpy().reshape(len(codes), SAMPLE_COUNT, PRED_LEN)
    return normalized_closes * scales[:, None, 3:4] + means[:, None, 3:4]
