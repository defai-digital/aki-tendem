"""Fit a foldable FFN update on the target token and the draft's strongest rivals."""
import mlx.core as mx
import numpy as np


def fit_update(examples, head, gamma, sketch):
    x, pre, ids, base = [mx.array(np.concatenate(field)) for field in zip(*examples)]
    scale = mx.maximum(mx.sqrt(mx.mean(x ** 2, axis=0)), 1e-5)
    x = x / scale
    rng = np.random.default_rng(4148)
    theta = mx.zeros((x.shape[-1], pre.shape[-1]))
    first, second = mx.zeros_like(theta), mx.zeros_like(theta)
    baseline = mx.fast.rms_norm(pre, gamma, 1e-6)
    step = 0

    def loss(params, features, states, base_states, rivals, scores):
        offset = features @ params
        delta = mx.fast.rms_norm(states + offset, gamma, 1e-6) - base_states
        logits = scores + mx.sum(rivals * delta[:, None, :], axis=2)
        # Gold is at position zero. A soft parent target keeps other rivals
        # ordered on confident rows when the hard target conflicts with it.
        target = mx.softmax(scores, axis=1)
        logprob = logits - mx.logsumexp(logits, axis=1, keepdims=True)
        return -.8 * mx.mean(logprob[:, 0]) - .2 * mx.mean(mx.sum(target * logprob, axis=1))

    grad = mx.value_and_grad(loss)
    history = []
    for _ in range(3):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(order), 48):
            batch = mx.array(order[start:start+48].astype(np.int32))
            rows = ids[batch]
            flat = rows.reshape(-1)
            rivals = mx.dequantize(*(v[flat] for v in head), group_size=64, bits=3)
            rivals = rivals.reshape(*rows.shape, -1).astype(mx.float32)
            val, gradient = grad(theta, x[batch], pre[batch], baseline[batch], rivals, base[batch])
            step += 1
            first = .9 * first + .1 * gradient
            second = .999 * second + .001 * gradient ** 2
            theta = theta - .0004 * (first / (1-.9**step)) / (mx.sqrt(second / (1-.999**step)) + 1e-8)
            mx.eval(theta, first, second, val)
            losses.append(val.item())
        history.append(float(np.mean(losses)))
    return (sketch @ (theta / scale[:, None])).T, history
