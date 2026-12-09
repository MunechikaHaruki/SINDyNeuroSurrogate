"""Galerkin 閉包の右辺: dz/dt = Galerkin の項 + SINDy と同じ項ライブラリの補正。

Galerkin の項は、潜在 z から decode したゲートを元のゲートの式に入れ、PCA の向きへ
射影し直したもの (学習しない)。補正 Ξ Θ(z, V) の Θ は SINDy と同じ項ライブラリで、
Ξ は 0 (= Galerkin そのもの) から始め、置き換えたネットを短い窓ごとに走らせた
膜電位が元のモデルの膜電位に重なるように、勾配法で決める。各点の dz/dt に合わせる
SINDy は Galerkin にほぼ落ちるので、合わせる相手を観測できる膜電位の軌道にする。
補正を持たない (correction が None) ものは Galerkin の項だけの右辺 (学習しない)。
走らせるネットを組むのは model.py で、ここは右辺の形と学習の繰り返しだけを持つ。
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..physics.cells import CELLS, OpCost, total
from .sindy import SINDy

_logger = logging.getLogger(__name__)


@dataclass
class Closure:
    """群の右辺。components は PCA の向き (潜在 × ゲート)、correction は補正 (Ξ と項)。
    correction が None なら Galerkin の項だけ。

    xi は学習の途中では JAX の値 (追跡される係数) を受け、学習の後は numpy で持つ。
    """

    cell: str
    gates: list[str]
    components: np.ndarray
    correction: SINDy | None
    xi: Any
    losses: dict = field(default_factory=dict)

    def with_xi(self, xi: Any) -> "Closure":
        return replace(self, xi=xi)

    def rhs(self) -> Callable:
        """(z, V, 状態の名前 → 値, params) → dz/dt。状態には decode したゲートが入る。"""
        derivs = CELLS[self.cell].derivs
        assert derivs is not None
        gates, w = self.gates, jnp.asarray(self.components)
        correction = self.correction

        def galerkin(v, s, p):
            return w @ jnp.stack([derivs[g](p, v, s) for g in gates])

        if correction is None:
            return lambda z, v, s, p: galerkin(v, s, p)
        theta, xi = correction.theta(), jnp.asarray(self.xi)
        return lambda z, v, s, p: galerkin(v, s, p) + xi @ theta(*z, v)

    def describe(self) -> dict[str, Any]:
        if self.correction is None:
            return {"kind": "galerkin"}
        own = {**self.correction.describe(), "xi": np.asarray(self.xi).tolist()}
        return {**own, "kind": "closure", "losses": self.losses}

    def opcost(self) -> OpCost:
        """群のゲートの式と射影の積和に、補正の項を足したもの。"""
        cell = CELLS[self.cell]
        assert cell.costs is not None
        n_latent, n_gates = np.asarray(self.components).shape
        galerkin = total([cell.costs[g] for g in self.gates]) + OpCost(
            mul=n_latent * n_gates, pm=n_latent * n_gates
        )
        if self.correction is None:
            return galerkin
        # 学習の途中 (係数が JAX に追跡されている) は値が無いので、全部の項を数える
        traced = isinstance(self.xi, jax.core.Tracer)
        xi = np.ones(self.xi.shape) if traced else np.asarray(self.xi)
        correction = replace(self.correction, xi=xi)
        return galerkin + correction.opcost()


def fit_closure(
    closure: Closure,
    voltages: Callable[[Any, Any, Any], jnp.ndarray],
    starts: np.ndarray,
    currents: np.ndarray,
    targets: np.ndarray,
    *,
    steps: int = 300,
    lr: float = 1e-4,
    batch: int = 32,
    l1: float = 0.0,
    clip: float = 1.0,
) -> Closure:
    """補正の係数を、窓ごとの膜電位の二乗誤差で決める。

    voltages(xi, 窓の頭の状態, 窓の注入電流) は置き換えたネットを走らせた、置き換えた
    区画の膜電位 (時刻 × 区画)。starts・currents・targets は窓ごとの頭の状態・注入電流・
    元のモデルの膜電位 (窓 × …)。損失は元の膜電位の分散で割り、L1 の罰則を足す。
    """
    n_windows = len(starts)
    if n_windows == 0:
        raise ValueError("学習データが窓 1 つより短い")
    batch = min(batch, n_windows)
    scale = float(np.var(targets))
    starts_j, currents_j, targets_j = (
        jnp.asarray(starts),
        jnp.asarray(currents),
        jnp.asarray(targets),
    )
    run = jax.vmap(voltages, in_axes=(None, 0, 0))

    def loss_fn(xi, idx):
        sim = run(xi, starts_j[idx], currents_j[idx])
        fit = jnp.mean((sim - targets_j[idx]) ** 2) / scale
        return fit + l1 * jnp.sum(jnp.abs(xi)), fit

    optimizer = optax.chain(optax.clip_by_global_norm(clip), optax.adam(lr))

    @jax.jit
    def step(xi, opt_state, key):
        idx = jax.random.choice(key, n_windows, (batch,), replace=False)
        (loss, fit), grad = jax.value_and_grad(loss_fn, has_aux=True)(xi, idx)
        updates, opt_state = optimizer.update(grad, opt_state)
        return optax.apply_updates(xi, updates), opt_state, loss, fit

    every = jnp.arange(n_windows)
    xi = jnp.asarray(closure.xi)
    start_fit = float(jax.jit(loss_fn)(xi, every)[1])
    opt_state = optimizer.init(xi)
    key = jax.random.PRNGKey(0)
    for k in range(steps):
        key, sub = jax.random.split(key)
        xi, opt_state, loss, fit = step(xi, opt_state, sub)
        if (k + 1) % 50 == 0:
            _logger.info(f"[closure] step {k + 1}/{steps}  loss={float(loss):.6f}")
    end_fit = float(jax.jit(loss_fn)(xi, every)[1])
    if not np.isfinite(end_fit):
        raise ValueError("補正の学習が発散した (lr か窓を小さくする)")
    losses = {"galerkin": start_fit, "closure": end_fit}
    return replace(closure, xi=np.asarray(xi), losses=losses)
