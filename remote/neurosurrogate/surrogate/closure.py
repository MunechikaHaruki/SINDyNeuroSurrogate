"""閉包の右辺: dz/dt = 土台の項 + SINDy と同じ項ライブラリの補正。

Galerkin の項は、潜在 z から decode したゲートを元のゲートの式に入れ、PCA の向きへ
射影し直したもの (学習しない)。補正 Ξ Θ(z, V) の Θ は SINDy と同じ項ライブラリで、
Ξ は 0 (= Galerkin そのもの) から始め、置き換えたネットを短い窓ごとに走らせた
膜電位が元のモデルの膜電位に重なるように、勾配法で決める。各点の dz/dt に合わせる
SINDy は Galerkin にほぼ落ちるので、合わせる相手を観測できる膜電位の軌道にする。
補正を持たない (correction が None) ものは Galerkin の項だけの右辺 (学習しない)。
射影の向き projection は、PCA の向き ("pca") か、KAM と同じく各ゲートの膜電位への
効き D_i = ∂(dV/dt)/∂x_i で重み付けたもの ("current"。潜在 1 本だけ)。
土台 base は Galerkin の項 ("galerkin") か、KAM の dψ/dt ("kam"。圧縮器も KAM)。
anchor なら補正に (ψ − V) を掛け、ψ = V (落ち着いた状態) で補正が 0 になるようにする
(KAM の土台だけ。落ち着き先は KAM と同じになり、補正は発火の途中の遅れだけを直す)。
fit_closure は係数の木 (補正の xi と、PCA の向きも学ぶなら向きと中心) をまとめて決める。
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
from ..physics.kam import KamRhs
from .sindy import SINDy

_logger = logging.getLogger(__name__)


@dataclass
class Closure:
    """群の右辺。components は PCA の向き (潜在 × ゲート。base が kam なら None)、
    correction は補正 (Ξ と項)。correction が None なら土台の項だけ。

    xi は学習の途中では JAX の値 (追跡される係数) を受け、学習の後は numpy で持つ。
    """

    cell: str
    gates: list[str]
    components: Any  # numpy、学習の途中は JAX の値、KAM の土台は None
    correction: SINDy | None
    xi: Any
    losses: dict = field(default_factory=dict)
    projection: str = "pca"
    base: str = "galerkin"
    anchor: bool = False

    def with_xi(self, xi: Any) -> "Closure":
        return replace(self, xi=xi)

    def rhs(self) -> Callable:
        """(z, V, 状態の名前 → 値, params) → dz/dt。状態には decode したゲートが入る。"""
        cell = CELLS[self.cell]
        derivs, dv = cell.derivs, cell.dv
        assert derivs is not None and dv is not None
        gates = self.gates
        w = None if self.components is None else jnp.asarray(self.components)
        correction = self.correction

        def effect(v, s, p):
            """各ゲートの膜電位への効き D_i (KAM の式(6) の重みと同じ向き)。"""

            def d(gate):
                return jax.grad(lambda x: dv(p, 0.0, v, {**s, gate: x}))(s[gate])

            return jnp.stack([d(g) for g in gates])

        kam = KamRhs(self.cell, gates).rhs() if self.base == "kam" else None

        def galerkin(z, v, s, p):
            if kam is not None:
                return kam(z, v, s, p)
            rates = jnp.stack([derivs[g](p, v, s) for g in gates])
            if self.projection == "pca":
                return w @ rates
            d = effect(v, s, p)
            return jnp.atleast_1d(d @ rates / (d @ w[0]))

        if correction is None:
            return galerkin
        theta, xi = correction.theta(), jnp.asarray(self.xi)
        if self.anchor:
            return lambda z, v, s, p: galerkin(z, v, s, p) + (z[0] - v) * (
                xi @ theta(*z, v)
            )
        return lambda z, v, s, p: galerkin(z, v, s, p) + xi @ theta(*z, v)

    def describe(self) -> dict[str, Any]:
        shown: dict[str, Any] = {} if self.projection == "pca" else {"projection": self.projection}
        if self.base != "galerkin":
            shown["base"] = self.base
        if self.anchor:
            shown["anchor"] = True
        if self.correction is None:
            return {"kind": "galerkin", **shown}
        own = {**self.correction.describe(), "xi": np.asarray(self.xi).tolist()}
        return {**own, "kind": "closure", "losses": self.losses, **shown}

    def opcost(self) -> OpCost:
        """土台 (群のゲートの式と射影の積和、または KAM の右辺) に補正の項を足したもの。"""
        cell = CELLS[self.cell]
        assert cell.costs is not None
        if self.components is None:
            galerkin = KamRhs(self.cell, self.gates).opcost()
        else:
            n_latent, n_gates = np.shape(self.components)
            galerkin = total([cell.costs[g] for g in self.gates]) + OpCost(
                mul=n_latent * n_gates, pm=n_latent * n_gates
            )
        if self.correction is None:
            return galerkin
        # 学習の途中 (係数が JAX に追跡されている) は値が無いので、全部の項を数える
        traced = isinstance(self.xi, jax.core.Tracer)
        xi = np.ones(self.xi.shape) if traced else np.asarray(self.xi)
        correction = replace(self.correction, xi=xi)
        anchor = OpCost(pm=1, mul=1) if self.anchor else OpCost()
        return galerkin + correction.opcost() + anchor


def fit_closure(
    init: dict[str, Any],
    voltages: Callable[[Any, Any, Any], jnp.ndarray],
    starts: Any,
    currents: np.ndarray,
    targets: np.ndarray,
    *,
    steps: int = 300,
    lr: float = 1e-4,
    batch: int = 32,
    l1: float = 0.0,
    clip: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """係数の木 init (補正の xi と、学ぶならほかの係数) を、窓ごとの膜電位の二乗誤差で決める。

    voltages(係数の木, 窓の頭, 窓の注入電流) は置き換えたネットを走らせた、置き換えた
    区画の膜電位 (時刻 × 区画)。starts (窓が先頭の軸の木)・currents・targets は窓ごとの
    頭・注入電流・元のモデルの膜電位。損失は元の膜電位の分散で割り、xi に L1 の罰則を足す。
    返すのは学んだ係数の木と、学習の前後の窓の損失。
    """
    n_windows = len(currents)
    if n_windows == 0:
        raise ValueError("学習データが窓 1 つより短い")
    batch = min(batch, n_windows)
    scale = float(np.var(targets))
    starts_j = jax.tree.map(jnp.asarray, starts)
    currents_j, targets_j = jnp.asarray(currents), jnp.asarray(targets)
    run = jax.vmap(voltages, in_axes=(None, 0, 0))

    def loss_fn(params, idx):
        heads = jax.tree.map(lambda a: a[idx], starts_j)
        sim = run(params, heads, currents_j[idx])
        fit = jnp.mean((sim - targets_j[idx]) ** 2) / scale
        return fit + l1 * jnp.sum(jnp.abs(params["xi"])), fit

    optimizer = optax.chain(optax.clip_by_global_norm(clip), optax.adam(lr))

    @jax.jit
    def step(params, opt_state, key):
        idx = jax.random.choice(key, n_windows, (batch,), replace=False)
        (loss, fit), grad = jax.value_and_grad(loss_fn, has_aux=True)(params, idx)
        updates, opt_state = optimizer.update(grad, opt_state)
        return optax.apply_updates(params, updates), opt_state, loss, fit

    every = jnp.arange(n_windows)
    params = jax.tree.map(jnp.asarray, init)
    start_fit = float(jax.jit(loss_fn)(params, every)[1])
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)
    for k in range(steps):
        key, sub = jax.random.split(key)
        params, opt_state, loss, fit = step(params, opt_state, sub)
        if (k + 1) % 50 == 0:
            _logger.info(f"[closure] step {k + 1}/{steps}  loss={float(loss):.6f}")
    end_fit = float(jax.jit(loss_fn)(params, every)[1])
    if not np.isfinite(end_fit):
        raise ValueError("補正の学習が発散した (lr か窓を小さくする)")
    learned = {k: np.asarray(v) for k, v in params.items()}
    return learned, {"galerkin": start_fit, "closure": end_fit}
