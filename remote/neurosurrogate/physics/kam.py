"""Kepler–Abbott–Marder の縮約。群のゲートを 1 本の等価電位 ψ にまとめる。

学習せず、元の区画の式から組む。群のゲートは定常値 x̄_i(ψ) で作り直し、ψ は
dψ/dt = Σ_i D_i ẋ_i / Σ_j D_j x̄_j'(ψ)、D_i = ∂(dV/dt)/∂x_i で動かす (Kepler 1992 の
式(6)の重みで ẋ_i を等価電位の速さへ写したもの)。φ 群 (膜電位への吸収) のゲートは
状態を持たず、V での定常値 x̄_i(V) に置く (重み α₀ = 1。φ 群を速いゲートとみなす)。
サロゲートの群の圧縮器と右辺 (kam) として使い、学習した圧縮と同じ段取りで比べる。
導き方は Kepler, Abbott & Marder 1992 (https://doi.org/10.1007/BF00197717)。
"""

import json
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .cells import CELLS, OpCost, total

# 等価電位を探す範囲 [mV]。x̄ はこの中で単調 (TS の equivalentRange と同じ)。
_RANGE = (-120.0, 80.0)
_RANGES = {"R": (-60.0, 80.0), "C": (-120.0, -10.0)}
_BISECT = 40


def _steady(cell: str, gate: str, p):
    """V ↦ x̄(V) = α/(α+β)。ゲートの式は x の 1 次式なので、x = 0, 1 の値から読む。"""
    deriv = CELLS[cell].derivs[gate]  # type: ignore[index]

    def steady(v):
        opening = deriv(p, v, {gate: jnp.zeros_like(v)})
        closing = deriv(p, v, {gate: jnp.ones_like(v)})
        return opening / (opening - closing)

    return steady


def absorbed(cell: str, gates: list[str], p, v) -> dict:
    """φ 群のゲートを膜電位 v での定常値にする (状態の名前 → 値)。"""
    return {gate: _steady(cell, gate, p)(v) for gate in gates}


def absorbed_cost(cell: str, gates: list[str]) -> OpCost:
    """φ 群の演算コスト: ゲートごとに v でのレートの組と x̄ の割り算。"""
    return total([_steady_cost(cell, g) for g in gates])


def _steady_cost(cell: str, gate: str) -> OpCost:
    """x̄ = α/(α+β) の演算コスト。ゲートの ODE は解かないので数えない。"""
    rates = CELLS[cell].rates
    assert rates is not None
    return rates[gate] + OpCost(pm=1, div=1)


def _equivalent(steady, x: np.ndarray, low: float, high: float) -> np.ndarray:
    """等価電位 v = x̄⁻¹(x) を二分法で。値域の外の x は端に寄る。"""
    lo = np.full_like(x, low)
    hi = np.full_like(x, high)
    rising = float(steady(jnp.asarray(high))) > float(steady(jnp.asarray(low)))
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        below = (np.asarray(steady(jnp.asarray(mid))) < x) == rising
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.asarray((lo + hi) / 2)


def equivalent_potentials(
    cell: str, gates: list[str], params: Any, x: np.ndarray
) -> np.ndarray:
    """ゲートの値 x (時刻 × gates) の等価電位 v_i = x̄_i⁻¹(x_i) (時刻 × gates) [mV]。

    Kepler 1992 の §2。値域の外の x は探す範囲の端に寄る。
    """
    x = np.asarray(x, dtype=float)
    columns = []
    for j, gate in enumerate(gates):
        low, high = _RANGES.get(gate, _RANGE)
        columns.append(_equivalent(_steady(cell, gate, params), x[:, j], low, high))
    return np.stack(columns, axis=1)


def conditions(cell: str, gates: list[str], params: Any) -> dict[str, Any]:
    """群の KAM の条件 (Kepler 1992)。区画の初期の静止状態で読む。

    weights は式(6) の重み α_j = D_j / Σ D (どれも正であること)、
    D_j = (∂(dV/dt)/∂x_j) x̄_j'(V) は感度。criterion は式(10) の左辺
    |Σ_j α_j k_j − k_i| / Σ_j k_j の最大 (小さいこと)、k_j = α + β は緩和の速さ。
    1 本の群は重み 1、criterion 0。
    """
    if len(gates) < 2:
        return {"criterion": 0.0, "weights": [1.0] * len(gates)}
    c = CELLS[cell]
    assert c.dv is not None and c.derivs is not None
    init = c.inits(params)
    v = init[0]
    s = dict(zip(c.states, init[1:], strict=True))
    sensitivities, speeds = [], []
    for gate in gates:

        def current(x, gate=gate):
            return c.dv(params, 0.0, v, {**s, gate: x})

        slope = jax.grad(_steady(cell, gate, params))(jnp.asarray(v))
        sensitivities.append(float(jax.grad(current)(jnp.asarray(s[gate])) * slope))
        opening = c.derivs[gate](params, v, {gate: jnp.zeros(())})
        closing = c.derivs[gate](params, v, {gate: jnp.ones(())})
        speeds.append(float(opening - closing))
    weights = [d / sum(sensitivities) for d in sensitivities]
    mean = sum(w * k for w, k in zip(weights, speeds, strict=True))
    worst = max(abs(mean - k) / sum(speeds) for k in speeds)
    return {"criterion": worst, "weights": weights}


def criterion(cell: str, gates: list[str], params: Any) -> float:
    """群の式(10) の左辺の最大 (conditions の criterion)。"""
    return float(conditions(cell, gates, params)["criterion"])


class KamCompressor:
    """群のゲート ↔ ψ。学習データを使わず、区画の型と params から組む。

    encode は各ゲートの等価電位の平均 (射影と初期値に使う)。ψ の初期値 gate_inits は
    区画の型の静止状態 (V やほかの状態の初期値と同じ所) を encode したもの。
    """

    def __init__(self, cell: str, gates: list[str], params: Any) -> None:
        self.cell = cell
        self.gates = gates
        self.params = params  # レートは区画の定数によらないので、区画の型の既定のもの
        c = CELLS[cell]
        rest = c.inits(params)
        x = np.array([[rest[1 + c.states.index(g)] for g in gates]])
        self.gate_inits: list[float] = self.encode(x)[0].tolist()

    def encode(self, x: np.ndarray) -> np.ndarray:
        potentials = equivalent_potentials(self.cell, self.gates, self.params, x)
        return np.mean(potentials, axis=1)[:, None]

    def decode(self, z: jnp.ndarray) -> jnp.ndarray:
        psi = z[..., 0]
        steadies = [_steady(self.cell, g, self.params)(psi) for g in self.gates]
        return jnp.stack(steadies, axis=-1)

    def decode_columns(self, z: list) -> list:
        """ψ → ゲートの値の並び (decode を配列にまとめずに書いたもの)。"""
        return [_steady(self.cell, g, self.params)(z[0]) for g in self.gates]

    psi_range = _RANGE  # decode の曲線を描く ψ の範囲 [mV]

    def describe(self) -> dict[str, Any]:
        """KAM の条件 (区画の型の静止状態で): 式(10) の左辺 criterion。

        式(6) の重みは静止状態の 1 点の値で、右辺は時刻ごとに重みを計算し直すので書かない。
        """
        return {"kind": "kam", "criterion": conditions(self.cell, self.gates, self.params)["criterion"]}

    def opcost(self) -> OpCost:
        """decode: ゲートごとに ψ でのレートの組と x̄ の割り算。"""
        return total([_steady_cost(self.cell, g) for g in self.gates])


class KamRhs:
    """dψ/dt = Σ_i D_i ẋ_i / Σ_j D_j x̄_j'(ψ)。ẋ_i は作り直したゲートでの元の式。"""

    def __init__(self, cell: str, gates: list[str]) -> None:
        self.cell = cell
        self.gates = gates

    def rhs(self):
        """(ψ, V, 状態の名前 → 値, params) → dψ/dt。"""
        cell = CELLS[self.cell]
        assert cell.dv is not None and cell.derivs is not None
        dv, derivs, gates, name = cell.dv, cell.derivs, self.gates, self.cell

        def dpsi(z, v, s, p):
            psi = z[0]
            flow = 0.0
            weight = 0.0
            for gate in gates:

                def current(x, gate=gate):
                    return dv(p, 0.0, v, {**s, gate: x})

                d = jax.grad(current)(s[gate])
                slope = jax.grad(_steady(name, gate, p))(psi)
                flow = flow + d * derivs[gate](p, v, s)
                weight = weight + d * slope
            return jnp.atleast_1d(flow / weight)

        return dpsi

    def rhs_columns(self):
        """rhs と同じ式で、値を細胞の並びのまま受け、dψ/dt の並び [dψ] を返す。

        微分は 1 細胞ずつの grad でなく、細胞の並びに 1 を向けた jvp で取る。
        """
        cell = CELLS[self.cell]
        assert cell.dv is not None and cell.derivs is not None
        dv, derivs, gates, name = cell.dv, cell.derivs, self.gates, self.cell

        def dpsi(z, v, s, p):
            psi = z[0]
            ones = jnp.ones_like(psi)
            flow = 0.0
            weight = 0.0
            for gate in gates:

                def current(x, gate=gate):
                    return dv(p, 0.0, v, {**s, gate: x})

                d = jax.jvp(current, (s[gate],), (ones,))[1]
                slope = jax.jvp(_steady(name, gate, p), (psi,), (ones,))[1]
                flow = flow + d * derivs[gate](p, v, s)
                weight = weight + d * slope
            return [flow / weight]

        return dpsi

    def describe(self) -> dict[str, Any]:
        """右辺は元の式から組むので、学習した中身は無い。"""
        return {"kind": "kam"}

    def opcost(self) -> OpCost:
        """ゲートごとに V での元の式、ψ での x̄' (レート 2 組分)、D_i と積和。目安。"""
        costs = CELLS[self.cell].costs
        assert costs is not None
        per_gate = [costs[g] * 3 + OpCost(pm=2, mul=4) for g in self.gates]
        return total(per_gate) + OpCost(div=1)


def gate_curves(cell: str, gate: str, volts: list[float], params: Any) -> dict:
    """ゲート 1 本の、膜電位を固定したときの定常値 x̄(V) と時定数 τ(V) = 1/(α + β) [ms]。

    ゲートの式 dx/dt = α(V)(1 − x) − β(V) x の、x = 0 と x = 1 での値から
    α と β を読む。
    """
    derivs = CELLS[cell].derivs
    assert derivs is not None
    v = jnp.asarray(volts)
    opening = derivs[gate](params, v, {gate: jnp.zeros_like(v)})
    closing = derivs[gate](params, v, {gate: jnp.ones_like(v)})
    speed = opening - closing
    return {
        "steady": np.asarray(opening / speed).tolist(),
        "tau": np.asarray(1.0 / speed).tolist(),
    }


def main(kind: str, header: str) -> None:
    """頼みの並び header (JSON) の答えを、同じ順に標準出力へ JSON の並びで書く。

    kind が criterion なら [{"cell", "gates"}] の群ごとに式(10) の左辺を、gates なら
    [{"cell", "gate", "V"}] のゲートごとに gate_curves を返す。
    """
    found: list[Any] = []
    for g in json.loads(header):
        params = CELLS[g["cell"]].param_cls()  # type: ignore[misc]
        if kind == "criterion":
            found.append(criterion(g["cell"], g["gates"], params))
        else:
            found.append(gate_curves(g["cell"], g["gate"], g["V"], params))
    json.dump(found, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
