"""サロゲート: 区画の状態のどの群を、何で圧縮し、何で時間発展させるか。

設定 (Config) は群のリストで、群ごとに圧縮器と右辺を持つ。群に入らなかった状態は
元のモデルの式のまま解く (hybrid)。form="sindy" は膜電位も含めて丸ごと同定する。
kernel・初期値・演算コストは、群と区画の式から組む。学習は群 1 つ (学習器) ごとに
行い (fit_group)、学習器の並びをサロゲートに組む。置換に使う区画の型 (surrogate_cell)、
置換の可否と置換、学習器とサロゲートの中身の書き出しもここが持つ。
"""

from dataclasses import dataclass, field
from dataclasses import replace as replace_dc
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
import xarray as xr

from ..physics.cells import (
    CELLS,
    CellType,
    ColumnCell,
    Compartment,
    Net,
    idle_states,
    total,
)
from ..physics.kam import (
    KamCompressor,
    KamRhs,
    absorbed,
    absorbed_cost,
)
from ..physics.simulate import (
    EvalSeries,
    RunInput,
    SimSpec,
    gate_matrix,
    i_internal,
    latent_names,
    layout,
    potential,
    rollout,
    simulate,
    times,
)
from .closure import Closure, fit_closure
from .compress import FITS, PCA, fill_fit_results
from .sindy import Roles, SINDy, fit_sindy
from .ude import fit_ude

# --- 設定 ------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """1 つの群: 圧縮する状態と、圧縮器と右辺。params は各 fit 関数の引数へ展開する。"""

    gates: list[str]
    compressor: str  # "pca" | "ae" | "kam" (KAM 縮約。rhs は "kam" か、補正を足す "closure")
    d: int  # 潜在次元
    # "sindy" | "ude" | "kam" | "closure" (Galerkin + 補正) | "galerkin" (補正なし)
    rhs: str = "sindy"
    compressor_params: dict = field(default_factory=dict)
    rhs_params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    cell: str  # 区画の型 (cells.CELLS の鍵)
    form: str  # "hybrid" | "sindy"
    data: SimSpec | None  # 学習データを取るシミュレーション (群が KAM だけなら無い)
    groups: list[Group]
    train_comp: str | None = None  # 学習を 1 区画へ絞る名前 (None は同じ型の全区画)
    # 膜電位へ吸収するゲート (KAM の φ 群)。V での定常値に置き、状態を持たない
    absorbed: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        config = cls(
            cell=d["cell"],
            form=d["form"],
            data=SimSpec.from_dict(d["data"]) if d.get("data") is not None else None,
            groups=[Group(**g) for g in d["groups"]],
            train_comp=d.get("train_comp"),
            absorbed=d.get("absorbed", []),
        )
        config._check()
        return config

    def to_dict(self) -> dict:
        return {
            "cell": self.cell,
            "form": self.form,
            "data": self.data.to_dict() if self.data is not None else None,
            "groups": [g.__dict__ for g in self.groups],
            "train_comp": self.train_comp,
            **({"absorbed": self.absorbed} if self.absorbed else {}),
        }

    def _check(self) -> None:
        learned = [g for group in self.groups for g in group.gates]
        removed = learned + self.absorbed
        if unknown := [g for g in removed if g not in self.cell_type.states]:
            raise ValueError(f"{self.cell} に無い状態: {unknown}")
        if len(set(removed)) != len(removed):
            raise ValueError(f"群と吸収が重なっている: {removed}")
        voltage = self.cell_type.rates or {}
        if outside := [g for g in self.absorbed if g not in voltage]:
            raise ValueError(f"電位だけで動くゲートでないと吸収できない: {outside}")
        if self.absorbed and self.form != "hybrid":
            raise ValueError("膜電位への吸収は hybrid だけ")
        for group in self.groups:
            if group.rhs == "ude" and group.compressor != "ae":
                raise ValueError("ude は encoder・decoder を更新するので compressor=ae")
            kam = group.compressor == "kam"
            if group.rhs == "kam" and not kam:
                raise ValueError("右辺 kam は圧縮器も kam にする")
            if kam and group.rhs not in ("kam", "closure"):
                raise ValueError("圧縮器 kam の右辺は kam か closure (KAM ＋ 補正)")
            if kam and (group.d != 1 or len(group.gates) < 2 or self.form != "hybrid"):
                raise ValueError("kam は 2 つ以上のゲートを d=1 の ψ にまとめる hybrid")
            if group.rhs != "kam" and self.data is None:
                raise ValueError("右辺が kam でない群は学習データから学習する")
            if group.rhs in ("closure", "galerkin") and (
                group.compressor not in ("pca", "kam") or self.form != "hybrid"
            ):
                raise ValueError("closure・galerkin は pca か kam の hybrid")
            if group.rhs == "galerkin" and kam:
                raise ValueError("kam の補正なしは右辺 kam そのもの")
        if self.form == "sindy" and (
            len(self.groups) != 1 or learned != self.cell_type.states
        ):
            raise ValueError("form=sindy は全状態を 1 つの群にする")

    @property
    def cell_type(self) -> CellType:
        return CELLS[self.cell]

    @property
    def physics(self) -> list[str]:
        """元の式のまま解く状態 (型の states の並び)。"""
        removed = {g for group in self.groups for g in group.gates} | set(self.absorbed)
        return [n for n in self.cell_type.states if n not in removed]

    def positions(self, group: Group) -> list[int]:
        """群の状態の、型の states での位置。"""
        return [self.cell_type.states.index(g) for g in group.gates]

    def _net(self) -> Net:
        """学習データのネット。群が KAM だけの設定は学習データも学習区画も持たない。"""
        if self.data is None:
            raise ValueError("学習データの無い設定は学習区画を持たない")
        return self.data.net

    def train_node(self) -> Compartment:
        """params と初期値の基準にする学習区画。"""
        net = self._net()
        if self.train_comp is not None:
            return net.nodes[net.index(self.train_comp)]
        return next(c for c in net.nodes if c.type.name == self.cell)

    def in_domain(self, comp: Compartment) -> bool:
        """comp に当ててよいか。hybrid は params を入力で受けるので型だけを見る。"""
        if comp.type.name != self.cell:
            return False
        if self.form == "hybrid":
            return True
        return comp.resolved_params == self.train_node().resolved_params

    def train_ids(self) -> list[int]:
        net = self._net()
        if self.train_comp is not None:
            return [net.index(self.train_comp)]
        return [i for i, c in enumerate(net.nodes) if self.in_domain(c)]


# --- 学習 ------------------------------------------------------------------------


@dataclass(eq=False)
class Surrogate:
    """学習器の並びを組んだサロゲート。parts は群ごとの学習器 (圧縮器, 右辺)。"""

    config: Config
    parts: list[tuple[Any, Any]]

    @cached_property
    def training_data(self) -> xr.Dataset:
        """学習データ。設定から決定的に作り直す。"""
        if self.config.data is None:
            raise ValueError("群が KAM だけのサロゲートは学習データを持たない")
        return simulate(self.config.data.run_input())


@dataclass(frozen=True)
class _Inputs:
    """同定器へ渡す列。x と u は学習区画ごとの軌道 (時刻 × 列)。"""

    x_names: list[str]
    u_names: list[str]
    x: list[np.ndarray]
    u: list[np.ndarray]


def group_label(group: Group) -> str:
    """群の名前。状態を小文字で + につなぐ (h+n)。"""
    return "+".join(g.lower() for g in group.gates)


def group_latents(group: Group) -> list[str]:
    """群の潜在の名前。群の名前で修飾し、学習器の中で z1 から (h+n.z1)。

    どのモデルに組んでも、学習器の中身でもシミュレーションの波形でも同じ名前になる。
    """
    return [f"{group_label(group)}.{z}" for z in latent_names(group.d)]


def _offsets(config: Config) -> list[int]:
    """群ごとの潜在の開始位置。"""
    offsets, start = [], 0
    for group in config.groups:
        offsets.append(start)
        start += group.d
    return offsets


def _group_gates(config: Config, group: Group, data: xr.Dataset) -> list[np.ndarray]:
    """学習区画ごとの、群の状態の軌道。"""
    positions = config.positions(group)
    return [gate_matrix(data, i)[:, positions] for i in config.train_ids()]


def _inputs(config: Config, group: Group, compressor, data: xr.Dataset) -> _Inputs:
    """hybrid は x = 潜在、u = V。form=sindy は x = [V, 潜在]、u = 流入電流。

    潜在の名前は学習器の中で z1 から付ける。
    """
    ids = config.train_ids()
    latents = [compressor.encode(g) for g in _group_gates(config, group, data)]
    names = latent_names(group.d)
    if config.form == "sindy":
        x = []
        for i, z in zip(ids, latents, strict=True):
            x.append(np.concatenate((potential(data, i).reshape(-1, 1), z), axis=1))
        u = [i_internal(data, i)[:, None] for i in ids]
        return _Inputs(["V", *names], ["u"], x, u)
    return _Inputs(names, ["V"], latents, [potential(data, i)[:, None] for i in ids])


def _own_rates(group: Group, params: dict) -> dict:
    """gates を書いていない項の束は、レートを群の状態のもの (N, H なら n, h) に絞る。"""
    own = "".join(g.lower() for g in group.gates)
    specs = [
        spec if "gates" in spec else {**spec, "gates": own}
        for spec in params["library_specs"]
    ]
    return {**params, "library_specs": specs}


def _fit_closure(
    config: Config, group: Group, compressor, data: xr.Dataset
) -> tuple[Any, Closure]:
    """閉包の右辺を学習する。学習の入力のネットの targets (既定は学習区画) を置き換え、
    窓 window_ms ごとに元のモデルの状態から走らせ、置き換えた区画の膜電位を合わせる。

    窓の頭の状態は、置き換えた区画の潜在を元のゲートの encode で、ほかを元のモデルの
    値で埋める。補正の項ライブラリは SINDy と同じ (library_specs)。圧縮器が KAM なら
    土台は KAM の右辺。learn_compressor なら PCA の向きと中心も同じ損失で学び (向きは
    行を正規直交にして使う)、窓の頭の潜在もその圧縮で encode し直す。anchor なら
    補正に (ψ − V) を掛ける (KAM だけ)。
    返すのは (圧縮器, 右辺)。
    """
    assert config.data is not None
    params = dict(group.rhs_params)
    specs = _own_rates(group, params)["library_specs"]
    params.pop("library_specs")
    projection = _projection(group, params.pop("projection", "pca"))
    learn = bool(params.pop("learn_compressor", False))
    anchor = bool(params.pop("anchor", False))
    kam = group.compressor == "kam"
    if learn and kam:
        raise ValueError("learn_compressor は PCA の向きと中心を学ぶので pca だけ")
    if anchor and not kam:
        raise ValueError("anchor は ψ = V で補正を 0 にするので kam だけ")
    targets = params.pop("targets", None) or [config.train_node().name]
    window_ms = float(params.pop("window_ms", 20.0))
    d, names = group.d, latent_names(group.d)
    correction = SINDy(
        xi=np.zeros((d, 0)),
        targets=[sp.Symbol(n) for n in names],
        inputs=[sp.Symbol("V")],
        library_specs=specs,
        roles=Roles(V=d, g=list(range(d))),
    )
    zeros = np.zeros((d, len(correction.feature_exprs)))
    base = Closure(
        config.cell,
        list(group.gates),
        None if kam else compressor.components,
        correction,
        zeros,
        projection=projection,
        base="kam" if kam else "galerkin",
        anchor=anchor,
    )
    init: dict[str, Any] = {"xi": zeros}
    if learn:
        init |= {"components": compressor.components, "mean": compressor.mean}
    run = config.data.run_input()

    def parts(theta) -> tuple[Any, Closure]:
        """係数の木から (圧縮器, 右辺)。PCA の向きは行を正規直交にする。"""
        if not learn:
            return compressor, base.with_xi(theta["xi"])
        q, _ = jnp.linalg.qr(theta["components"].T)
        sign = jnp.sign(jnp.sum(q.T * theta["components"], axis=1, keepdims=True))
        components = q.T * sign
        pca = PCA(components, theta["mean"], compressor.explained_variance_ratio,
                  compressor.full_explained_variance_ratio)
        pca.gate_inits = compressor.gate_inits
        closure = replace_dc(base, components=components, xi=theta["xi"])
        return pca, closure

    def replaced(theta) -> RunInput:
        return replace(Surrogate(config, [parts(theta)]), run, targets)

    net = replaced(init).net
    index, _ = layout(net)
    target_ids = [net.index(t) for t in targets]
    original = data["vars"].to_numpy()
    column = {
        (int(c), str(v)): k for k, (c, v, _) in enumerate(data.indexes["features"])
    }
    latent = {name: k for k, name in enumerate(group_latents(group))}
    positions = config.positions(group)
    raw = {i: gate_matrix(data, i)[:, positions] for i in target_ids}
    encoded = {i: np.asarray(compressor.encode(raw[i])) for i in target_ids}
    states = np.stack(
        [
            encoded[int(c)][:, latent[v]]
            if v in latent
            else original[:, column[(int(c), str(v))]]
            for c, v, _ in index
        ],
        axis=1,
    )
    # 置き換えた区画の潜在の列 (区画 × 潜在)
    cols = np.array(
        [
            [k for k, (c, v, _) in enumerate(index) if int(c) == i and v == name]
            for i in target_ids
            for name in group_latents(group)
        ]
    ).reshape(len(target_ids), d)
    width = max(2, round(window_ms / run.dt))
    heads = np.arange(0, len(states) - width, width)
    window = heads[:, None] + np.arange(width)
    volts = np.stack([potential(data, i) for i in target_ids], axis=1)
    gates_at = np.stack([raw[i] for i in target_ids], axis=1)  # 時刻 × 区画 × ゲート

    def voltages(theta, head, current):
        pca, _ = parts(theta)
        x0 = head["states"]
        if learn:
            z = (head["gates"] - pca.mean) @ pca.components.T
            x0 = x0.at[cols].set(z)
        trajectory = rollout(replaced(theta).net, run.stim_idx, run.dt)
        return trajectory(x0, current)[:, target_ids]

    starts = {"states": states[heads], "gates": gates_at[heads]}
    learned, losses = fit_closure(
        init, voltages, starts, run.current[window], volts[window], **params
    )
    pca, closure = parts(learned)
    closure = replace_dc(
        closure,
        components=None if kam else np.asarray(closure.components),
        xi=np.asarray(closure.xi),
        losses=losses,
    )
    if learn:
        pca = PCA(np.asarray(pca.components), np.asarray(pca.mean),
                  compressor.explained_variance_ratio,
                  compressor.full_explained_variance_ratio)
        fill_fit_results(pca, np.concatenate(_group_gates(config, group, data)))
    return pca, closure


def _projection(group: Group, projection: str) -> str:
    """閉包と Galerkin の射影の向き。膜電位への効きで重み付けるのは潜在 1 本だけ。"""
    if projection not in ("pca", "current"):
        raise ValueError(f"projection は pca か current: {projection}")
    if projection == "current" and group.d != 1:
        raise ValueError("projection current は潜在 1 本だけ")
    return projection


def _fit_rhs(config: Config, group: Group, compressor, data):
    if group.rhs == "galerkin":
        names = list(group.gates)
        projection = _projection(group, group.rhs_params.get("projection", "pca"))
        return Closure(
            config.cell,
            names,
            compressor.components,
            None,
            None,
            projection=projection,
        )
    if group.rhs == "ude":
        gates = _group_gates(config, group, data)
        volts = [potential(data, i) for i in config.train_ids()]
        assert config.data is not None
        return fit_ude(
            compressor,
            jnp.asarray(np.stack(gates), dtype=jnp.float32),
            jnp.asarray(np.stack(volts), dtype=jnp.float32),
            np.concatenate(gates, axis=0),
            dt=float(config.data.dt),
            d=group.d,
            **group.rhs_params,
        )
    inputs = _inputs(config, group, compressor, data)
    if config.form == "sindy":
        roles = Roles(V=0, g=list(range(1, 1 + group.d)), u=1 + group.d)
    else:
        roles = Roles(V=group.d, g=list(range(group.d)))
    return fit_sindy(
        inputs.x_names,
        inputs.u_names,
        inputs.x,
        inputs.u,
        times(data),
        roles,
        **_own_rates(group, group.rhs_params),
    )


def fit_group(config: Config, group: Group, data: xr.Dataset | None) -> tuple[Any, Any]:
    """群 1 つの学習器 (圧縮器, 右辺) を学習する。

    圧縮器を学習してから右辺を同定し、ほかの群には依らない。KAM は学習しないので
    学習データを読まず、区画の型の既定の params で組む。
    """
    if group.compressor == "kam":
        params = config.cell_type.param_cls()  # type: ignore[misc]
        kam = KamCompressor(config.cell, group.gates, params)
        if group.rhs == "kam":
            return kam, KamRhs(config.cell, group.gates)
    if data is None:
        raise ValueError(f"{group.compressor}-{group.rhs} の群は学習データから学習する")
    if group.compressor == "kam":
        compressor = kam
    else:
        gates = np.concatenate(_group_gates(config, group, data), axis=0)
        compressor = FITS[group.compressor](gates, group.d, **group.compressor_params)
    if group.rhs == "closure":
        return _fit_closure(config, group, compressor, data)
    return compressor, _fit_rhs(config, group, compressor, data)


def fit(config_dict: dict) -> Surrogate:
    """設定から、群ごとの学習器を学習してサロゲートに組む。

    run の置き場を通す本番 (学習器ごとの run を組む) と同じく、学習器はその群だけの
    設定で学習する。
    """
    config = Config.from_dict(config_dict)
    data = simulate(config.data.run_input()) if config.data is not None else None
    alone = [
        Config.from_dict({**config_dict, "groups": [group.__dict__], "absorbed": []})
        for group in config.groups
    ]
    parts = [fit_group(c, c.groups[0], data) for c in alone]
    surrogate = Surrogate(config, parts)
    if data is not None:
        surrogate.training_data = data
    return surrogate


# --- 置換後の区画の型 ------------------------------------------------------------


def _rhs_fn(rhs):
    """(z, V, 状態の名前 → 値, params) → dz/dt。状態と params は KAM と閉包が読む。"""
    if isinstance(rhs, KamRhs | Closure):
        return rhs.rhs()
    if hasattr(rhs, "rhs"):
        f = rhs.rhs()
        return lambda z, v, s, p: f(z, v)
    xi = jnp.asarray(rhs.xi)
    theta = rhs.theta()
    return lambda z, v, s, p: xi @ theta(*z, v)


def surrogate_cell(s: Surrogate) -> CellType:
    """学習したものから、置換に使う区画の型を組む。"""
    config, cell = s.config, s.config.cell_type
    name = f"{cell.name}_{config.form}_surr"
    if config.form == "sindy":
        compressor, rhs = s.parts[0]
        d = config.groups[0].d
        xi, theta = jnp.asarray(rhs.xi), rhs.theta()

        def sindy_kernel(p, u, v, x):
            th = theta(v, *(x[i] for i in range(d)), u)
            return xi[0] @ th, xi[1:] @ th

        v0 = config.train_node().init[0]
        return CellType(
            name=name,
            kernel=sindy_kernel,
            # params が一致する区画にだけ当てるので、学習区画の初期値を使う
            param_cls=None,
            states=group_latents(config.groups[0]),
            inits=lambda _: [v0, *compressor.gate_inits],
            opcost=rhs.opcost(),
        )

    assert cell.dv is not None and cell.derivs is not None and cell.costs is not None
    dv_fn, derivs, physics = cell.dv, cell.derivs, config.physics
    blocks = []
    for (compressor, rhs), group, start in zip(
        s.parts, config.groups, _offsets(config), strict=True
    ):
        blocks.append(
            (group.gates, start, start + group.d, compressor.decode, _rhs_fn(rhs))
        )
    n_latent = sum(group.d for group in config.groups)
    name_of, phi = cell.name, config.absorbed

    def hybrid_kernel(p, u, v, x):
        s = absorbed(name_of, phi, p, v)
        for gates, a, b, decode, _ in blocks:
            values = decode(x[a:b])
            for j, gate in enumerate(gates):
                s[gate] = values[j]
        for i, state in enumerate(physics):
            s[state] = x[n_latent + i]
        dx = [rhs(x[a:b], v, s, p) for _, a, b, _, rhs in blocks]
        if physics:
            dx.append(jnp.stack([derivs[n](p, v, s) for n in physics]))
        return dv_fn(p, u, v, s), jnp.concatenate(dx)

    latent_inits = [z for compressor, _ in s.parts for z in compressor.gate_inits]

    def inits(p) -> list[float]:
        full = cell.inits(p)
        rest = [full[1 + cell.states.index(n)] for n in physics]
        return [full[0], *latent_inits, *rest]

    learned = total([c.opcost() + r.opcost() for c, r in s.parts])
    assert cell.dv_cost is not None
    return CellType(
        name=name,
        kernel=hybrid_kernel,
        param_cls=cell.param_cls,
        states=[z for group in config.groups for z in group_latents(group)] + physics,
        inits=inits,
        opcost=learned
        + cell.dv_cost
        + total([cell.costs[n] for n in physics])
        + absorbed_cost(name_of, phi),
    )


def surrogate_column_cell(s: Surrogate, comp: Compartment) -> ColumnCell:
    """置き換えた区画を GPU 用にする。式は surrogate_cell の hybrid と同じ。"""
    config, cell = s.config, s.config.cell_type
    if config.form != "hybrid":
        raise NotImplementedError("GPU のカーネルは hybrid の形だけ")
    assert cell.dv is not None and cell.derivs is not None
    dv_fn, derivs, physics = cell.dv, cell.derivs, config.physics
    names = surrogate_cell(s).states
    blocks = []
    for (compressor, rhs), group, start in zip(
        s.parts, config.groups, _offsets(config), strict=True
    ):
        latent = names[start : start + group.d]
        if not hasattr(compressor, "decode_columns"):
            name = type(compressor).__name__
            raise NotImplementedError(f"{name} の圧縮器は GPU のカーネルに載らない")
        decode, dz = compressor.decode_columns, _rhs_columns(rhs)
        blocks.append((group.gates, latent, decode, dz))
    name_of, phi = cell.name, config.absorbed

    def kernel(p, u, v, st):
        s_ = absorbed(name_of, phi, p, v)
        for gates, latent, decode, _ in blocks:
            for gate, value in zip(gates, decode([st[n] for n in latent]), strict=True):
                s_[gate] = value
        for state in physics:
            s_[state] = st[state]
        ds = {}
        for _, latent, _, rhs in blocks:
            dz = rhs([st[n] for n in latent], v, s_, p)
            for n, value in zip(latent, dz, strict=True):
                ds[n] = value
        for state in physics:
            ds[state] = derivs[state](p, v, s_)
        return dv_fn(p, u, v, s_), ds

    n_latent = sum(group.d for group in config.groups)
    return ColumnCell(
        names,
        list(comp.init),
        comp.resolved_params,
        kernel,
        names[:n_latent],
        [gate for group in config.groups for gate in group.gates],
        idle_states(cell, comp.resolved_params, list(physics)),
    )


def _rhs_columns(rhs):
    """群の右辺を、潜在の値の並び → dz/dt の並び にする (配列にまとめない)。"""
    if isinstance(rhs, KamRhs):
        return rhs.rhs_columns()
    if not hasattr(rhs, "xi"):
        name = type(rhs).__name__
        raise NotImplementedError(f"{name} の右辺は GPU のカーネルに載らない")
    xi, terms = np.asarray(rhs.xi), rhs.terms()

    def dz(z, v, s, p):
        values = terms(*z, v)
        out = []
        for k in range(xi.shape[0]):
            total_k = 0.0
            for t, value in enumerate(values):
                if xi[k, t] != 0:
                    total_k = total_k + float(xi[k, t]) * value
            out.append(total_k)
        return out

    return dz


# --- 置換 ------------------------------------------------------------------------


def rejections(
    config: Config, net: Net, targets: list[str] | tuple[str, ...]
) -> list[str]:
    """置き換えられない区画とその理由 (空なら全部置き換えられる)。"""
    reasons = []
    for target in targets:
        if target not in net.names:
            reasons.append(f"{target!r}: 適用先 {net.names} に存在しない")
            continue
        comp = net.nodes[net.index(target)]
        if config.in_domain(comp):
            continue
        if comp.type.name != config.cell:
            reasons.append(
                f"{target!r}: 種類 {comp.type.name!r} ≠ 学習した種類 {config.cell!r}"
            )
        else:
            train = config.train_node()
            reasons.append(
                f"{target!r}: params が学習区画 {train.name} と違う\n"
                f"    train: {train.resolved_params}\n    node: {comp.resolved_params}"
            )
    return reasons


def applicable(config: Config, series: EvalSeries) -> bool:
    """系列が挙げた区画を全部置き換えられるか。"""
    targets = series.replace_targets
    return bool(targets) and not rejections(config, series.spec.net, targets)


def replace(s: Surrogate, run: RunInput, targets) -> RunInput:
    """targets の区画の型をサロゲートに差し替えた実行入力。一部だけの置換はしない。"""
    if not targets:
        raise ValueError("置換する区画を名前で挙げる")
    if reasons := rejections(s.config, run.net, targets):
        raise ValueError("置き換えられない区画:\n  " + "\n  ".join(reasons))
    cell = surrogate_cell(s)
    nodes = []
    for node in run.net.nodes:
        nodes.append(
            Compartment(node.name, cell, node.params) if node.name in targets else node
        )
    return RunInput(run.dt, Net(nodes, run.net.edges), run.stim_idx, run.current)


# --- 中身の書き出し --------------------------------------------------------------


def summary(s: Surrogate) -> dict[str, Any]:
    """組んだモデルの 1 刻みの演算コスト (置換後・元・差)。

    学習器の指標は describe_group が持つ。
    """
    surr = surrogate_cell(s).opcost.to_dict()
    orig = s.config.cell_type.opcost.to_dict()
    return {
        **{f"cost/surrogate/{k}": v for k, v in surr.items()},
        **{f"cost/original/{k}": v for k, v in orig.items()},
        **{f"cost/surr-orig/{k}": surr[k] - orig[k] for k in orig},
    }


_SLOPE_CHUNK = 100_000  # 右辺を一度に評価する時刻の数 (メモリを抑える)


def latent_slopes(
    s: Surrogate, ds: xr.Dataset, comp_id: int, params: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    """元のモデルの区画 comp_id の軌道の上の、潜在の傾き 2 つ (どちらも時刻 × 潜在)。

    正解は各群の圧縮器で写した潜在の前進差分 (シミュレータの前進 Euler と同じ向き。
    最後の時刻は nan)、学習器はサロゲートの右辺がその時刻の潜在と状態に返す dz/dt。
    右辺に渡す状態は置換系の kernel と同じく、群のゲートを潜在から作り直し、吸収した
    ゲートを V での定常値にし、残りは元のモデルの値。
    膜電位も同定する form=sindy は右辺が流入電流を読むので、ここでは扱わない (None)。
    """
    config, cell = s.config, s.config.cell_type
    if config.form != "hybrid":
        return None
    x = gate_matrix(ds, comp_id)
    v = potential(ds, comp_id)
    dt = float(ds["time"][1] - ds["time"][0])
    pairs = list(zip(s.parts, config.groups, _offsets(config), strict=True))
    z = np.concatenate(
        [np.asarray(c.encode(x[:, config.positions(g)])) for (c, _), g, _ in pairs],
        axis=1,
    )
    blocks = [
        (g.gates, start, start + g.d, c.decode, _rhs_fn(r))
        for (c, r), g, start in pairs
    ]

    def one(zt, vt, xt):
        st = {name: xt[i] for i, name in enumerate(cell.states)}
        st |= absorbed(cell.name, config.absorbed, params, vt)
        for gates, a, b, decode, _ in blocks:
            values = decode(zt[a:b])
            for j, gate in enumerate(gates):
                st[gate] = values[j]
        return jnp.concatenate(
            [jnp.atleast_1d(rhs(zt[a:b], vt, st, params)) for _, a, b, _, rhs in blocks]
        )

    batch = jax.jit(jax.vmap(one))
    learned = np.concatenate(
        [
            np.asarray(
                batch(
                    z[i : i + _SLOPE_CHUNK],
                    v[i : i + _SLOPE_CHUNK],
                    x[i : i + _SLOPE_CHUNK],
                )
            )
            for i in range(0, len(v), _SLOPE_CHUNK)
        ],
        axis=0,
    )
    slope = np.full_like(z, np.nan)
    slope[:-1] = np.diff(z, axis=0) / dt
    return slope, learned


@dataclass(frozen=True)
class CompFit:
    """学習区画 1 つの、学習器の潜在 (時刻 × 潜在)、再構成の RMSE (時刻ごと)、
    全区間のまとめ summary (再構成の MSE と、それをゲートの分散で割ったもの)。"""

    latent: np.ndarray
    recon_rmse: np.ndarray
    summary: dict[str, float]


_CURVE = 201  # decode の曲線の点の数
_PLANE = 61  # 等高線の格子の、軸ごとの点の数
_PLANE_MARGIN = 0.1  # 等高線の格子の範囲を、学習データの幅に対して両側へ広げる割合
# (図は縦横同じ範囲で両側 5% しか広げないので、格子の端は図の外に出る)


def decode_curves(
    compressor: Any,
    latents: list[str],
    ranges: list[tuple[float, float]],
    center: np.ndarray,
) -> list[dict]:
    """潜在の軸ごとに、ほかの軸を center に置いて範囲 ranges を掃いた decode の曲線。"""
    axes = []
    for k, name in enumerate(latents):
        grid = np.linspace(*ranges[k], _CURVE)
        z = np.tile(np.asarray(center, dtype=float), (_CURVE, 1))
        z[:, k] = grid
        gates = np.asarray(compressor.decode(jnp.asarray(z)))
        axes.append({"latent": name, "z": grid.tolist(), "gates": gates.T.tolist()})
    return axes


def gate_planes(
    compressor: Any,
    gates: list[str],
    latents: list[str],
    ranges: list[tuple[float, float]],
    center: np.ndarray,
) -> list[dict]:
    """群のゲート 2 本ずつの平面の上で encoder が返す潜在の格子 (等高線に使う)。

    ほかのゲートは center に置く。values は潜在ごとの、ys の行 × xs の列の値。
    """
    planes = []
    for i in range(len(gates)):
        for j in range(i + 1, len(gates)):
            xs = np.linspace(*ranges[i], _PLANE)
            ys = np.linspace(*ranges[j], _PLANE)
            grid_x, grid_y = np.meshgrid(xs, ys)
            x = np.tile(np.asarray(center, dtype=float), (grid_x.size, 1))
            x[:, i] = grid_x.ravel()
            x[:, j] = grid_y.ravel()
            z = np.asarray(compressor.encode(x)).reshape(_PLANE, _PLANE, len(latents))
            planes.append(
                {
                    "x": gates[i],
                    "y": gates[j],
                    "xs": xs.tolist(),
                    "ys": ys.tolist(),
                    "latents": [
                        {"latent": name, "values": z[:, :, k].tolist()}
                        for k, name in enumerate(latents)
                    ],
                }
            )
    return planes


_FIELD_V = 121  # 右辺の格子の、膜電位の点の数
_FIELD_Z = 81  # 右辺の格子の、潜在の点の数
_FIELD_STEP = 1e-3  # 元のモデルの潜在の速さを中心差分で読む刻み [ms]


def rhs_field(
    config: Config,
    group: Group,
    part: tuple[Any, Any],
    data: xr.Dataset,
    params: Any,
) -> dict | None:
    """学習器の右辺 f(z, V) と、元のモデルの潜在の速さ g(z, V) を (V, z) の格子で読む。

    g は群のゲートを decoder の曲線の上 x = decode(z) に置き、元のゲートの式 ẋ(x, V)
    で動かしたときの潜在の速さ (encode(x ± h ẋ) の中心差分)。群に入らない状態は学習
    データの平均に置く。範囲は学習データの膜電位と潜在の幅を少し広げたもの。潜在が
    2 本以上なら潜在ごとに、ほかの潜在を学習データの平均に置いた断面で読む。値は
    潜在ごとに z の行 × V の列。膜電位も同定する form=sindy は扱わない (None)。
    """
    if config.form != "hybrid":
        return None
    compressor, rhs = part
    cell = config.cell_type
    assert cell.derivs is not None
    ids = config.train_ids()
    states = np.concatenate([gate_matrix(data, i) for i in ids], axis=0)
    volts = np.concatenate([potential(data, i) for i in ids], axis=0)
    gates = states[:, config.positions(group)]
    latents = np.asarray(compressor.encode(gates))
    v_grid = np.linspace(*_padded(float(volts.min()), float(volts.max())), _FIELD_V)
    mean_state = dict(zip(cell.states, states.mean(0), strict=True))
    mean_z = latents.mean(0)
    derivs = cell.derivs

    def learned_at(z, v):
        """学習器の右辺。状態は学習データの平均に、群のゲートは decode した値に置く。"""
        st = {name: jnp.asarray(value) for name, value in mean_state.items()}
        st.update(zip(group.gates, compressor.decode(z), strict=True))
        return _rhs_fn(rhs)(z, v, st, params)

    learned_fn = jax.jit(jax.vmap(learned_at))

    def original_x_dot(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """群のゲート x (点 × ゲート) と膜電位 v での、元のゲートの式の ẋ。"""
        xs, vs = jnp.asarray(x), jnp.asarray(v)
        st = {name: jnp.full_like(vs, value) for name, value in mean_state.items()}
        for j, gate in enumerate(group.gates):
            st[gate] = xs[:, j]
        return np.stack(
            [np.asarray(derivs[g](params, vs, st)) for g in group.gates], axis=1
        )

    out = []
    for k, name in enumerate(group_latents(group)):
        z_axis = np.linspace(
            *_padded(float(latents[:, k].min()), float(latents[:, k].max())), _FIELD_Z
        )
        zz, vv = np.meshgrid(z_axis, v_grid, indexing="ij")
        z = np.tile(mean_z, (zz.size, 1))
        z[:, k] = zz.ravel()
        v = vv.ravel()
        learned = np.asarray(learned_fn(jnp.asarray(z), jnp.asarray(v)))[:, k]
        x = np.asarray(compressor.decode(jnp.asarray(z)))
        x_dot = original_x_dot(x, v)
        h = _FIELD_STEP
        ahead = np.asarray(compressor.encode(x + h * x_dot))[:, k]
        behind = np.asarray(compressor.encode(x - h * x_dot))[:, k]
        original = (ahead - behind) / (2 * h)
        out.append(
            {
                "latent": name,
                "z": z_axis.tolist(),
                "learned": learned.reshape(zz.shape).tolist(),
                "original": original.reshape(zz.shape).tolist(),
            }
        )
    return {"V": v_grid.tolist(), "latents": out}


def _padded(low: float, high: float) -> tuple[float, float]:
    """学習データの幅を両側へ広げる。図の端 (0 と 1) で格子が切れないよう [0, 1] には
    収めない (encoder は範囲の外の値も写せる)。"""
    pad = max(high - low, 1e-3) * _PLANE_MARGIN
    return low - pad, high + pad


def describe_group(
    config: Config, group: Group, part: tuple[Any, Any], data: xr.Dataset | None
) -> tuple[dict[str, dict], dict[int, CompFit]]:
    """学習器 1 つの、図が読むファイル (run の中のパス → 中身) と学習区画の CompFit。

    compressor/decode.json は潜在 → ゲートの曲線 (潜在の軸ごと) と区画の型の状態の
    並び、compressor/plane.json は AE の、群のゲート 2 本ずつの平面の上の潜在の格子
    (等高線に使う。範囲は群の全ゲートを合わせた学習データの幅を少し広げたもので、
    どの軸も同じ。ほかのゲートは学習データの平均。PCA は軸に
    垂直な直線になり、KAM は学習データの軌道を持たないので書かない)、
    rhs/field.json は学習した右辺と元のモデルの潜在の速さの (V, z) の格子 (rhs_field。
    KAM は右辺を学習しないので書かない)、
    compressor/own.json と rhs/own.json は圧縮器と右辺に固有の中身 (PCA は向きと
    平均も、KAM の圧縮器は式(10)の左辺だけ、KAM の右辺は kind だけ)。学習しない KAM は
    学習データを読まず、ψ の範囲で曲線を描き、学習区画も CompFit も持たない。
    学習する学習器は、学習データの上の潜在の範囲と平均で曲線を描く。
    """
    compressor, rhs = part
    latent_names = group_latents(group)
    files: dict[str, dict] = {
        "compressor/own.json": compressor.describe(),
        "rhs/own.json": rhs.describe(),
    }

    def decode(ranges: list[tuple[float, float]], center: np.ndarray) -> dict:
        return {
            "gates": group.gates,
            "order": config.cell_type.states,
            "axes": decode_curves(compressor, latent_names, ranges, center),
        }

    if data is None:
        if group.rhs != "kam":
            raise ValueError(f"{group.compressor} の群は学習データの上で書き出す")
        low, high = compressor.psi_range
        files["compressor/decode.json"] = decode(
            [(low, high)], np.array([(low + high) / 2])
        )
        return files, {}
    net = config._net()
    ids = config.train_ids()
    gates = _group_gates(config, group, data)
    latents = [np.asarray(compressor.encode(g)) for g in gates]
    recons = [np.asarray(compressor.decode(jnp.asarray(z))) for z in latents]
    every = np.concatenate(latents, axis=0)
    low, high = every.min(0), every.max(0)
    ranges = [(float(lo), float(hi)) for lo, hi in zip(low, high, strict=True)]
    files["compressor/decode.json"] = decode(ranges, every.mean(0))
    if group.compressor == "ae":
        stacked = np.concatenate(gates, axis=0)
        # 図は縦横を同じ範囲で描くので、格子も群の全ゲートを合わせた共通の範囲で作る
        common = _padded(float(stacked.min()), float(stacked.max()))
        gate_ranges = [common] * len(group.gates)
        files["compressor/plane.json"] = {
            "planes": gate_planes(
                compressor, group.gates, latent_names, gate_ranges, stacked.mean(0)
            )
        }
    field = rhs_field(config, group, part, data, net.nodes[ids[0]].resolved_params)
    if field is not None:
        files["rhs/field.json"] = field
    fits = {}
    for pos, comp_id in enumerate(ids):
        mse = float(np.mean((gates[pos] - recons[pos]) ** 2))
        fits[comp_id] = CompFit(
            latent=latents[pos],
            recon_rmse=np.sqrt(np.mean((gates[pos] - recons[pos]) ** 2, axis=1)),
            summary={
                "reconstruction_mse": mse,
                "reconstruction_mse_ratio": mse / float(np.var(gates[pos])),
            },
        )
    return files, fits
