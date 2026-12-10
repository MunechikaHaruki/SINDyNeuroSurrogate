"""サロゲートの学習・置換・書き出し。

テスト専用の学習の設定は、手元の resolve.ts が書いて送った resolved/tests.json
(場所は SINDY_RESOLVED) から読む
(宣言は読まない)。
"""

import dataclasses
import io
import json
import os
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sympy.core.function import AppliedUndef

from neurosurrogate.physics.cells import CELLS, NETS, OpCost, column_cell
from neurosurrogate.physics.kam import KamCompressor, KamRhs, absorbed
from neurosurrogate.physics.simulate import (
    EvalSeries,
    SimSpec,
    gate_matrix,
    potential,
    simulate,
)
from neurosurrogate.spikes import FEATURES, spike_features
from neurosurrogate.spikes import main as spikes_main
from neurosurrogate.surrogate.closure import Closure
from neurosurrogate.surrogate.compress import AE, fit_ae
from neurosurrogate.surrogate.model import (
    Config,
    Surrogate,
    applicable,
    describe_group,
    fit,
    fit_group,
    group_latents,
    latent_slopes,
    rejections,
    replace,
    summary,
    surrogate_cell,
    surrogate_column_cell,
)
from neurosurrogate.surrogate.sindy import SINDy
from neurosurrogate.surrogate.ude import UDE

TESTS = Path(os.environ.get("SINDY_RESOLVED", "SINDY_RESOLVED が無い")) / "tests.json"


@cache
def _tests() -> dict[str, Any]:
    tests: dict[str, Any] = json.loads(TESTS.read_text())
    return tests


def declared_config(name: str) -> dict:
    """テスト専用の学習の設定。"""
    config: dict = _tests()[name]
    return config


@cache
def fit_declared(name: str) -> Surrogate:
    """テスト専用の学習を回す (決定的なので使い回す)。"""
    return fit(declared_config(name))


def _dc(target: str, value: float = 3.0, duration: float = 40.0) -> SimSpec:
    return SimSpec(
        target=target,
        current_type="lin&steady",
        dt=0.01,
        current_params={"silence_duration": 10.0, "duration": duration, "value": value},
    )


# --- 恒等サロゲート: 圧縮を恒等、右辺を真の式にすると元のモデルと一致する --------


class _Identity:
    """encode・decode が素通しの圧縮器。"""

    def __init__(self, gate_inits: list[float]) -> None:
        self.gate_inits = gate_inits

    def encode(self, x):
        return x

    def decode(self, z):
        return z

    def opcost(self) -> OpCost:
        return OpCost()


class _Exact:
    """群のゲートの真の微分を返す右辺。ゲートは自分の値と V だけで動くものに限る。"""

    def __init__(self, cell: str, gates: list[str], params) -> None:
        derivs = CELLS[cell].derivs
        assert derivs is not None
        self.derivs = [derivs[g] for g in gates]
        self.gates = gates
        self.params = params

    def rhs(self):
        def dz(z, v):
            s = {g: z[j] for j, g in enumerate(self.gates)}
            return jnp.stack([d(self.params, v, s) for d in self.derivs])

        return dz

    def opcost(self) -> OpCost:
        return OpCost()


# 区画の型 → その型の soma 1 区画のネット。
_SINGLE = {"HodgkinHuxley": "hh", "Traub": "traub1"}


def _identity_surrogate(cell: str, groups: list[list[str]]) -> Surrogate:
    data = {"target": _SINGLE[cell], "current_type": "train", "dt": 0.01}
    config = Config.from_dict(
        {
            "cell": cell,
            "form": "hybrid",
            "data": data,
            "groups": [{"gates": g, "compressor": "pca", "d": len(g)} for g in groups],
        }
    )
    node = NETS[_SINGLE[cell]].nodes[0]
    init = node.init
    parts = []
    for gates in groups:
        inits = [init[1 + CELLS[cell].states.index(g)] for g in gates]
        parts.append((_Identity(inits), _Exact(cell, gates, node.resolved_params)))
    return Surrogate(config, parts)


@pytest.mark.parametrize(
    ("cell", "groups"),
    [
        ("HodgkinHuxley", [["M", "H", "N"]]),
        ("HodgkinHuxley", [["H"], ["N", "M"]]),
        ("Traub", [["M", "N", "C", "A", "H", "B", "S", "R"]]),
        ("Traub", [["M", "N", "C", "A", "H", "B"]]),
        ("Traub", [["N", "H"]]),
        ("Traub", [["N", "H"], ["A", "C"], ["B"]]),
    ],
)
def test_any_grouping_with_exact_parts_reproduces_the_original(cell, groups) -> None:
    """どんな群分けでも、恒等の圧縮と真の右辺なら元のモデルと同じ電位になる。
    群の並べ直しと、元の式で解く状態の組み立てにずれが無いことの担保。"""
    s = _identity_surrogate(cell, groups)
    spec = _dc(_SINGLE[cell], value=10.0)
    original = potential(simulate(spec.run_input()), 0)
    replaced = potential(simulate(replace(s, spec.run_input(), ["soma"])), 0)
    np.testing.assert_allclose(replaced, original, rtol=0, atol=1e-9)


def test_exact_parts_give_the_slope_of_the_original() -> None:
    """恒等の圧縮と真の右辺なら、学習器の右辺は元のモデルの潜在の傾き (前進差分) と
    一致する。右辺へ渡す状態の組み立てと潜在の並びの担保。"""
    s = _identity_surrogate("Traub", [["N", "H"], ["A", "C"]])
    spec = _dc("traub1", value=10.0)
    slopes = latent_slopes(
        s, simulate(spec.run_input()), 0, spec.net.nodes[0].resolved_params
    )
    assert slopes is not None
    slope, rhs = slopes
    assert slope.shape == rhs.shape and slope.shape[1] == 4
    np.testing.assert_allclose(rhs[:-1], slope[:-1], rtol=0, atol=1e-9)
    assert np.isnan(slope[-1]).all()


# --- 宣言したテスト専用の学習 ------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "_test_hh_sindy",
        "_test_hh_hybrid",
        "_test_hh_ae",
        "_test_traub_hybrid",
        "_test_traub_hybrid_sr_physics",
        "_test_traub_hybrid_hn",
        "_test_traub_two_groups",
        "_test_traub_kam",
    ],
)
def test_declared_fit_and_replace_finitely(name: str) -> None:
    """学習した入力で置き換えて回すと有限に走る (短い学習の質までは見ない)。"""
    s = fit_declared(name)
    assert s.config.data is not None
    run = replace(s, s.config.data.run_input(), ["soma"])
    assert np.isfinite(potential(simulate(run), 0)).all()
    cell = surrogate_cell(s)
    latents = [z for group in s.config.groups for z in group_latents(group)]
    assert cell.states == latents + (
        [] if s.config.form == "sindy" else s.config.physics
    )


def test_library_gates_keep_only_those_rates() -> None:
    rhs = fit_declared("_test_traub_hybrid_hn").parts[0][1]
    assert isinstance(rhs, SINDy)
    rates = {str(f.func) for e in rhs.feature_exprs for f in e.atoms(AppliedUndef)}
    assert rates == {"alpha_n_traub", "beta_n_traub", "alpha_h_traub", "beta_h_traub"}


def test_each_group_keeps_only_its_own_rates() -> None:
    """gates を書かなければ、群の右辺のレート項は群の状態のものだけになる。"""
    (_, first), (_, second) = fit_declared("_test_traub_two_groups").parts
    for rhs, gates in [(first, "nh"), (second, "ac")]:
        assert isinstance(rhs, SINDy)
        rates = {str(f.func) for e in rhs.feature_exprs for f in e.atoms(AppliedUndef)}
        assert rates == {f"{k}_{g}_traub" for g in gates for k in ["alpha", "beta"]}


def test_two_groups_keep_their_latents_apart() -> None:
    """群の右辺は自分の潜在と V だけを使い、潜在の名前は学習器ごとに z1 から。"""
    s = fit_declared("_test_traub_two_groups")
    (_, first), (_, second) = s.parts
    for rhs in (first, second):
        assert [str(t) for t in rhs.targets] == ["z1"]
        assert all("z2" not in str(e) for e in rhs.feature_exprs)
    assert s.config.physics == ["M", "B", "S", "R", "Q", "XI"]


def test_kam_keeps_the_rest_state_and_the_spike_count() -> None:
    """KAM は静止状態で ψ = V かつ動かず、DC 入力で元のモデルと同じ回数発火する。"""
    s = fit_declared("_test_traub_kam")
    spec = _dc("traub1", value=5.0, duration=100.0)
    rest = CELLS["Traub"].inits(spec.net.nodes[0].resolved_params)
    for (compressor, rhs), group in zip(s.parts, s.config.groups, strict=True):
        assert compressor.gate_inits == pytest.approx([rest[0]], abs=1e-6)
        state = dict(zip(CELLS["Traub"].states, rest[1:], strict=True))
        p = spec.net.nodes[0].resolved_params
        assert float(rhs.rhs()(jnp.asarray([rest[0]]), rest[0], state, p)[0]) == (
            pytest.approx(0.0, abs=1e-9)
        )
        gates = np.array([[state[g] for g in group.gates]])
        decoded = np.asarray(compressor.decode(jnp.asarray(compressor.encode(gates))))
        assert decoded == pytest.approx(gates, abs=1e-6)

    def count(v: np.ndarray) -> int:
        return int(np.sum((v[:-1] < 0) & (v[1:] >= 0)))

    original = potential(simulate(spec.run_input()), 0)
    reduced = potential(simulate(replace(s, spec.run_input(), ["soma"])), 0)
    assert count(original) > 0 and count(reduced) == count(original)


def test_absorbed_gate_follows_the_membrane_and_drops_its_state() -> None:
    """m を膜電位へ吸収すると状態が 1 つ減り、初期値では元と同じ dV/dt で ψ は動かず、
    DC 入力で発火する。"""
    config = {**declared_config("_test_traub_kam"), "absorbed": ["M"]}
    s = fit(config)
    assert "M" not in s.config.physics
    cell, full = surrogate_cell(s), CELLS["Traub"]
    assert len(cell.states) == len(full.states) - 1 - sum(
        len(g.gates) - 1 for g in s.config.groups
    )
    spec = _dc("traub1", value=5.0, duration=100.0)
    p = spec.net.nodes[0].resolved_params
    init = cell.inits(p)
    dv, dx = cell.kernel(p, 0.0, init[0], jnp.asarray(init[1:]))
    rest = full.inits(p)
    dv_full, _ = full.kernel(p, 0.0, rest[0], jnp.asarray(rest[1:]))
    assert float(dv) == pytest.approx(float(dv_full), abs=1e-6)
    assert np.asarray(dx) == pytest.approx(0.0, abs=1e-6)
    moved = dict(zip(full.states, rest[1:], strict=True)) | absorbed(
        "Traub", ["M"], p, -30.0
    )
    dv_moved, _ = cell.kernel(p, 0.0, -30.0, jnp.asarray(init[1:]))
    dv_full, _ = full.kernel(
        p, 0.0, -30.0, jnp.asarray([moved[n] for n in full.states])
    )
    assert float(dv_moved) == pytest.approx(float(dv_full), rel=1e-5)
    kept = surrogate_cell(fit(declared_config("_test_traub_kam"))).opcost
    steady = full.rates["M"] + OpCost(pm=1, div=1)  # type: ignore[index]
    assert cell.opcost + full.costs["M"] == kept + steady  # type: ignore[index]
    reduced = potential(simulate(replace(s, spec.run_input(), ["soma"])), 0)
    assert int(np.sum((reduced[:-1] < 0) & (reduced[1:] >= 0))) > 0
    with pytest.raises(ValueError, match="重なって"):
        Config.from_dict({**config, "absorbed": [s.config.groups[0].gates[0]]})
    with pytest.raises(ValueError, match="電位だけ"):
        Config.from_dict({**config, "absorbed": ["XI"]})


def test_config_rejects_bad_groups() -> None:
    base = declared_config("_test_traub_hybrid")
    group = base["groups"][0]
    for groups, message in [
        ([{**group, "gates": ["X"]}], "無い状態"),
        ([{**group, "gates": ["N"]}, {**group, "gates": ["N", "H"]}], "重なって"),
        ([{**group, "rhs": "ude"}], "compressor=ae"),
        ([{**group, "compressor": "kam"}], "両方を kam"),
        (
            [{**group, "gates": ["N"], "compressor": "kam", "rhs": "kam", "d": 1}],
            "2 つ以上",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            Config.from_dict({**base, "groups": groups})
    with pytest.raises(ValueError, match="全状態"):
        Config.from_dict({**base, "form": "sindy"})


def test_ude_updates_the_autoencoder() -> None:
    s = fit_declared("_test_traub_ude")
    ae, rhs = s.parts[0]
    assert isinstance(ae, AE) and isinstance(rhs, UDE)
    gates = s.training_data["vars"].sel(gate=True, comp_id=0).to_numpy()[:, :8]
    before = fit_ae(gates, 3, epochs=20)
    assert not np.allclose(ae.dec_params["W2"], before.dec_params["W2"])
    assert len(ae.gate_inits) == 3


# --- 置換の可否 -----------------------------------------------------------------


def test_hybrid_transplants_to_every_traub19_compartment() -> None:
    """hybrid は params を入力で受けるので、密度の違う全区画へ当てられる。"""
    s = fit_declared("_test_traub_hybrid_hn")
    net = NETS["traub19"]
    assert rejections(s.config, net, net.names) == []
    spec = SimSpec(target="traub19", current_type="train", dt=0.01)
    v = potential(simulate(replace(s, spec.run_input(), net.names)), 8)
    assert np.isfinite(v).all()


def test_rejections_name_each_target_and_reason() -> None:
    sindy = fit_declared("_test_hh_sindy")  # form=sindy は params が一致する区画だけ
    traub = fit_declared("_test_traub_hybrid")
    assert "存在しない" in rejections(sindy.config, NETS["hh"], ["nowhere"])[0]
    assert "種類" in rejections(traub.config, NETS["hh"], ["soma"])[0]
    hh_series = EvalSeries(_dc("hh"), ("soma",))
    assert applicable(sindy.config, hh_series)
    assert not applicable(sindy.config, EvalSeries(_dc("hh"), ()))
    with pytest.raises(ValueError, match="名前で挙げる"):
        replace(sindy, _dc("hh").run_input(), [])


def test_replace_swaps_only_the_named_compartments() -> None:
    s = fit_declared("_test_traub_hybrid")
    run = replace(
        s,
        SimSpec(target="traub19", current_type="train", dt=0.01).run_input(),
        ["soma", "c09"],
    )
    swapped = [c.name for c in run.net.nodes if c.type.name != "Traub"]
    assert swapped == ["soma", "c09"]
    assert [c.area for c in run.net.nodes] == [c.area for c in NETS["traub19"].nodes]


# --- 書き出し -------------------------------------------------------------------


def test_a_learner_describes_itself_and_lines_up() -> None:
    s = fit_declared("_test_hh_sindy")
    [group] = s.config.groups
    files, fits = describe_group(s.config, group, s.parts[0], s.training_data)
    json.dumps(files)
    rhs = files["rhs/own.json"]
    assert rhs["kind"] == "sindy"
    assert np.shape(rhs["xi"]) == (len(rhs["targets"]), len(rhs["features"]))
    assert files["compressor/own.json"]["kind"] == "pca"
    decode = files["compressor/decode.json"]
    latents = [axis["latent"] for axis in decode["axes"]]
    assert np.shape(decode["axes"][0]["gates"]) == (len(group.gates), 201)
    assert "compressor/plane.json" not in files  # PCA の等高線は軸に垂直な直線
    assert "rhs/field.json" not in files  # 膜電位も同定する形は右辺が電流を読む
    assert list(fits) == [0]
    n_time = s.training_data.sizes["time"]
    comp_fit = fits[0]
    assert comp_fit.latent.shape == (n_time, len(latents))
    assert comp_fit.recon_rmse.shape == (n_time,)
    assert float(np.mean(comp_fit.recon_rmse**2)) == pytest.approx(
        comp_fit.summary["reconstruction_mse"]
    )


def test_a_hybrid_learner_reads_its_rhs_and_the_original_on_one_grid() -> None:
    """hybrid の学習器は、学習器の右辺と元のモデルの潜在の速さを (V, z) の同じ格子で
    書く。どちらも有限で、V を固定すると z の増える向きに正から負へ 0 を横切る
    (z が落ち着く先がある) 列を持つ。"""
    s = fit_declared("_test_traub_hybrid_hn")
    [group] = s.config.groups
    files, _ = describe_group(s.config, group, s.parts[0], s.training_data)
    field = files["rhs/field.json"]
    assert [f["latent"] for f in field["latents"]] == group_latents(group)
    for f in field["latents"]:
        shape = (len(f["z"]), len(field["V"]))
        for name in ("learned", "original"):
            grid = np.asarray(f[name])
            assert grid.shape == shape and np.all(np.isfinite(grid))
            falls = (grid[:-1] > 0) & (grid[1:] <= 0)
            assert falls.any(axis=0).any()


def test_an_ae_grid_covers_every_gate_on_one_common_range() -> None:
    """AE の等高線の格子は、群のゲート 2 本ずつの平面ごとに、縦横が同じ範囲で、群の
    全ゲートの学習データの値を両端の外まで覆う (図を縦横同じ縮尺で描くため)。"""
    s = fit_declared("_test_hh_ae")
    [group] = s.config.groups
    files, _ = describe_group(s.config, group, s.parts[0], s.training_data)
    planes = files["compressor/plane.json"]["planes"]
    assert len(planes) == 3  # M・H・N の 2 本ずつ
    positions = s.config.positions(group)
    values = np.concatenate(
        [gate_matrix(s.training_data, i)[:, positions] for i in s.config.train_ids()]
    )
    for plane in planes:
        assert plane["xs"] == plane["ys"]
        assert plane["xs"][0] < values.min() and plane["xs"][-1] > values.max()
        assert len(plane["latents"]) == group.d


def test_a_kam_learner_describes_itself_without_training_data() -> None:
    """KAM の学習器は学習データを読まずに書き出す。

    圧縮器は群ごとの式(10)の左辺だけを持ち、decode は ψ の範囲を掃く。右辺は学習しない
    ので右辺の格子は書かない。学習区画の CompFit は無い。
    """
    s = fit_declared("_test_traub_kam")
    for group, part in zip(s.config.groups, s.parts, strict=True):
        alone = Config.from_dict(
            {**s.config.to_dict(), "data": None, "groups": [group.__dict__]}
        )
        files, fits = describe_group(alone, group, part, None)
        assert fits == {}
        own = files["compressor/own.json"]
        assert set(own) == {"kind", "criterion"}
        assert own["criterion"] >= 0
        [axis] = files["compressor/decode.json"]["axes"]
        assert (axis["z"][0], axis["z"][-1]) == part[0].psi_range
        assert "rhs/field.json" not in files


def test_a_learner_does_not_depend_on_the_other_groups() -> None:
    """2 つの群の学習器は、その群だけの設定で学習したものと同じ (潜在も z1 から)。"""
    s = fit_declared("_test_traub_two_groups")
    data = s.training_data
    for group, part in zip(s.config.groups, s.parts, strict=True):
        alone = Config.from_dict({**s.config.to_dict(), "groups": [group.__dict__]})
        files, _ = describe_group(alone, group, part, data)
        assert [axis["latent"] for axis in files["compressor/decode.json"]["axes"]] == [
            f"{'+'.join(g.lower() for g in group.gates)}.z1"
        ]
        refit = describe_group(alone, group, fit_group(alone, group, data), data)[0]
        assert refit["rhs/own.json"] == files["rhs/own.json"]
    assert [g.gates for g in s.config.groups] == [["N", "H"], ["A", "C"]]
    assert surrogate_cell(s).states[:2] == ["n+h.z1", "a+c.z1"]


def test_summary_counts_the_decode_and_the_physics() -> None:
    s = fit_declared("_test_traub_hybrid_hn")
    result = summary(s)
    assert "cost/surr-orig/mul" in result and "nnz" not in result
    compressor, rhs = s.parts[0]
    cell = CELLS["Traub"]
    assert cell.costs is not None and cell.dv_cost is not None
    expected = compressor.opcost() + rhs.opcost() + cell.dv_cost
    for state in s.config.physics:
        expected = expected + cell.costs[state]
    assert surrogate_cell(s).opcost == expected


def test_spike_features_count_the_spikes_of_one_trace() -> None:
    spec = _dc("hh", value=10.0)
    v = potential(simulate(spec.run_input()), 0)
    features = spike_features(v, spec.dt)
    assert set(features) == set(FEATURES)
    peaks = features["peak_indices"]
    assert len(peaks) > 0 and len(features["peak_voltage"]) == len(peaks)
    assert spike_features(np.full_like(v, -65.0), spec.dt)["peak_indices"] == []


def test_spike_features_cut_the_stdin_into_traces(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """標準入力の波形を header の長さで切り、波形ごとの特徴量を JSON で書く。"""
    spec = _dc("hh", value=10.0)
    v = potential(simulate(spec.run_input()), 0)
    flat = np.full(50, -65.0)
    raw = np.concatenate([v, flat]).astype("<f8").tobytes()
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(raw)))
    header = [{"dt": spec.dt, "n": len(v)}, {"dt": spec.dt, "n": len(flat)}]
    spikes_main(json.dumps(header))
    found = json.loads(capsys.readouterr().out)
    assert found[0]["peak_indices"] == spike_features(v, spec.dt)["peak_indices"]
    assert found[1]["peak_indices"] == []


def test_resolved_series_resolve() -> None:
    """送る評価の spec (resolved/ の sim/<系列>/<列>/<点>.json) は、電流と置換する
    区画まで名前で解ける。"""
    files = sorted(TESTS.parent.glob("*/sim/*/*/*.json"))
    assert files
    for file in files:
        sim = json.loads(file.read_text())
        targets = sim["model"]["replace_targets"] if sim["model"] else []
        series = EvalSeries.from_dict({**sim["input"], "replace_targets": targets})
        assert len(series.spec.current()) > 0
        assert set(series.replace_targets) <= set(series.spec.net.names)


@pytest.mark.parametrize("name", ["_test_traub_kam", "_test_traub_two_groups"])
def test_the_column_kernel_matches_the_cell_kernel(name: str) -> None:
    """GPU 用の右辺 (名前 → 値) は、置換に使う区画の右辺と同じ値を返す。"""
    s = fit_declared(name)
    spec = _dc("traub1", value=5.0, duration=50.0)
    run = replace(s, spec.run_input(), ["soma"])
    comp = run.net.nodes[0]
    column = surrogate_column_cell(s, comp)
    x = np.asarray(comp.init[1:], dtype=np.float64) * 1.01
    v, u = float(comp.init[0]) + 3.0, 5.0
    dv, ds = comp.type.kernel(comp.resolved_params, u, v, jnp.asarray(x))
    states = dict(zip(column.states, x, strict=True))
    cdv, cds = column.kernel(comp.resolved_params, u, v, states)
    assert float(cdv) == pytest.approx(float(dv), rel=1e-12)
    got = [float(cds[n]) for n in column.states]
    assert got == pytest.approx(np.asarray(ds).tolist(), rel=1e-10, abs=1e-14)
    assert column.latent == column.states[: len(column.latent)]
    assert column.latent
    # 作り直すゲートは持ち越さない
    assert column.decoded and not set(column.decoded) & set(column.states)


def test_a_column_does_not_carry_states_that_its_channels_do_not_use() -> None:
    """19 区画では、最大コンダクタンスが 0 の電流の状態を持ち越さない。それを動かしても膜電位は変わらない。"""
    net = NETS["traub19"]
    idle = {node.name: column_cell(node).idle for node in net.nodes}
    assert idle["soma"] == []
    assert sorted(idle["c05"]) == ["A", "B"]
    assert sorted(idle["c01"]) == ["A", "B", "H", "M", "N"]
    assert sorted(idle["c00"]) == sorted(column_cell(net.nodes[0]).states)
    for node in net.nodes:
        column = column_cell(node)
        base = dict(zip(column.states, node.init[1:], strict=True))
        moved = {n: (x * 0.5 + 0.3 if n in column.idle else x) for n, x in base.items()}
        v, u = float(node.init[0]) + 3.0, 5.0
        dv, _ = column.kernel(node.resolved_params, u, v, base)
        moved_dv, _ = column.kernel(node.resolved_params, u, v, moved)
        assert float(moved_dv) == float(dv), node.name


def test_the_original_column_kernel_matches_the_cell_kernel() -> None:
    """元のモデルの GPU 用の右辺は、区画の右辺と同じ値を返し、潜在を持たない。"""
    comp = NETS["traub1"].nodes[0]
    column = column_cell(comp)
    x = np.asarray(comp.init[1:], dtype=np.float64)
    dv, ds = comp.type.kernel(comp.resolved_params, 5.0, -50.0, jnp.asarray(x))
    states = dict(zip(column.states, x, strict=True))
    cdv, cds = column.kernel(comp.resolved_params, 5.0, -50.0, states)
    assert float(cdv) == pytest.approx(float(dv), rel=1e-12)
    assert [float(cds[n]) for n in column.states] == pytest.approx(
        np.asarray(ds).tolist()
    )
    assert column.latent == []
    assert column.decoded == []


# --- 閉包 (Galerkin + 補正) ------------------------------------------------------


def test_closure_starts_from_galerkin_and_learns_finitely() -> None:
    """係数 0 の閉包の右辺は、decode したゲートを元の式で動かして PCA の向きへ射影した
    Galerkin の項そのもの。学習した係数と窓の損失は有限で、置き換えても有限に解ける。"""
    s = fit_declared("_test_traub_closure")
    compressor, rhs = s.parts[0]
    assert isinstance(rhs, Closure)
    assert np.all(np.isfinite(rhs.xi)) and rhs.xi.shape[0] == 1
    assert all(np.isfinite(v) for v in rhs.losses.values())
    node = s.config.train_node()
    params, derivs = node.resolved_params, CELLS["Traub"].derivs
    assert derivs is not None
    z, v = jnp.asarray([0.1]), jnp.asarray(-50.0)
    full = dict(zip(CELLS["Traub"].states, node.init[1:], strict=True))
    st = {**full, **dict(zip(rhs.gates, compressor.decode(z), strict=True))}
    galerkin = jnp.asarray(rhs.components) @ jnp.stack(
        [derivs[g](params, v, st) for g in rhs.gates]
    )
    zero = rhs.with_xi(np.zeros_like(rhs.xi)).rhs()(z, v, st, params)
    assert np.allclose(np.asarray(zero), np.asarray(galerkin))
    run = replace(s, _dc("traub1", value=5.0).run_input(), ["soma"])
    assert np.all(np.isfinite(simulate(run)["vars"].to_numpy()))


def test_galerkin_is_the_closure_without_its_correction() -> None:
    """Galerkin だけの右辺は補正を持たず、係数 0 の閉包と同じ dz/dt を返す。"""
    s = fit_declared("_test_traub_galerkin")
    compressor, rhs = s.parts[0]
    assert isinstance(rhs, Closure) and rhs.correction is None
    assert rhs.describe() == {"kind": "galerkin"}
    closure = fit_declared("_test_traub_closure").parts[0][1]
    node = s.config.train_node()
    z, v = jnp.asarray([0.1]), jnp.asarray(-50.0)
    full = dict(zip(CELLS["Traub"].states, node.init[1:], strict=True))
    st = {**full, **dict(zip(rhs.gates, compressor.decode(z), strict=True))}
    params = node.resolved_params
    zero = closure.with_xi(np.zeros_like(closure.xi)).rhs()(z, v, st, params)
    assert np.allclose(np.asarray(rhs.rhs()(z, v, st, params)), np.asarray(zero))
    run = replace(s, _dc("traub1", value=5.0).run_input(), ["soma"])
    assert np.all(np.isfinite(simulate(run)["vars"].to_numpy()))


def test_galerkin_weighted_by_current_projects_like_kam() -> None:
    """膜電位への効きで重み付けた射影は、Σ D_i ẋ_i / Σ D_i w_i (KAM の式(6) の向き)。"""
    s = fit_declared("_test_traub_galerkin")
    compressor, plain = s.parts[0]
    rhs = dataclasses.replace(plain, projection="current")
    assert rhs.describe() == {"kind": "galerkin", "projection": "current"}
    node = s.config.train_node()
    z, v = jnp.asarray([0.1]), jnp.asarray(-50.0)
    full = dict(zip(CELLS["Traub"].states, node.init[1:], strict=True))
    st = {**full, **dict(zip(rhs.gates, compressor.decode(z), strict=True))}
    p = node.resolved_params
    derivs, dv = CELLS["Traub"].derivs, CELLS["Traub"].dv
    assert derivs is not None and dv is not None
    rates = np.array([float(derivs[g](p, v, st)) for g in rhs.gates])
    d = np.array(
        [
            float(jax.grad(lambda x, g=g: dv(p, 0.0, v, {**st, g: x}))(st[g]))
            for g in rhs.gates
        ]
    )
    want = d @ rates / (d @ np.asarray(rhs.components)[0])
    assert np.allclose(np.asarray(rhs.rhs()(z, v, st, p)), [want])


def test_kam_closure_starts_from_kam() -> None:
    """KAM ＋ 補正は、係数 0 なら KAM の dψ/dt そのもの。学習しても有限に解ける。"""
    s = fit_declared("_test_traub_kam_closure")
    compressor, rhs = s.parts[0]
    assert isinstance(compressor, KamCompressor) and isinstance(rhs, Closure)
    assert rhs.base == "kam" and rhs.components is None
    assert all(np.isfinite(v) for v in rhs.losses.values())
    node = s.config.train_node()
    z, v = jnp.asarray([-60.0]), jnp.asarray(-50.0)
    full = dict(zip(CELLS["Traub"].states, node.init[1:], strict=True))
    st = {**full, **dict(zip(rhs.gates, compressor.decode(z), strict=True))}
    p = node.resolved_params
    zero = rhs.with_xi(np.zeros_like(rhs.xi)).rhs()(z, v, st, p)
    kam = KamRhs("Traub", rhs.gates).rhs()(z, v, st, p)
    assert np.allclose(np.asarray(zero), np.asarray(kam))
    run = replace(s, _dc("traub1", value=5.0).run_input(), ["soma"])
    assert np.all(np.isfinite(simulate(run)["vars"].to_numpy()))


def test_closure_learning_the_pca_keeps_it_orthonormal() -> None:
    """PCA の向きも学ぶ閉包は、学んだ向きが単位の長さで、閉包の射影と同じ向きを使う。"""
    s = fit_declared("_test_traub_closure_learn")
    compressor, rhs = s.parts[0]
    w = np.asarray(compressor.components)
    assert np.allclose(w @ w.T, np.eye(len(w)), atol=1e-5)
    assert np.allclose(np.asarray(rhs.components), w)
    assert all(np.isfinite(v) for v in rhs.losses.values())
    run = replace(s, _dc("traub1", value=5.0).run_input(), ["soma"])
    assert np.all(np.isfinite(simulate(run)["vars"].to_numpy()))


def test_anchored_kam_closure_vanishes_where_psi_equals_v() -> None:
    """補正に (ψ − V) を掛けた KAM ＋ 補正は、ψ = V で係数によらず KAM と同じ dψ/dt。"""
    s = fit_declared("_test_traub_kam_anchor")
    compressor, rhs = s.parts[0]
    assert rhs.anchor and rhs.describe()["anchor"] is True
    node = s.config.train_node()
    p = node.resolved_params
    full = dict(zip(CELLS["Traub"].states, node.init[1:], strict=True))
    kam = KamRhs("Traub", rhs.gates).rhs()
    some = rhs.with_xi(np.ones_like(rhs.xi)).rhs()
    for psi, v in [(-50.0, -50.0), (-60.0, -50.0)]:
        z, vj = jnp.asarray([psi]), jnp.asarray(v)
        st = {**full, **dict(zip(rhs.gates, compressor.decode(z), strict=True))}
        same = np.allclose(np.asarray(some(z, vj, st, p)), np.asarray(kam(z, vj, st, p)))
        assert same == (psi == v)
