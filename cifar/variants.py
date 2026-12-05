PARAMS = ("raw_log", "direct_ratio", "log_moment", "root_moment", "direct_moment")


def _row(name, family, param, weight, heads, cons, lam, link):
    return {
        "name": name,
        "family": family,
        "param": param,
        "weight": weight,
        "heads": int(heads),
        "cons": cons,
        "lam": float(lam),
        "link": link,
    }


def _lam_tag(lam):
    if abs(float(lam) - 0.1) < 1e-8:
        return "p0p1"
    if abs(float(lam) - (1.0 / 3.0)) < 1e-6:
        return "p1o3"
    if abs(float(lam) - 1.0) < 1e-8:
        return "p1"
    raise ValueError(lam)


def build():
    rows = []
    for link in ("unbounded", "bounded"):
        rows.append(_row(f"a0_{link}", "mean", "direct", "equal", 1, "none", 0.0, link))
    rows.append(_row("b_equal", "ratio", "raw_log", "equal", 3, "none", 0.0, "unbounded"))
    rows.append(_row("b_stepnorm", "ratio", "raw_log", "dyn_norm", 3, "none", 0.0, "unbounded"))
    for link in ("unbounded", "bounded"):
        for weight in ("equal", "step"):
            for param in PARAMS:
                rows.append(
                    _row(
                        f"c_{weight}_{param}_{link}",
                        "hybrid_ratio",
                        param,
                        weight,
                        3,
                        "none",
                        0.0,
                        link,
                    )
                )
    for link in ("unbounded", "bounded"):
        for weight in ("equal", "step"):
            for param in PARAMS:
                rows.append(
                    _row(
                        f"d_{weight}_{param}_{link}",
                        "hybrid_moment",
                        param,
                        weight,
                        3,
                        "none",
                        0.0,
                        link,
                    )
                )
    anchors = (
        ("ce_raw", "hybrid_ratio", "raw_log", "equal"),
        ("cs_raw", "hybrid_ratio", "raw_log", "step"),
        ("ce_root", "hybrid_ratio", "root_moment", "equal"),
        ("cs_root", "hybrid_ratio", "root_moment", "step"),
    )
    modes = (
        ("sym", 0.1),
        ("sym", 1.0 / 3.0),
        ("sym", 1.0),
        ("step", 1.0 / 3.0),
        ("anchor", 1.0 / 3.0),
    )
    for tag, family, param, weight in anchors:
        for mode, lam in modes:
            rows.append(
                _row(
                    f"cons_{mode}_{_lam_tag(lam)}_{tag}",
                    family,
                    param,
                    weight,
                    3,
                    mode,
                    lam,
                    "unbounded",
                )
            )
    return rows


A0 = "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/s0/a0_bounded/best_ema.pt"
FOCUS_ROOT = "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/focus/s0"


def _focus(name, family, param, heads, **kw):
    row = _row(name, family, param, kw.pop("weight", "step"), heads, "none", 0.0, "bounded")
    row["init"] = kw.pop("init", "")
    row["freeze"] = list(kw.pop("freeze", []))
    row["higher_only"] = bool(kw.pop("higher_only", False))
    row["higher_scale"] = float(kw.pop("higher_scale", 1.0))
    row["l2_scale"] = float(kw.pop("l2_scale", 1.0))
    row["l3_scale"] = float(kw.pop("l3_scale", 1.0))
    row["kernel"] = str(kw.pop("kernel", "none"))
    row["kernel_lam"] = float(kw.pop("kernel_lam", 0.0))
    row["kernel_only"] = bool(kw.pop("kernel_only", False))
    row["distill_alpha"] = float(kw.pop("distill_alpha", 0.0))
    row["id_lam"] = float(kw.pop("id_lam", 0.0))
    row["trunk_lr"] = float(kw.pop("trunk_lr", 1.0))
    row["epochs"] = int(kw.pop("epochs", 200))
    row["size"] = int(kw.pop("size", 32))
    if kw:
        raise ValueError(kw)
    return row


def focus_rows():
    warm = f"{FOCUS_ROOT}/c8_warm/ema_final.pt"
    m2 = f"{FOCUS_ROOT}/c9_m2/ema_final.pt"
    m3 = f"{FOCUS_ROOT}/c9_m3/ema_final.pt"
    fr = ["trunk", "h0"]
    return [
        _focus("c1_frozen_m2_rkl", "hybrid_ratio", "root_moment", 2, higher_only=True, freeze=fr, init=A0),
        _focus("c2_frozen_m23_rkl", "hybrid_ratio", "root_moment", 3, higher_only=True, freeze=fr, init=A0),
        _focus("c3_frozen_m2_mkl", "hybrid_moment", "root_moment", 2, higher_only=True, freeze=fr, init=A0),
        _focus("c4_frozen_m23_mkl", "hybrid_moment", "root_moment", 3, higher_only=True, freeze=fr, init=A0),
        _focus("c7_scaled_rkl", "hybrid_ratio", "root_moment", 3, higher_scale=0.01),
        _focus("c8_warm", "hybrid_ratio", "root_moment", 3, higher_only=True, freeze=fr, init=A0, epochs=100),
        _focus("c8_joint", "hybrid_ratio", "root_moment", 3, init=warm, trunk_lr=0.1, epochs=200),
        _focus("c9_m2", "hybrid_ratio", "root_moment", 2, higher_only=True, freeze=fr, init=A0),
        _focus("c9_m3", "hybrid_ratio", "root_moment", 3, higher_only=True, l2_scale=0.0, freeze=fr + ["h1"], init=m2),
        _focus("c9_ft", "hybrid_ratio", "root_moment", 3, higher_only=True, l3_scale=0.1, freeze=fr, init=m3, epochs=40),
        _focus("c10_valid_rkl", "hybrid_ratio", "valid_shape", 3),
        _focus("c11_valid_mkl", "hybrid_moment", "valid_shape", 3),
        _focus("c12_nb_ce", "hybrid_ratio", "valid_shape", 2, kernel="nb", kernel_only=True, freeze=fr, init=A0),
        _focus("c13_twopois_ce", "hybrid_ratio", "valid_shape", 3, kernel="twopois", kernel_only=True, freeze=fr, init=A0),
        _focus("c14_mkl_ce_p0p1", "hybrid_moment", "root_moment", 3, higher_only=True, kernel="twopois", kernel_lam=0.1, freeze=fr, init=A0),
        _focus("c14_mkl_ce_p1", "hybrid_moment", "root_moment", 3, higher_only=True, kernel="twopois", kernel_lam=1.0, freeze=fr, init=A0),
        _focus("c15_mixed", "hybrid_mixed", "root_moment", 3),
        _focus("c16_distill", "hybrid_ratio", "root_moment", 3, higher_only=True, freeze=fr, init=A0, distill_alpha=0.1),
    ]


def focus_sequences():
    rows = focus_rows()
    name_to_i = {row["name"]: i for i, row in enumerate(rows)}
    singles = [
        "c1_frozen_m2_rkl",
        "c2_frozen_m23_rkl",
        "c3_frozen_m2_mkl",
        "c4_frozen_m23_mkl",
        "c7_scaled_rkl",
        "c10_valid_rkl",
        "c11_valid_mkl",
        "c12_nb_ce",
        "c13_twopois_ce",
        "c14_mkl_ce_p0p1",
        "c14_mkl_ce_p1",
        "c15_mixed",
        "c16_distill",
    ]
    seqs = [[name_to_i[name]] for name in singles]
    seqs.append([name_to_i["c8_warm"], name_to_i["c8_joint"]])
    seqs.append([name_to_i["c9_m2"], name_to_i["c9_m3"], name_to_i["c9_ft"]])
    return seqs


A0_TIER1 = (
    "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/gmax/lbd100/s0/a0_bounded/best_ema.pt"
)


def head_ablation_rows():
    """Same extra budget on the seed-0 mean checkpoint.

    r1 continues mean-only training. r2 trains only the new moment heads.
    r3 trains the trunk and all heads together.
    """
    base = A0_TIER1
    return [
        _focus("r1_mean_continue", "mean", "direct", 1, init=base, epochs=16),
        _focus(
            "r2_frozen_m23",
            "hybrid_moment",
            "root_moment",
            3,
            higher_only=True,
            freeze=["trunk", "h0"],
            init=base,
            epochs=16,
        ),
        _focus(
            "r3_joint",
            "hybrid_moment",
            "root_moment",
            3,
            higher_only=False,
            freeze=[],
            init=base,
            epochs=16,
        ),
    ]


def tier1_rows():
    fr = ["trunk", "h0"]

    def add(name, family, heads, beta2=None, beta3=None):
        row = _focus(
            name,
            family,
            "root_moment",
            heads,
            higher_only=True,
            freeze=fr,
            init=A0_TIER1,
            weight="step",
            epochs=200,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        return row

    return [
        add("m2_ratio", "hybrid_ratio", 2),
        add("m2_moment", "hybrid_moment", 2, beta2=1.0),
        add("m2_beta05", "hybrid_moment", 2, beta2=0.5),
        add("m2_is", "hybrid_moment", 2, beta2=0.0),
        add("m23_beta05", "hybrid_moment", 3, beta2=0.5, beta3=0.5),
        add("m23_moment", "hybrid_moment", 3, beta2=1.0, beta3=1.0),
        add("m23_ratio", "hybrid_ratio", 3),
        add("mix_b05_mkl", "hybrid_moment", 3, beta2=0.5, beta3=1.0),
        add("mix_ratio_b05", "hybrid_mixed", 3, beta3=0.5),
    ]


A0_C100 = (
    "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g{gamma}/s0/a0_bounded/best_ema.pt"
)


def c100_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    init = A0_C100.format(gamma=gamma)
    fr = ["trunk", "h0"]

    def add(name, family, heads, beta2=None, beta3=None):
        row = _focus(
            name,
            family,
            "root_moment",
            heads,
            higher_only=True,
            freeze=fr,
            init=init,
            weight="step",
            epochs=200,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        return row

    return [
        add("m2_ratio", "hybrid_ratio", 2),
        add("m2_moment", "hybrid_moment", 2, beta2=1.0),
        add("m2_beta05", "hybrid_moment", 2, beta2=0.5),
        add("m2_is", "hybrid_moment", 2, beta2=0.0),
        add("m23_beta05", "hybrid_moment", 3, beta2=0.5, beta3=0.5),
        add("m23_moment", "hybrid_moment", 3, beta2=1.0, beta3=1.0),
        add("m23_ratio", "hybrid_ratio", 3),
        add("mix_b05_mkl", "hybrid_moment", 3, beta2=0.5, beta3=1.0),
        add("mix_ratio_b05", "hybrid_mixed", 3, beta3=0.5),
    ]


def open_rows(init):
    fr = ["trunk"]

    def add(name, family, param, heads, beta2=None, beta3=None):
        row = _focus(
            name,
            family,
            param,
            heads,
            higher_only=False,
            freeze=fr,
            init=init,
            weight="step",
            epochs=200,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        return row

    return [
        add("m2_moment_open", "hybrid_moment", "root_moment", 2, beta2=1.0),
        add("m23_moment_open", "hybrid_moment", "root_moment", 3, beta2=1.0, beta3=1.0),
        add("m23_beta05_open", "hybrid_moment", "root_moment", 3, beta2=0.5, beta3=0.5),
        add("vs_moment_open", "hybrid_moment", "valid_shape", 3, beta2=1.0, beta3=1.0),
        add("vs_beta05_open", "hybrid_moment", "valid_shape", 3, beta2=0.5, beta3=0.5),
    ]


LOSS_GRID = (
    ("m2_ratio", "hybrid_ratio", 2, None, None),
    ("m2_moment", "hybrid_moment", 2, 1.0, None),
    ("m2_beta05", "hybrid_moment", 2, 0.5, None),
    ("m2_is", "hybrid_moment", 2, 0.0, None),
    ("m23_beta05", "hybrid_moment", 3, 0.5, 0.5),
    ("m23_moment", "hybrid_moment", 3, 1.0, 1.0),
    ("m23_ratio", "hybrid_ratio", 3, None, None),
    ("mix_b05_mkl", "hybrid_moment", 3, 0.5, 1.0),
    ("mix_ratio_b05", "hybrid_mixed", 3, None, 0.5),
)

LINK_MODES = (
    ("id", "root_moment", 1.0),
    ("vs", "valid_shape", 0.0),
    ("both", "valid_shape", 1.0),
)


def link_rows(init):
    rows = []
    for name, family, heads, beta2, beta3 in LOSS_GRID:
        for mode, param, id_lam in LINK_MODES:
            row = _focus(
                f"{name}_{mode}",
                family,
                param,
                heads,
                higher_only=False,
                freeze=["trunk"],
                init=init,
                weight="step",
                epochs=200,
                id_lam=id_lam,
            )
            if beta2 is not None:
                row["beta2"] = float(beta2)
            if beta3 is not None:
                row["beta3"] = float(beta3)
            rows.append(row)
    return rows


def cifar_link_rows():
    return link_rows(A0_TIER1)


def c100_link_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    return link_rows(A0_C100.format(gamma=gamma))


def openm1_rows():
    return open_rows(A0_TIER1)


def c100_open_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    init = A0_C100.format(gamma=gamma)
    return open_rows(init)


SG_LOSSES = ("m23_moment", "m23_beta05", "mix_b05_mkl", "mix_ratio_b05")
MATCH_U3 = (
    "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g100_trainp3/s0/a0_bounded/best_ema.pt"
)


def _loss_spec(name):
    for row in LOSS_GRID:
        if row[0] == name:
            return row
    raise KeyError(name)


def l1_rows(init, size=32):
    row = _focus(
        "m1_l1",
        "mean",
        "direct",
        1,
        freeze=["trunk"],
        init=init,
        epochs=200,
        weight="equal",
        size=size,
    )
    return [row]


def sg_rows(init, size=32):
    rows = []
    for name in SG_LOSSES:
        _n, family, heads, beta2, beta3 = _loss_spec(name)
        for mode, id_lam in (("vs", 0.0), ("both", 1.0)):
            row = _focus(
                f"{name}_{mode}_sg",
                family,
                "valid_shape_sg",
                heads,
                higher_only=False,
                freeze=["trunk"],
                init=init,
                weight="step",
                epochs=200,
                id_lam=id_lam,
                size=size,
            )
            if beta2 is not None:
                row["beta2"] = float(beta2)
            if beta3 is not None:
                row["beta3"] = float(beta3)
            rows.append(row)
    return rows


def matchh_rows(init, size=32):
    rows = []
    for name in SG_LOSSES:
        _n, family, heads, beta2, beta3 = _loss_spec(name)
        row = _focus(
            f"{name}_both",
            family,
            "valid_shape",
            heads,
            higher_only=False,
            freeze=["trunk"],
            init=init,
            weight="step",
            epochs=200,
            id_lam=1.0,
            size=size,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        rows.append(row)
    return rows


def _img_data():
    return __import__("os").environ.get("IMG_DATA", "tiny")


def _img_init(gamma):
    data = _img_data()
    return (
        "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/"
        f"{data}/g{int(gamma)}/s0/a0_bounded/best_ema.pt"
    )


def _with_size(rows, size):
    out = []
    for row in rows:
        item = dict(row)
        item["size"] = int(size)
        item["init"] = item.get("init") or ""
        out.append(item)
    return out


def img_frozen_rows():
    gamma = int(__import__("os").environ.get("IMG_GAMMA", "100"))
    rows = c100_rows()
    init = _img_init(gamma)
    for row in rows:
        row["init"] = init
        row["size"] = 64
    return rows


def img_open_rows():
    gamma = int(__import__("os").environ.get("IMG_GAMMA", "100"))
    rows = open_rows(_img_init(gamma))
    for row in rows:
        row["size"] = 64
    return rows


def img_link_rows():
    gamma = int(__import__("os").environ.get("IMG_GAMMA", "100"))
    rows = link_rows(_img_init(gamma))
    for row in rows:
        row["size"] = 64
    return rows


def img_l1_rows():
    gamma = int(__import__("os").environ.get("IMG_GAMMA", "100"))
    return l1_rows(_img_init(gamma), 64)


def img_sg_rows():
    gamma = int(__import__("os").environ.get("IMG_GAMMA", "100"))
    return sg_rows(_img_init(gamma), 64)


def img_matchh_rows():
    data = _img_data()
    init = (
        "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/"
        f"{data}/g100_trainp3/s0/a0_bounded/best_ema.pt"
    )
    return matchh_rows(init, 64)


def cifar_l1_rows():
    return l1_rows(A0_TIER1, 32)


def c100_l1_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    return l1_rows(A0_C100.format(gamma=gamma), 32)


def cifar_sg_rows():
    return sg_rows(A0_TIER1, 32)


def c100_sg_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    return sg_rows(A0_C100.format(gamma=gamma), 32)


def c100_matchh_rows():
    return matchh_rows(MATCH_U3, 32)


def free_rows(init):
    rows = []
    for name, family, heads, beta2, beta3 in LOSS_GRID:
        row = _focus(
            f"{name}_free",
            family,
            "root_moment",
            heads,
            higher_only=False,
            freeze=[],
            init=init,
            weight="step",
            epochs=200,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        rows.append(row)
    return rows


def cifar_free_rows():
    return free_rows(A0_TIER1)


def c100_free_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    return free_rows(A0_C100.format(gamma=gamma))


def eq_rows(init, size=32):
    rows = []
    for name, family, heads, beta2, beta3 in LOSS_GRID:
        row = _focus(
            f"{name}_eq",
            family,
            "root_moment",
            heads,
            higher_only=False,
            freeze=[],
            init=init,
            weight="equal",
            epochs=200,
            size=size,
        )
        if beta2 is not None:
            row["beta2"] = float(beta2)
        if beta3 is not None:
            row["beta3"] = float(beta3)
        rows.append(row)
    return rows


def cifar_eq_rows():
    return eq_rows(A0_TIER1, 32)


def c100_eq_rows():
    gamma = int(__import__("os").environ.get("C100_GAMMA", "100"))
    return eq_rows(A0_C100.format(gamma=gamma), 32)


def img_eq_rows():
    return eq_rows(_img_init(100), 64)


def rows_for(group):
    if group == "focus":
        return focus_rows()
    if group == "m1l1":
        return cifar_l1_rows()
    if group == "c100m1l1":
        return c100_l1_rows()
    if group == "vssg":
        return cifar_sg_rows()
    if group == "c100vssg":
        return c100_sg_rows()
    if group == "c100matchh":
        return c100_matchh_rows()
    if group == "free":
        return cifar_free_rows()
    if group == "c100free":
        return c100_free_rows()
    if group == "eq":
        return cifar_eq_rows()
    if group == "c100eq":
        return c100_eq_rows()
    if group == "imgeq":
        return img_eq_rows()
    if group == "imghead":
        return img_frozen_rows()
    if group == "imgopen":
        return img_open_rows()
    if group == "imglink":
        return img_link_rows()
    if group == "imgl1":
        return img_l1_rows()
    if group == "imgsg":
        return img_sg_rows()
    if group == "imgmatchh":
        return img_matchh_rows()
    if group == "tier1":
        return tier1_rows()
    if group == "head_ablation":
        return head_ablation_rows()
    if group == "c100":
        return c100_rows()
    if group == "openm1":
        return openm1_rows()
    if group == "c100open":
        return c100_open_rows()
    if group == "link":
        return cifar_link_rows()
    if group == "c100link":
        return c100_link_rows()
    rows = build()
    if group == "ab":
        return [r for r in rows if r["family"] in ("mean", "ratio") and r["cons"] == "none"]
    if group == "c_ub":
        return [r for r in rows if r["family"] == "hybrid_ratio" and r["link"] == "unbounded" and r["cons"] == "none"]
    if group == "c_bd":
        return [r for r in rows if r["family"] == "hybrid_ratio" and r["link"] == "bounded" and r["cons"] == "none"]
    if group == "d_ub":
        return [r for r in rows if r["family"] == "hybrid_moment" and r["link"] == "unbounded" and r["cons"] == "none"]
    if group == "d_bd":
        return [r for r in rows if r["family"] == "hybrid_moment" and r["link"] == "bounded" and r["cons"] == "none"]
    if group == "cons":
        return [r for r in rows if r["name"].startswith("cons_")]
    raise ValueError(group)
