#!/usr/bin/env python3
"""
补充实验总控脚本。必须在服务器 /root/autodl-tmp/tf-logs 目录下、3dgs 环境中运行。

  python exp_v3/run_experiments.py check      # 只读: 核对基准配置、数据、测试集、磁盘
  python exp_v3/run_experiments.py configs    # 用 towergs.mkcfg 生成全部配置并打印核对表
  python exp_v3/run_experiments.py evalcheck  # 用已验证的旧模型核对评测口径
  python exp_v3/run_experiments.py smoke      # 600 步冒烟测试
  python exp_v3/run_experiments.py run        # 顺序训练+评测, 可断点续跑
  python exp_v3/run_experiments.py collect    # 汇总为 results/all_results.json 和 results.txt

所有配置都从各场景的 towergs/config/{scene}_vanilla_{res}_tgs.yaml 派生,
只改动显式列出的字段, 并由 mkcfg 读回核对。训练严格串行(训练时间是论文指标)。
"""
import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
EXP = Path(__file__).resolve().parent
CFG_DIR = EXP / "configs"
RUN_DIR = EXP / "runs"
RES_DIR = EXP / "results"
MANIFEST = EXP / "manifest.json"

SCENES = {"cj": ("从江", 479), "zl": ("则里", 479), "ql": ("朝利", 478)}
EXPECTED_TEST_VIEWS = {"cj": 55, "zl": 65, "ql": 54}
CONFIG_NAMES = ("vanilla", "medium", "lowmem")

SEEDS_MAIN = [42, 43]      # 主实验 2 个 seed
SEED_OTHER = 42            # 消融与扫描 1 个 seed
OPTIMIZER = "default"      # 统一优化器

# 方法默认的增密后控制开关; configs 会核对三个 _tgs 配置都与此一致
METHOD_PRUNE_AFTER_DENSIFY = False
METHOD_STOP_RESET_AFTER_DENSIFY = True

ABL_SCENE = "ql"
GSWEEP_SCENE = "cj"
GSWEEP_GRADS = [0.00015, 0.0002, 0.00025, 0.0003, 0.00035, 0.0004]
BSWEEP_SCENE = "ql"        # 朝利 vanilla 约 234 万, 上限才会起作用
BSWEEP_CAPS = [2_000_000, 1_750_000, 1_500_000, 1_250_000, 1_000_000]

# seed 42 的主实验复用 paper_results/{scene}_{cfg}/final.pth(配置已核对一致), 只重新评测
REUSE_SEED = 42
REUSE_DIR = "paper_results"
# 复用时新旧配置允许不同的字段(都不影响训练过程)
REUSE_OK_DIFF = {"scene_name", "output_path", "exp_name",
                 "logging.checkpoint_interval", "logging.save_ply"}
TRAIN_METRICS = ("loop_seconds", "it_per_s", "train_seconds",
                 "peak_allocated_GB", "peak_reserved_GB")

# 三个基准配置之间允许不同的字段; 其他字段不同则中止, 需要人工确认
ALLOWED_DIFF = {"scene_name", "output_path", "exp_name",
                "densification.grad_threshold", "densification.max_gaussians",
                "optimization.optimizer_type"}

# evalcheck 用的已验证结果(seed 42, 原 9 组主实验)
VERIFIED = {"ql_vanilla": (30.097, 0.9503, 2339312),
            "cj_vanilla": (34.051, 0.9681, 1096689)}

KEY_FIELDS = ["data_path", "render.resolution", "densification.grad_threshold",
              "densification.max_gaussians", "densification.end_iter",
              "optimization.iterations", "optimization.optimizer_type",
              "pruning.prune_after_densify", "opacity_reset.stop_reset_after_densify",
              "enable_initial_augment", "vanilla_init", "logging.checkpoint_interval"]


# ---------------------------------------------------------------- 工具函数

def require_root():
    if not (ROOT / "towergs" / "train.py").exists():
        sys.exit("✗ 请在 /root/autodl-tmp/tf-logs 目录下运行 (当前: %s)" % ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if "3dgs" not in sys.executable:
        print(f"⚠ 当前 python 是 {sys.executable}, 不是 3dgs 环境; 先 conda activate 3dgs")


def subproc_env():
    env = os.environ.copy()
    old = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + old if old else "")
    env.setdefault("CUDA_HOME", "/usr/local/cuda-11.8")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def base_yaml(scene, cfg):
    return ROOT / "towergs" / "config" / f"{scene}_{cfg}_{SCENES[scene][1]}_tgs.yaml"


def load_cfg(path):
    from towergs.config.config import TowerGSConfig
    return TowerGSConfig.from_yaml(str(path))


def flatten(cfg):
    out = {}

    def rec(prefix, v):
        if isinstance(v, dict):
            for k, x in v.items():
                rec(f"{prefix}.{k}" if prefix else k, x)
        else:
            out[prefix] = v

    rec("", dataclasses.asdict(cfg))
    return out


def fmt_grad(g):
    # 定点格式, 避免 1e-05 这种写法被 YAML 读成字符串
    return f"{g:.8f}".rstrip("0").rstrip(".")


def yaml_bool(b):
    return "true" if b else "false"


def load_manifest():
    if not MANIFEST.exists():
        sys.exit("✗ 没有 manifest.json, 先运行 configs")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 实验表

def build_runs(params):
    """params[scene][cfg] = (grad, cap)。按 (场景, seed, 参数) 去重, 重复的行并入 groups。"""
    runs, index = [], {}
    P, R = METHOD_PRUNE_AFTER_DENSIFY, METHOD_STOP_RESET_AFTER_DENSIFY

    def add(tag, scene, seed, grad, cap, prune, reset, group):
        key = (scene, seed, round(float(grad), 10), int(cap), bool(prune), bool(reset))
        if key in index:
            runs[index[key]]["groups"].append(group)
            return
        index[key] = len(runs)
        runs.append({"name": f"{scene}_{tag}_s{seed}", "scene": scene, "seed": seed,
                     "grad": float(grad), "cap": int(cap),
                     "prune_after_densify": bool(prune),
                     "stop_reset_after_densify": bool(reset), "groups": [group]})

    def main_runs(seed):
        for s in SCENES:
            for c in CONFIG_NAMES:
                g, cap = params[s][c]
                add(c, s, seed, g, cap, P, R, f"main:{c}")

    main_runs(SEEDS_MAIN[0])

    seed = SEED_OTHER
    a = ABL_SCENE
    vg, vc = params[a]["vanilla"]
    mg, mc = params[a]["medium"]
    add("vanilla", a, seed, vg, vc, P, R, "abl:vanilla")
    add("medium", a, seed, mg, mc, P, R, "abl:full")
    add("abl_wo_thresh", a, seed, vg, mc, P, R, "abl:wo_thresh")
    add("abl_wo_cap", a, seed, mg, vc, P, R, "abl:wo_cap")
    add("abl_wo_prunectl", a, seed, mg, mc, not P, R, "abl:wo_prunectl")
    add("abl_wo_resetctl", a, seed, mg, mc, P, not R, "abl:wo_resetctl")

    s = GSWEEP_SCENE
    sg, sc = params[s]["vanilla"]
    for g in GSWEEP_GRADS:
        add(f"gsweep_{fmt_grad(g)}", s, seed, g, sc, P, R, "gsweep")

    s = BSWEEP_SCENE
    bg, bc = params[s]["vanilla"]
    add("vanilla", s, seed, bg, bc, P, R, "bsweep")
    for cap in BSWEEP_CAPS:
        add(f"bsweep_{cap / 1e6:g}M", s, seed, bg, cap, P, R, "bsweep")

    for seed2 in SEEDS_MAIN[1:]:
        main_runs(seed2)
    return runs


def read_params():
    """从三个 _tgs 配置读出 (grad, cap), 并核对它们只在允许的字段上不同。"""
    params, problems = {}, []
    for s in SCENES:
        params[s] = {}
        flats = {}
        for c in CONFIG_NAMES:
            p = base_yaml(s, c)
            if not p.exists():
                problems.append(f"缺少 {p.relative_to(ROOT)}")
                continue
            flats[c] = flatten(load_cfg(p))
            f = flats[c]
            params[s][c] = (f["densification.grad_threshold"], f["densification.max_gaussians"])
            if f["pruning.prune_after_densify"] != METHOD_PRUNE_AFTER_DENSIFY:
                problems.append(f"{s}_{c}: pruning.prune_after_densify="
                                f"{f['pruning.prune_after_densify']} (预期 {METHOD_PRUNE_AFTER_DENSIFY})")
            if f["opacity_reset.stop_reset_after_densify"] != METHOD_STOP_RESET_AFTER_DENSIFY:
                problems.append(f"{s}_{c}: opacity_reset.stop_reset_after_densify="
                                f"{f['opacity_reset.stop_reset_after_densify']} "
                                f"(预期 {METHOD_STOP_RESET_AFTER_DENSIFY})")
        if "vanilla" in flats:
            v = flats["vanilla"]
            for c in ("medium", "lowmem"):
                if c not in flats:
                    continue
                extra = sorted(k for k in set(v) | set(flats[c])
                               if v.get(k) != flats[c].get(k) and k not in ALLOWED_DIFF)
                if extra:
                    problems.append(f"{s}: vanilla 与 {c} 在这些字段上不同: {extra}")
    return params, problems


# ---------------------------------------------------------------- check

def cmd_check(args):
    require_root()
    free = shutil.disk_usage(ROOT).free / 1024 ** 3
    print(f"python: {sys.executable}")
    print(f"磁盘剩余: {free:.1f} GB (22 次新训练预计占用约 20 GB)"
          + ("" if free > 28 else "  ★空间可能不够"))

    for s in SCENES:
        print(f"\n=== {s} ({SCENES[s][0]}) ===")
        flats = {}
        for c in CONFIG_NAMES:
            p = base_yaml(s, c)
            if not p.exists():
                print(f"  ✗ 缺少 {p.relative_to(ROOT)}")
                continue
            flats[c] = flatten(load_cfg(p))
            f = flats[c]
            print(f"  {c:8s} " + "  ".join(
                f"{k.split('.')[-1]}={f.get(k)}" for k in KEY_FIELDS if k != "data_path"))
        if "vanilla" not in flats:
            continue
        v = flats["vanilla"]
        dp = Path(v["data_path"])
        print(f"  data_path={dp}  存在={dp.exists()}")
        tb = dp / "test_budget.txt"
        if tb.exists():
            n = sum(1 for line in tb.read_text(encoding="utf-8").splitlines() if line.strip())
            print(f"  test_budget.txt: {n} 张 (预期 {EXPECTED_TEST_VIEWS[s]})")
        else:
            print("  ★没有 test_budget.txt, 测试集会退回 LLFF 每 8 取 1")
        for c in ("medium", "lowmem"):
            if c not in flats:
                continue
            diffs = sorted(k for k in set(v) | set(flats[c]) if v.get(k) != flats[c].get(k))
            print(f"  vanilla vs {c}: {len(diffs)} 个字段不同")
            for k in diffs:
                mark = "   " if k in ALLOWED_DIFF else "  ★"
                print(f"   {mark} {k}: {v.get(k)!r} -> {flats[c].get(k)!r}")
        for c in CONFIG_NAMES:
            old = ROOT / "paper_results" / f"{s}_{c}" / "final.pth"
            print(f"  旧结果 paper_results/{s}_{c}/final.pth: {'有' if old.exists() else '无'}")

    _, problems = read_params()
    print()
    if problems:
        print("✗ 发现问题, 先把整段输出发给我:")
        for p in problems:
            print("   - " + p)
    else:
        print("✓ 基准配置检查通过, 可以运行 configs")


# ---------------------------------------------------------------- configs

def cmd_configs(args):
    require_root()
    params, problems = read_params()
    if problems:
        print("✗ 基准配置有问题, 没有生成任何配置:")
        for p in problems:
            print("   - " + p)
        sys.exit(1)

    runs = build_runs(params)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    env = subproc_env()

    for r in runs:
        s = r["scene"]
        out_dir = RUN_DIR / r["name"]
        cfg_path = CFG_DIR / f"{r['name']}.yaml"
        main_cfg = next((g.split(":", 1)[1] for g in r["groups"] if g.startswith("main:")), None)
        edits = [
            f"scene_name={r['name']}",
            f"output_path={out_dir}",
            f"densification.grad_threshold={fmt_grad(r['grad'])}",
            f"densification.max_gaussians={r['cap']}",
            f"optimization.optimizer_type={OPTIMIZER}",
            f"pruning.prune_after_densify={yaml_bool(r['prune_after_densify'])}",
            f"opacity_reset.stop_reset_after_densify={yaml_bool(r['stop_reset_after_densify'])}",
            "logging.checkpoint_interval=100000",
            # 只有主实验保留 PLY(模型大小指标), 消融/扫描不存以节省磁盘
            f"logging.save_ply={yaml_bool(main_cfg is not None)}",
        ]
        base = base_yaml(s, "vanilla")
        p = subprocess.run([sys.executable, "-m", "towergs.mkcfg", str(base), str(cfg_path)] + edits,
                           cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        if p.returncode != 0:
            print(p.stdout)
            sys.exit(f"✗ mkcfg 失败: {r['name']}")

        # 二次核对: 生成的配置与基准只在上面改过的字段上不同
        edited = {e.split("=", 1)[0] for e in edits}
        fb, fg = flatten(load_cfg(base)), flatten(load_cfg(cfg_path))
        stray = sorted(k for k in set(fb) | set(fg) if fb.get(k) != fg.get(k) and k not in edited)
        if stray:
            sys.exit(f"✗ {r['name']} 出现意外改动: {stray}")

        # 复用核对: 新配置与产出旧模型的 _tgs 配置在所有影响训练的字段上一致
        reuse = None
        if r["seed"] == REUSE_SEED and main_cfg is not None:
            old_ck = ROOT / REUSE_DIR / f"{s}_{main_cfg}" / "final.pth"
            if not old_ck.exists():
                sys.exit(f"✗ {r['name']} 要复用的 {old_ck} 不存在")
            fo = flatten(load_cfg(base_yaml(s, main_cfg)))
            diff = sorted(k for k in set(fo) | set(fg)
                          if fo.get(k) != fg.get(k) and k not in REUSE_OK_DIFF)
            if diff:
                sys.exit(f"✗ {r['name']} 与 {s}_{main_cfg}_tgs 在 {diff} 上不同, 不能复用旧模型")
            reuse = str(old_ck)

        r.update(config=str(cfg_path), out_dir=str(out_dir), reuse_ckpt=reuse,
                 resolution=SCENES[s][1], data_path=fg["data_path"])

    MANIFEST.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")

    n_reuse = sum(1 for r in runs if r["reuse_ckpt"])
    print(f"✓ 生成 {len(runs)} 个配置, mkcfg 逐项核对全部 OK; "
          f"复用旧模型 {n_reuse} 个, 需要训练 {len(runs) - n_reuse} 个")
    print(f"{'#':>2} {'run':28s} {'res':>4} {'grad':>8} {'cap':>9} {'opt':>8} "
          f"{'pAD':>5} {'sRAD':>5} {'ckpt':>6} {'ply':>5} {'reuse':>5}  groups")
    for i, r in enumerate(runs, 1):
        f = flatten(load_cfg(r["config"]))
        print(f"{i:>2} {r['name']:28s} {f['render.resolution']:>4} "
              f"{fmt_grad(f['densification.grad_threshold']):>8} "
              f"{f['densification.max_gaussians']:>9} {f['optimization.optimizer_type']:>8} "
              f"{str(f['pruning.prune_after_densify']):>5} "
              f"{str(f['opacity_reset.stop_reset_after_densify']):>5} "
              f"{f['logging.checkpoint_interval']:>6} {str(f['logging.save_ply']):>5} "
              f"{'yes' if r['reuse_ckpt'] else '':>5}  {','.join(r['groups'])}")
    print("\ndata_path:")
    for s in SCENES:
        dp = {r["data_path"] for r in runs if r["scene"] == s}
        print(f"  {s}: {sorted(dp)}")
    print("\n把这张表发给我核对后再运行 evalcheck / smoke / run")


# ---------------------------------------------------------------- train / eval

def train_one(cfg_path, seed, log_path, extra=()):
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, str(EXP / "tgs_train.py"),
                            "--config", str(cfg_path), "--seed", str(seed)] + list(extra),
                           cwd=str(ROOT), env=subproc_env(), stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def eval_one(ckpt, data_path, resolution, out_dir, n_views=0):
    out_dir = Path(out_dir)
    with open(out_dir / "eval.txt", "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, str(EXP / "tgs_eval.py"), str(ckpt), str(data_path),
                            "--resolution", str(resolution), "--n_views", str(n_views),
                            "--save_dir", str(out_dir / "cmp"),
                            "--json", str(out_dir / "eval.json")],
                           cwd=str(ROOT), env=subproc_env(), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0 or not (out_dir / "eval.json").exists():
        return None
    return json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))


def cmd_evalcheck(args):
    require_root()
    ok = True
    for name, (psnr, ssim, ng) in VERIFIED.items():
        s, c = name.split("_")
        ck = ROOT / "paper_results" / name / "final.pth"
        if not ck.exists():
            print(f"  - 跳过 {name}: 没有 {ck}")
            continue
        out = EXP / "evalcheck" / name
        out.mkdir(parents=True, exist_ok=True)
        data_path = load_cfg(base_yaml(s, c)).data_path
        print(f"评测 {name} ...", flush=True)
        r = eval_one(ck, data_path, SCENES[s][1], out)
        if r is None:
            print(f"  ✗ 评测失败, 见 {out / 'eval.txt'}")
            ok = False
            continue
        good = (abs(r["psnr"] - psnr) < 0.01 and abs(r["ssim"] - ssim) < 0.0005
                and r["n_gaussians"] == ng and r["n_views"] == EXPECTED_TEST_VIEWS[s])
        ok &= good
        print(f"  {'✓' if good else '✗'} PSNR {r['psnr']:.3f} (旧 {psnr})  SSIM {r['ssim']:.4f} (旧 {ssim})  "
              f"高斯 {r['n_gaussians']:,} (旧 {ng:,})  视角 {r['n_views']} (预期 {EXPECTED_TEST_VIEWS[s]})  "
              f"LPIPS {r['lpips']}  FPS {r['render_fps']}")
    print("\n✓ 评测口径与已验证结果一致" if ok else "\n✗ 评测口径不一致, 先把输出发给我")


def cmd_smoke(args):
    require_root()
    runs = load_manifest()
    r = next(x for x in runs if x["name"] == f"{ABL_SCENE}_medium_s{SEEDS_MAIN[0]}")
    out = EXP / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    print(f"冒烟测试: {r['name']} 训练 600 步 -> {out}", flush=True)
    rc = train_one(r["config"], r["seed"], out / "train.log",
                   extra=["--iterations", "600", "--output_path", str(out)])
    m = parse_train_log(out / "train.log")
    print(f"  训练返回码 {rc}, 解析: {m}")
    ev = eval_one(out / "final.pth", r["data_path"], r["resolution"], out, n_views=3) \
        if (out / "final.pth").exists() else None
    print(f"  评测: {None if ev is None else {k: ev[k] for k in ('psnr', 'ssim', 'lpips', 'render_fps', 'n_views')}}")
    need = ["final_gaussians", "train_seconds", "peak_allocated_GB", "loop_seconds"]
    missing = [k for k in need if m.get(k) is None]
    if rc == 0 and ev is not None and not missing:
        print("✓ 冒烟测试通过, 可以启动 run")
    else:
        print(f"✗ 冒烟测试失败 (缺 {missing}), 见 {out / 'train.log'} 和 {out / 'eval.txt'}")


def cmd_run(args):
    require_root()
    runs = load_manifest()
    if args.only:
        runs = [r for r in runs if r["name"] in set(args.only)]
    t_all = time.time()
    failed = []
    for i, r in enumerate(runs, 1):
        out = Path(r["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        final = Path(r["reuse_ckpt"]) if r.get("reuse_ckpt") else out / "final.pth"
        stamp = time.strftime("%m-%d %H:%M:%S")
        print(f"[{i}/{len(runs)}] {stamp} {r['name']}", flush=True)
        if r.get("reuse_ckpt"):
            print(f"   复用旧模型 {final}, 只评测", flush=True)
        elif final.exists():
            print("   已有 final.pth, 跳过训练", flush=True)
        else:
            rc = train_one(r["config"], r["seed"], out / "train.log")
            if rc != 0 or not final.exists():
                print(f"   ✗ 训练失败 (返回码 {rc}), 见 {out / 'train.log'}", flush=True)
                failed.append(r["name"])
                continue
            m = parse_train_log(out / "train.log")
            print(f"   训练完成: 高斯 {m.get('final_gaussians')}  循环 {m.get('loop_seconds')} s  "
                  f"峰值显存 {m.get('peak_allocated_GB')} GB", flush=True)
        if (out / "eval.json").exists():
            print("   已有 eval.json, 跳过评测", flush=True)
            continue
        ev = eval_one(final, r["data_path"], r["resolution"], out)
        if ev is None:
            print(f"   ✗ 评测失败, 见 {out / 'eval.txt'}", flush=True)
            failed.append(r["name"])
            continue
        warn = "" if ev["n_views"] == EXPECTED_TEST_VIEWS[r["scene"]] else \
            f"  ★视角数 {ev['n_views']} != 预期 {EXPECTED_TEST_VIEWS[r['scene']]}"
        print(f"   评测: PSNR {ev['psnr']:.3f}  SSIM {ev['ssim']:.4f}  LPIPS {ev['lpips']}{warn}", flush=True)
    print(f"\n全部结束, 用时 {(time.time() - t_all) / 3600:.2f} h; 失败 {len(failed)} 个: {failed}")
    print("下一步: python exp_v3/run_experiments.py collect")


# ---------------------------------------------------------------- collect

RE_FINAL = re.compile(r"Final Gaussians: ([\d,]+)")
RE_TIME = re.compile(r"\[TIME\] train_seconds=([\d.]+)")
RE_MEM = re.compile(r"\[MEM\] peak_allocated_GB=([\d.]+) peak_reserved_GB=([\d.]+)")
RE_TQDM = re.compile(r"(\d+)/(\d+) \[(\d+(?::\d+)+)<")


def hms_to_s(t):
    s = 0
    for part in t.split(":"):
        s = s * 60 + int(part)
    return s


def parse_train_log(path):
    m = {"final_gaussians": None, "train_seconds": None, "peak_allocated_GB": None,
         "peak_reserved_GB": None, "loop_seconds": None, "it_per_s": None}
    path = Path(path)
    if not path.exists():
        return m
    text = path.read_text(encoding="utf-8", errors="ignore")
    x = RE_FINAL.findall(text)
    if x:
        m["final_gaussians"] = int(x[-1].replace(",", ""))
    x = RE_TIME.findall(text)
    if x:
        m["train_seconds"] = float(x[-1])
    x = RE_MEM.findall(text)
    if x:
        m["peak_allocated_GB"], m["peak_reserved_GB"] = float(x[-1][0]), float(x[-1][1])
    # tqdm 的已用时间只覆盖训练循环, 与此前报告的训练时间同口径
    done = [t for t in RE_TQDM.findall(text) if t[0] == t[1]]
    if done:
        n, _, el = done[-1]
        m["loop_seconds"] = hms_to_s(el)
        if m["loop_seconds"] > 0:
            m["it_per_s"] = round(int(n) / m["loop_seconds"], 1)
    return m


def collect_one(r):
    out = Path(r["out_dir"])
    m = dict(r)
    m.update(parse_train_log(out / "train.log"))
    m["train_metrics_from"] = None if r.get("reuse_ckpt") else r["name"]
    ev = None
    if (out / "eval.json").exists():
        ev = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    for k in ("psnr", "ssim", "lpips", "render_fps", "n_views"):
        m[k] = ev.get(k) if ev else None
    if m["final_gaussians"] is None and ev:
        m["final_gaussians"] = ev.get("n_gaussians")
    model_dir = Path(r["reuse_ckpt"]).parent if r.get("reuse_ckpt") else out
    plys = sorted(model_dir.glob("*.ply"), key=lambda p: p.stat().st_size)
    m["ply_MB"] = round(plys[-1].stat().st_size / 1024 ** 2, 1) if plys else None
    return m


def borrow_train_metrics(rows):
    """复用的旧模型没有新口径的训练日志: 时间/显存取同配置另一个 seed 的新训练, 并记下来源。"""
    for r in rows:
        if not r.get("reuse_ckpt"):
            continue
        donor = next((d for d in rows if not d.get("reuse_ckpt") and d["scene"] == r["scene"]
                      and d["grad"] == r["grad"] and d["cap"] == r["cap"]
                      and d["prune_after_densify"] == r["prune_after_densify"]
                      and d["stop_reset_after_densify"] == r["stop_reset_after_densify"]), None)
        if donor and donor.get("loop_seconds") is not None:
            for k in TRAIN_METRICS:
                r[k] = donor.get(k)
            r["train_metrics_from"] = donor["name"]


def f_(x, nd):
    return "—" if x is None else f"{x:.{nd}f}"


def mean_hr(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return sum(vals) / len(vals), (max(vals) - min(vals)) / 2


def cmd_collect(args):
    runs = load_manifest()
    rows = [collect_one(r) for r in runs]
    borrow_train_metrics(rows)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    must = ["final_gaussians", "loop_seconds", "peak_allocated_GB", "psnr", "ssim"]
    nulls = {r["name"]: [k for k in must if r.get(k) is None] for r in rows}
    nulls = {k: v for k, v in nulls.items() if v}

    lines = []
    w = lines.append
    w("=" * 100)
    w("主实验 (质量 = mean ± half-range over seeds %s; 显存=torch peak allocated)" % SEEDS_MAIN)
    w("seed %d 复用 %s/ 的旧模型并重新评测; 时间/显存来自同配置的新训练(见 JSON 的 train_metrics_from)"
      % (REUSE_SEED, REUSE_DIR))
    w("=" * 100)
    w(f"{'scene':5s} {'config':8s} {'Gauss(M)':>13s} {'PSNR':>14s} {'SSIM':>15s} {'LPIPS':>7s} "
      f"{'Mem(GB)':>8s} {'Loop(min)':>9s} {'it/s':>6s} {'FPS':>6s}  per-seed PSNR")
    summary = {}
    for s in SCENES:
        base = None
        for c in CONFIG_NAMES:
            sel = [r for r in rows if r["scene"] == s and f"main:{c}" in r["groups"]]
            agg = {}
            for k in ("final_gaussians", "psnr", "ssim", "lpips", "peak_allocated_GB",
                      "loop_seconds", "it_per_s", "render_fps"):
                agg[k] = mean_hr([r.get(k) for r in sel])
            summary[(s, c)] = agg
            g_m, g_h = agg["final_gaussians"]
            p_m, p_h = agg["psnr"]
            s_m, s_h = agg["ssim"]
            loop = agg["loop_seconds"][0]
            w(f"{s:5s} {c:8s} {f_(g_m and g_m / 1e6, 3):>6s}±{f_(g_h and g_h / 1e6, 3):<6s} "
              f"{f_(p_m, 3):>7s}±{f_(p_h, 3):<6s} {f_(s_m, 4):>7s}±{f_(s_h, 4):<7s} "
              f"{f_(agg['lpips'][0], 4):>7s} {f_(agg['peak_allocated_GB'][0], 2):>8s} "
              f"{f_(loop and loop / 60, 1):>9s} {f_(agg['it_per_s'][0], 1):>6s} "
              f"{f_(agg['render_fps'][0], 0):>6s}  "
              + " ".join(f"s{r['seed']}={f_(r.get('psnr'), 3)}" for r in sel))
            if c == "vanilla":
                base = agg
            elif base and base["psnr"][0] is not None and p_m is not None and g_m:
                w(f"{'':14s} 相对 vanilla: 高斯 {g_m / base['final_gaussians'][0] * 100:.1f}%  "
                  f"ΔPSNR {p_m - base['psnr'][0]:+.3f} dB  ΔSSIM {s_m - base['ssim'][0]:+.4f}  "
                  f"显存 {f_(agg['peak_allocated_GB'][0] and base['peak_allocated_GB'][0] and agg['peak_allocated_GB'][0] / base['peak_allocated_GB'][0] * 100, 1)}%  "
                  f"训练时间 {f_(loop and base['loop_seconds'][0] and loop / base['loop_seconds'][0] * 100, 1)}%")

    def table(title, group_order, sort_key=None):
        w("")
        w("=" * 100)
        w(title)
        w("=" * 100)
        w(f"{'run':28s} {'grad':>8s} {'cap':>9s} {'pAD':>5s} {'sRAD':>5s} {'Gauss':>10s} "
          f"{'G/cap':>6s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'Mem':>6s} {'Loop':>6s}")
        sel = []
        for g in group_order:
            sel += [r for r in rows if any(x == g or x.startswith(g + ":") for x in r["groups"])
                    and r not in sel]
        if sort_key:
            sel.sort(key=sort_key)
        for r in sel:
            fg = r.get("final_gaussians")
            w(f"{r['name']:28s} {fmt_grad(r['grad']):>8s} {r['cap']:>9d} "
              f"{str(r['prune_after_densify']):>5s} {str(r['stop_reset_after_densify']):>5s} "
              f"{(f'{fg:,}' if fg else '—'):>10s} {f_(fg and fg / r['cap'], 2):>6s} "
              f"{f_(r.get('psnr'), 3):>7s} {f_(r.get('ssim'), 4):>7s} {f_(r.get('lpips'), 4):>7s} "
              f"{f_(r.get('peak_allocated_GB'), 2):>6s} "
              f"{f_(r.get('loop_seconds') and r['loop_seconds'] / 60, 1):>6s}")

    abl_order = ["abl:vanilla", "abl:full", "abl:wo_thresh", "abl:wo_cap",
                 "abl:wo_prunectl", "abl:wo_resetctl"]
    table(f"消融 ({ABL_SCENE}, seed {SEED_OTHER}; G/cap≈1 表示上限起了作用)", abl_order)
    table(f"梯度阈值扫描 ({GSWEEP_SCENE}, seed {SEED_OTHER})", ["gsweep"], lambda r: r["grad"])
    table(f"数量上限扫描 ({BSWEEP_SCENE}, seed {SEED_OTHER})", ["bsweep"], lambda r: -r["cap"])

    w("")
    if nulls:
        w(f"★ {len(nulls)} 个 run 有缺失值 (不会用任何旧数据填补):")
        for k, v in nulls.items():
            w(f"   {k}: {v}")
    else:
        w("✓ 所有 run 的核心指标齐全")

    text = "\n".join(lines)
    (RES_DIR / "results.txt").write_text(text, encoding="utf-8")
    (RES_DIR / "all_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print(text)
    print(f"\n已写出 {RES_DIR / 'results.txt'} 和 {RES_DIR / 'all_results.json'}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "configs", "evalcheck", "smoke", "collect"):
        sub.add_parser(name)
    pr = sub.add_parser("run")
    pr.add_argument("--only", nargs="*", help="只跑指定 run 名")
    args = ap.parse_args()
    handlers = {"check": cmd_check, "configs": cmd_configs, "evalcheck": cmd_evalcheck,
                "smoke": cmd_smoke, "run": cmd_run, "collect": cmd_collect}
    if args.cmd not in handlers:
        ap.print_help()
        sys.exit(1)
    handlers[args.cmd](args)


if __name__ == "__main__":
    main()
