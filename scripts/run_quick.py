import os
import sys
import atexit
import argparse
import time
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.PA_CSAC.train import run_all_experiments, generate_cross_seed_report


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except PermissionError:
                pass  # 忽略文件被占用的情况
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except PermissionError:
                pass  # 忽略文件被占用的情况


def _enable_run_log(log_path: str):
    """启用运行日志，使用安全的文件操作"""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    # 添加重试机制和进程ID，确保文件名唯一
    process_id = os.getpid()
    unique_suffix = f"_pid{process_id}_{int(time.time() * 1000)}"
    
    # 如果文件存在或有权限问题，添加唯一后缀
    base_name = log_path
    if os.path.exists(log_path):
        name, ext = os.path.splitext(log_path)
        log_path = f"{name}{unique_suffix}{ext}"
    
    try:
        f = open(log_path, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, f)
        sys.stderr = _Tee(sys.__stderr__, f)

        def _cleanup():
            try:
                f.flush()
                f.close()
            except Exception:
                pass

        atexit.register(_cleanup)
        print(f"[RunLog] Full terminal log -> {log_path}")
        return log_path
    except PermissionError:
        # 如果还是权限错误，打印警告但继续运行
        print(f"[RunLog] 警告: 无法创建日志文件 {log_path}，将继续运行但不保存日志")
        return None

def _parse_seeds(seed_text: str):
    vals = []
    for s in str(seed_text).split(","):
        s = s.strip()
        if not s:
            continue
        vals.append(int(s))
    if not vals:
        raise ValueError("--seeds 不能为空")
    return vals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--batch_with_baselines", action="store_true")
    # 学术道德修正：默认种子数从 5 增加到 10，提高统计功效
    parser.add_argument("--seeds", type=str, default="42,52,62,72,82,92,102,112,122,132")
    parser.add_argument("--ablation_tune", action="store_true")
    parser.add_argument("--disable_quality_gate", action="store_true")
    # 学术道德修正：质量门阈值与 _episode_is_valid 保持一致
    parser.add_argument("--gate_valid_ratio", type=float, default=0.50)
    parser.add_argument("--gate_upper", type=float, default=0.12)
    parser.add_argument("--gate_gap", type=float, default=32.0)
    parser.add_argument("--equiv_margin_fuel", type=float, default=0.5)
    parser.add_argument("--equiv_margin_gap", type=float, default=1.0)
    parser.add_argument("--include_mean_prediction", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict_prediction_columns", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict_dedicated_prediction_columns", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--disable_ablation_causal_mode", action="store_true")
    parser.add_argument("--disable_error_injection", action="store_true")
    parser.add_argument("--lower_violation_ratio", type=float, default=0.94)
    parser.add_argument("--upper_cost_weight", type=float, default=0.40)
    parser.add_argument("--drl_baseline_no_prediction", action="store_true", default=False,
                        help="DRL baselines (DDPG/TD3/SAC/PPO) use feature_mode=no_prediction for fair comparison, isolating prediction information value.")

    parser.add_argument("--train_steps", type=int, default=None)
    parser.add_argument("--ablation_steps", type=int, default=None)
    parser.add_argument("--eval_episodes", type=int, default=None)
    parser.add_argument("--no_baselines", action="store_true")
    parser.add_argument("--no_ablation", action="store_true")
    parser.add_argument("--no_sensitivity", action="store_true")
    parser.add_argument("--no_component_ablation", action="store_true")
    parser.add_argument("--constraint_method", type=str, default="penalty", choices=["penalty", "lagrangian"],
                        help="'penalty': 固定惩罚权重(约束满足时无惩罚) | 'lagrangian': 自适应拉格朗日乘子")
    parser.add_argument("--penalty_weight", type=float, default=0.5,
                        help="Penalty Method模式下的惩罚权重（仅 constraint_method=penalty 时生效）")
    parser.add_argument("--prob_emb_lr", type=float, default=1e-3,
                        help="概率嵌入层学习率（独立于actor学习率，推荐1e-3~3e-4）")
    # 学术道德修正：增加消融调参的默认步数和评估 episode 数
    # 评估 episode 数必须足够大（>=32），以确保传统控制器（ACC/MPC/LQR）有足够有效样本
    parser.add_argument("--ablation_tune_steps", type=int, default=60000)
    parser.add_argument("--ablation_tune_eval", type=int, default=32)
    args = parser.parse_args()
    seed_list = _parse_seeds(args.seeds)

    # 学术道德修正：使用相对路径，提高代码可移植性
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parents[1]  # algos/PA_CSAC -> algos -> project_root
    
    data_csv_for_control = str(project_root / "algos" / "PA_CSAC" / "prediction" / "results" / "csv" / "pcc_rl_prediction_dataset_for_control.csv")
    data_csv_full = str(project_root / "algos" / "PA_CSAC" / "prediction" / "results" / "csv" / "pcc_rl_prediction_dataset.csv")
    save_dir = str(project_root / "results_quick")

    data_csv = data_csv_for_control if os.path.exists(data_csv_for_control) else data_csv_full
    if not os.path.exists(data_csv):
        # 回退到绝对路径（向后兼容）
        data_csv_for_control = r"I:\资源汇总\强化学习车队节能控制项目-python\algos\PA_CSAC\prediction\results\csv\pcc_rl_prediction_dataset_for_control.csv"
        data_csv_full = r"I:\资源汇总\强化学习车队节能控制项目-python\algos\PA_CSAC\prediction\results\csv\pcc_rl_prediction_dataset.csv"
        data_csv = data_csv_for_control if os.path.exists(data_csv_for_control) else data_csv_full
        if not os.path.exists(data_csv):
            raise FileNotFoundError(
                f"找不到决策数据集: {data_csv_for_control} 或 {data_csv_full}。请先运行预测脚本生成输出。"
            )

    if bool(args.ablation_tune):
        tune_root = os.path.join(save_dir, f"paper_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(tune_root, exist_ok=True)
        _enable_run_log(os.path.join(tune_root, "terminal_full_log.txt"))
        for sd in seed_list:
            out_dir = os.path.join(tune_root, f"seed{int(sd)}")
            print("\n" + "#" * 60)
            print(f"PAPER FULL RUN: seed{int(sd)} -> {out_dir}")
            print("#" * 60)
            tune_steps = int(max(6000, args.ablation_tune_steps))
            tune_eval = int(max(6, args.ablation_tune_eval))
            # 论文完整版：开启全部功能
            run_all_experiments(
                csv_path=data_csv,
                save_dir=out_dir,
                train_only=False,
                train_steps=tune_steps,
                eval_episodes=tune_eval,
                ablation_train_steps=tune_steps,
                run_drl_baselines=bool(not args.no_baselines),  # 开启DRL基线
                run_ablation=bool(not args.no_ablation),  # 开启信息/机制消融
                run_sensitivity=bool(not args.no_sensitivity),  # 开启敏感性分析
                global_seed=int(sd),
                include_mean_prediction=bool(args.include_mean_prediction),
                strict_prediction_columns=bool(args.strict_prediction_columns),
                strict_dedicated_prediction_columns=bool(args.strict_dedicated_prediction_columns),
                ablation_causal_mode=bool(not args.disable_ablation_causal_mode),
                run_error_injection=bool(not args.disable_error_injection),
                lower_violation_ratio=float(args.lower_violation_ratio),
                upper_cost_weight=float(args.upper_cost_weight),
                drl_baseline_feature_mode="no_prediction" if args.drl_baseline_no_prediction else "pa_csac",
                run_component_ablation=bool(not args.no_component_ablation),
                constraint_method=str(args.constraint_method),
                penalty_weight=float(args.penalty_weight),
                prob_emb_lr=float(args.prob_emb_lr),
            )
        if len(seed_list) >= 2:
            report_path = generate_cross_seed_report(
                tune_root,
                quality_gate=bool(not args.disable_quality_gate),
                gate_valid_ratio=float(args.gate_valid_ratio),
                gate_upper=float(args.gate_upper),
                gate_gap=float(args.gate_gap),
                equiv_margin_fuel=float(args.equiv_margin_fuel),
                equiv_margin_gap_rmse=float(args.equiv_margin_gap),
            )
            if report_path:
                print(f"[CrossSeed] 分析报告已生成: {report_path}")
        raise SystemExit(0)

    if bool(args.batch):
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_root = os.path.join(save_dir, f"batch_{run_id}")
        os.makedirs(batch_root, exist_ok=True)
        _enable_run_log(os.path.join(batch_root, "terminal_full_log.txt"))

        runs = [
            {
                "tag": "1_smoke",
                "train_steps": 3000,
                "eval_episodes": 16,  # 提高统计显著性
                "ablation_steps": 3000,
                "run_drl_baselines": False,
                "run_ablation": False,
                "run_sensitivity": False,
            },
            {
                "tag": "2_quick_noheavy",
                "train_steps": 12000,
                "eval_episodes": 20,
                "ablation_steps": 12000,
                "run_drl_baselines": False,
                "run_ablation": False,
                "run_sensitivity": False,
                "multi_seed": False,
            },
            {
                "tag": "3_train_more",
                "train_steps": 100000,  # 增加训练步数
                "eval_episodes": 24,  # 增加评估episode数
                "ablation_steps": 50000,  # 增加消融训练步数
                "run_drl_baselines": bool(args.batch_with_baselines and (not args.no_baselines)),
                "run_ablation": bool(not args.no_ablation),
                "run_sensitivity": bool(not args.no_sensitivity),
                "multi_seed": True,
            },
        ]

        for r in runs:
            seeds_this_run = seed_list if bool(r.get("multi_seed", False)) else [seed_list[0]]
            for sd in seeds_this_run:
                tag = r["tag"] if len(seeds_this_run) == 1 else f"{r['tag']}_seed{int(sd)}"
                out_dir = os.path.join(batch_root, tag)
                print("\n" + "#" * 60)
                print(f"BATCH RUN: {tag} -> {out_dir}")
                print("#" * 60)
                run_all_experiments(
                    csv_path=data_csv,
                    save_dir=out_dir,
                    train_only=False,
                    train_steps=int(r["train_steps"]),
                    eval_episodes=int(r["eval_episodes"]),
                    ablation_train_steps=int(r["ablation_steps"]),
                    run_drl_baselines=bool(r["run_drl_baselines"]),
                    run_ablation=bool(r["run_ablation"]),
                    run_sensitivity=bool(r["run_sensitivity"]),
                    global_seed=int(sd),
                    include_mean_prediction=bool(args.include_mean_prediction),
                    strict_prediction_columns=bool(args.strict_prediction_columns),
                    strict_dedicated_prediction_columns=bool(args.strict_dedicated_prediction_columns),
                    ablation_causal_mode=bool(not args.disable_ablation_causal_mode),
                    run_error_injection=bool(not args.disable_error_injection),
                    lower_violation_ratio=float(args.lower_violation_ratio),
                    upper_cost_weight=float(args.upper_cost_weight),
                    drl_baseline_feature_mode="no_prediction" if args.drl_baseline_no_prediction else "pa_csac",
                    run_component_ablation=bool(not args.no_component_ablation),
                    constraint_method=str(args.constraint_method),
                    penalty_weight=float(args.penalty_weight),
                    prob_emb_lr=float(args.prob_emb_lr),
                )
        # 针对多种子目录生成跨seed统计与显著性分析
        for r in runs:
            if bool(r.get("multi_seed", False)):
                target_prefix = f"{r['tag']}_seed"
                report_path = generate_cross_seed_report(
                    batch_root,
                    name_filter=target_prefix,
                    quality_gate=bool(not args.disable_quality_gate),
                    gate_valid_ratio=float(args.gate_valid_ratio),
                    gate_upper=float(args.gate_upper),
                    gate_gap=float(args.gate_gap),
                    equiv_margin_fuel=float(args.equiv_margin_fuel),
                    equiv_margin_gap_rmse=float(args.equiv_margin_gap),
                )
                if report_path:
                    print(f"[CrossSeed] 分析报告已生成: {report_path} (filter={target_prefix})")
        raise SystemExit(0)

    if args.paper:
        default_train_steps = 120000
        default_ablation_steps = 60000
        default_eval_eps = 32  # 论文模式需要更多评估episode以提高统计显著性
    else:
        default_train_steps = 20000
        default_ablation_steps = 20000
        default_eval_eps = 16

    if args.smoke:
        default_train_steps = 5000
        default_ablation_steps = 5000
        default_eval_eps = 8

    train_steps = int(default_train_steps if args.train_steps is None else args.train_steps)
    ablation_steps = int(default_ablation_steps if args.ablation_steps is None else args.ablation_steps)
    eval_eps = int(default_eval_eps if args.eval_episodes is None else args.eval_episodes)

    if args.paper:
        # 创建论文模式根目录
        paper_root = os.path.join(save_dir, f"paper_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(paper_root, exist_ok=True)
        _enable_run_log(os.path.join(paper_root, "terminal_full_log.txt"))
        
        # 遍历所有seed
        for sd in seed_list:
            out_dir = os.path.join(paper_root, f"seed{int(sd)}")
            print("\n" + "#" * 60)
            print(f"PAPER FULL RUN: seed{int(sd)} -> {out_dir}")
            print("#" * 60)
            
            run_all_experiments(
                csv_path=data_csv,
                save_dir=out_dir,
                train_only=False,
                train_steps=train_steps,
                eval_episodes=eval_eps,
                ablation_train_steps=ablation_steps,
                run_drl_baselines=bool(not args.no_baselines),  # 开启DRL基线
                run_ablation=bool(not args.no_ablation),  # 开启信息/机制消融
                run_sensitivity=bool(not args.no_sensitivity),
                global_seed=int(sd),
                include_mean_prediction=bool(args.include_mean_prediction),
                strict_prediction_columns=bool(args.strict_prediction_columns),
                strict_dedicated_prediction_columns=bool(args.strict_dedicated_prediction_columns),
                ablation_causal_mode=bool(not args.disable_ablation_causal_mode),
                run_error_injection=bool(not args.disable_error_injection),
                lower_violation_ratio=float(args.lower_violation_ratio),
                upper_cost_weight=float(args.upper_cost_weight),
                drl_baseline_feature_mode="no_prediction" if args.drl_baseline_no_prediction else "pa_csac",
                run_component_ablation=bool(not args.no_component_ablation),
                constraint_method=str(args.constraint_method),
                penalty_weight=float(args.penalty_weight),
                prob_emb_lr=float(args.prob_emb_lr),
            )
        
        # 生成跨seed统计报告
        if len(seed_list) >= 2:
            report_path = generate_cross_seed_report(
                paper_root,
                quality_gate=bool(not args.disable_quality_gate),
                gate_valid_ratio=float(args.gate_valid_ratio),
                gate_upper=float(args.gate_upper),
                gate_gap=float(args.gate_gap),
                equiv_margin_fuel=float(args.equiv_margin_fuel),
                equiv_margin_gap_rmse=float(args.equiv_margin_gap),
            )
            if report_path:
                print(f"[CrossSeed] 分析报告已生成: {report_path}")
        raise SystemExit(0)

    _enable_run_log(os.path.join(save_dir, "terminal_full_log.txt"))

    run_all_experiments(
        csv_path=data_csv,
        save_dir=save_dir,
        train_only=False,
        train_steps=train_steps,
        eval_episodes=eval_eps,
        ablation_train_steps=ablation_steps,
        run_drl_baselines=bool(not args.no_baselines),  # 快速测试也运行DRL基线
        run_ablation=bool(not args.no_ablation),  # 快速测试也运行消融
        run_sensitivity=bool(not args.no_sensitivity),
        global_seed=int(seed_list[0]),
        include_mean_prediction=bool(args.include_mean_prediction),
        strict_prediction_columns=bool(args.strict_prediction_columns),
        strict_dedicated_prediction_columns=bool(args.strict_dedicated_prediction_columns),
        ablation_causal_mode=bool(not args.disable_ablation_causal_mode),
        run_error_injection=bool(not args.disable_error_injection),
        lower_violation_ratio=float(args.lower_violation_ratio),
        upper_cost_weight=float(args.upper_cost_weight),
        drl_baseline_feature_mode="no_prediction" if args.drl_baseline_no_prediction else "pa_csac",
        run_component_ablation=bool(not args.no_component_ablation),
        constraint_method=str(args.constraint_method),
        penalty_weight=float(args.penalty_weight),
        prob_emb_lr=float(args.prob_emb_lr),
    )
