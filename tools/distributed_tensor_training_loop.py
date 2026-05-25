"""Infinite distributed tensor generation + training loop.

Each iteration:
1. Runs labeled tensor generation locally and on the remote GPU.
2. Downloads remote Parquet parts.
3. Prepares targets with the main Orbit Wars pipeline.
4. Trains a ResNet.
5. Promotes the trained last checkpoint as the next active model.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import paramiko
import pyarrow.parquet as pq


TORCH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAIN_ROOT = Path("C:/git/orbit-wars")
DEFAULT_PYTHON = DEFAULT_MAIN_ROOT / ".venv" / "Scripts" / "python.exe"


def connect(host: str, user: str, password: str):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=password, timeout=20)
    return ssh, ssh.open_sftp()


def remote_mkdir_p(sftp, path: str) -> None:
    cur = ""
    for part in path.strip("/").split("/"):
        cur += "/" + part
        try:
            sftp.mkdir(cur)
        except IOError:
            pass


def sync_file(sftp, local: Path, remote: str) -> None:
    remote_mkdir_p(sftp, remote.rsplit("/", 1)[0])
    sftp.put(str(local), remote)


def download_remote_parts(sftp, remote_dir: str, local_dir: Path) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        names = [n for n in sftp.listdir(remote_dir) if n.endswith(".parquet")]
    except IOError:
        return 0
    count = 0
    for name in names:
        dst = local_dir / name
        if dst.exists():
            continue
        sftp.get(f"{remote_dir}/{name}", str(dst))
        count += 1
    return count


def collect_parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.parquet"))
    if path.exists() and path.suffix == ".parquet":
        return [path]
    return []


def count_unique_games(path: Path) -> int:
    game_ids: set[int] = set()
    for file_path in collect_parquet_files(path):
        table = pq.read_table(file_path, columns=["game_id"])
        game_ids.update(int(value) for value in table.column("game_id").unique().to_pylist())
    return len(game_ids)


def has_schema_marker(path: Path, required_column: str) -> bool:
    if not required_column:
        return True
    files = collect_parquet_files(path)
    if not files:
        return False
    return required_column in pq.read_schema(files[0]).names


def select_replay_files(paths: list[Path], replay_games: int, seed: int) -> tuple[list[Path], int]:
    if replay_games <= 0:
        return paths, sum(count_unique_games(path) for path in paths)

    files: list[Path] = []
    for path in paths:
        files.extend(collect_parquet_files(path))
    rng = random.Random(seed)
    rng.shuffle(files)

    selected: list[Path] = []
    selected_game_count = 0
    for file_path in files:
        if selected_game_count >= replay_games:
            break
        selected.append(file_path)
        selected_game_count += count_unique_games(file_path)
    return selected, selected_game_count


def build_recent_replay_paths(
    processed_root: Path,
    current_iter: int,
    recent_games: int,
    replay_games: int,
    required_column: str,
) -> tuple[list[Path], list[Path], int, int]:
    candidates: list[tuple[int, Path]] = []
    for path in processed_root.glob("tensor_loop_iter_*/model_training_dataset_parts"):
        if not has_schema_marker(path, required_column):
            continue
        try:
            iter_idx = int(path.parent.name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if iter_idx <= current_iter:
            candidates.append((iter_idx, path))
    candidates.sort(reverse=True)

    recent_paths: list[Path] = []
    replay_paths: list[Path] = []
    recent_game_count = 0
    for _iter_idx, path in candidates:
        if recent_game_count < recent_games or not recent_paths:
            recent_paths.append(path)
            recent_game_count += count_unique_games(path)
        else:
            replay_paths.append(path)
    replay_paths, replay_game_count = select_replay_files(
        replay_paths,
        replay_games,
        seed=900_000 + current_iter,
    )
    return recent_paths, replay_paths, recent_game_count, replay_game_count


def run_checked(cmd: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"command failed rc={rc}: {' '.join(cmd)}; see {log_path}")


def run_eval_gate(args, candidate_model: Path, iter_idx: int, log_dir: Path) -> tuple[bool, float | None]:
    if args.eval_games <= 0:
        return True, None
    eval_log = log_dir / "eval_gate.log"
    if args.eval_mode == "tensor":
        cmd = [
            str(args.python),
            str(TORCH_ROOT / "tools" / "evaluate_tensor_models.py"),
            "--model0", str(args.baseline_model),
            "--model1", str(candidate_model),
            "--num-games", str(args.eval_games),
            "--batch-size", str(args.eval_batch_size),
            "--seed", str(args.eval_seed + iter_idx * 100),
            "--episode-steps", str(args.episode_steps),
            "--targets-per-source", str(args.targets_per_source),
            "--device", "cuda",
        ]
    else:
        cmd = [
            str(args.python),
            str(args.main_root / "scripts" / "evaluate_models.py"),
            "--model0", str(args.baseline_model),
            "--model1", str(candidate_model),
            "--num-games", str(args.eval_games),
            "--seed", str(args.eval_seed + iter_idx * 100),
            "--n-jobs", str(args.eval_jobs),
        ]
    run_checked(cmd, args.main_root, eval_log)
    text = eval_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Model 1 .* [Ww]ins:\s+(\d+)\s+\(([0-9.]+)%\)", text)
    if not match:
        raise RuntimeError(f"could not parse eval gate win rate; see {eval_log}")
    wins = int(match.group(1))
    win_rate = float(match.group(2)) / 100.0
    passed = win_rate >= args.promote_min_win_rate
    print(
        json.dumps(
            {
                "event": "eval_gate",
                "iteration": iter_idx,
                "candidate": str(candidate_model),
                "baseline": str(args.baseline_model),
                "games": args.eval_games,
                "wins": wins,
                "win_rate": win_rate,
                "threshold": args.promote_min_win_rate,
                "passed": passed,
                "log": str(eval_log),
            }
        ),
        flush=True,
    )
    return passed, win_rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Run infinite distributed tensor training.")
    parser.add_argument("--main-root", type=Path, default=DEFAULT_MAIN_ROOT)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--remote-root", default="/home/aesop/orbit-wars-torch")
    parser.add_argument("--remote-host", default="192.168.1.22")
    parser.add_argument("--remote-user", default="aesop")
    parser.add_argument("--remote-password", default="ghost-shark")
    parser.add_argument("--baseline-model", type=Path, default=DEFAULT_MAIN_ROOT / "models" / "torch_resnet_iter_21_last.pt")
    parser.add_argument("--active-model", type=Path, default=DEFAULT_MAIN_ROOT / "models" / "torch_resnet_tensor_loop_active.pt")
    parser.add_argument("--start-iteration", type=int, default=23)
    parser.add_argument("--duration-minutes", type=float, default=20.0)
    parser.add_argument("--max-batches", type=int, default=0, help="Pass through to each tensor generator; 0 means duration-limited.")
    parser.add_argument("--num-envs-local", type=int, default=256)
    parser.add_argument("--num-envs-remote", type=int, default=128)
    parser.add_argument("--targets-per-source", type=int, default=8)
    parser.add_argument("--ucb-coefficient", type=float, default=0.15, help="UCB exploration bonus coefficient for tensor generation; 0 disables UCB.")
    parser.add_argument("--noop-ucb-multiplier", type=float, default=10.0, help="Multiplier applied to the UCB bonus for no-op candidates.")
    parser.add_argument("--epsilon", type=float, default=0.20, help="Per env/source epsilon-greedy random candidate selection rate.")
    parser.add_argument("--noop-epsilon-multiplier", type=float, default=1.25, help="Multiplier applied to random epsilon scores for no-op candidates.")
    parser.add_argument("--random-policy", action="store_true", help="Generate with pure random candidate selection instead of active model scores.")
    parser.add_argument("--episode-steps", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=40)
    parser.add_argument("--record-until-step", type=int, default=0)
    parser.add_argument("--training-max-rows", type=int, default=5_000_000)
    parser.add_argument("--recent-fraction", type=float, default=0.70)
    parser.add_argument("--recent-games", type=int, default=1024, help="Use newest prepared tensor iterations until at least this many unique games are in the recent pool.")
    parser.add_argument("--replay-games", type=int, default=0, help="Randomly sample older replay parquet files until this many unique games are covered; 0 uses all replay.")
    parser.add_argument("--replay-required-column", default="target_is_orbiting", help="Skip prepared replay dirs that do not contain this schema marker column.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--eval-games", type=int, default=20, help="Evaluate candidate vs baseline before promotion; 0 disables promotion gate.")
    parser.add_argument("--eval-mode", choices=["full", "tensor"], default="full", help="Promotion gate evaluator.")
    parser.add_argument("--eval-batch-size", type=int, default=80, help="Batch size for tensor promotion gate.")
    parser.add_argument("--eval-seed", type=int, default=731000)
    parser.add_argument("--eval-jobs", type=int, default=4)
    parser.add_argument("--promote-min-win-rate", type=float, default=0.50)
    parser.add_argument("--loop-forever", action="store_true", help="Continue until externally stopped.")
    parser.add_argument("--stop-file", type=Path, default=TORCH_ROOT / "tensor_loop.stop", help="Create this file to stop after the current generation batch/iteration.")
    args = parser.parse_args()

    args.active_model.parent.mkdir(parents=True, exist_ok=True)
    if not args.active_model.exists():
        shutil.copy2(args.baseline_model, args.active_model)
        print(f"Bootstrapped active model from {args.baseline_model} -> {args.active_model}", flush=True)

    ssh, sftp = connect(args.remote_host, args.remote_user, args.remote_password)
    try:
        sync_paths = sorted((TORCH_ROOT / "orbit_wars_torch").glob("*.py")) + [
            TORCH_ROOT / "tools" / "tensor_generate_training_data.py",
            TORCH_ROOT / "pyproject.toml",
        ]
        for local in sync_paths:
            sync_file(sftp, local, f"{args.remote_root}/{local.relative_to(TORCH_ROOT).as_posix()}")

        iter_idx = args.start_iteration
        while True:
            if args.stop_file.exists():
                print(json.dumps({"event": "stop_requested", "iteration": iter_idx, "when": "before_iteration", "stop_file": str(args.stop_file)}), flush=True)
                break
            run_name = f"tensor_loop_iter_{iter_idx:03d}"
            iter_dir = args.main_root / "data" / "processed" / run_name
            inc_dir = iter_dir / "incremental_games"
            prepared_dir = iter_dir / "model_training_dataset_parts"
            log_dir = TORCH_ROOT / "logs" / run_name
            inc_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            remote_model = f"{args.remote_root}/models/tensor_loop_active.pt"
            sync_file(sftp, args.active_model, remote_model)
            remote_inc = f"{args.remote_root}/data/processed/{run_name}/incremental_games"
            ssh.exec_command(f"rm -rf {remote_inc} && mkdir -p {remote_inc}")[1].channel.recv_exit_status()
            remote_stop_file = f"{args.remote_root}/tensor_loop.stop"
            ssh.exec_command(f"rm -f {remote_stop_file}")[1].channel.recv_exit_status()

            local_cmd = [
                str(args.python),
                str(TORCH_ROOT / "tools" / "tensor_generate_training_data.py"),
                "--checkpoint", str(args.active_model),
                "--output-dir", str(inc_dir),
                "--num-envs", str(args.num_envs_local),
                "--duration-minutes", str(args.duration_minutes),
                "--max-batches", str(args.max_batches),
                "--episode-steps", str(args.episode_steps),
                "--rollout-steps", str(args.rollout_steps),
                "--record-until-step", str(args.record_until_step),
                "--targets-per-source", str(args.targets_per_source),
                "--ucb-coefficient", str(args.ucb_coefficient),
                "--noop-ucb-multiplier", str(args.noop_ucb_multiplier),
                "--epsilon", str(args.epsilon),
                "--noop-epsilon-multiplier", str(args.noop_epsilon_multiplier),
                "--device", "cuda",
                "--role", "local",
                "--seed", str(700_000 + iter_idx * 10_000),
                "--log-every-seconds", "60",
                "--stop-file", str(args.stop_file),
            ]
            if args.random_policy:
                local_cmd.append("--random-policy")
            local_log = log_dir / "local_generate.log"
            local_out = local_log.open("w", encoding="utf-8")
            local_out.write("COMMAND " + " ".join(local_cmd) + "\n")
            local_out.flush()
            local_proc = subprocess.Popen(local_cmd, cwd=str(TORCH_ROOT), stdout=local_out, stderr=subprocess.STDOUT)

            remote_cmd = (
                f"cd {args.remote_root} && "
                f".venv/bin/python3 tools/tensor_generate_training_data.py "
                f"--checkpoint {remote_model} --output-dir {remote_inc} "
                f"--num-envs {args.num_envs_remote} --duration-minutes {args.duration_minutes} "
                f"--max-batches {args.max_batches} "
                f"--episode-steps {args.episode_steps} --rollout-steps {args.rollout_steps} "
                f"--record-until-step {args.record_until_step} "
                f"--targets-per-source {args.targets_per_source} --ucb-coefficient {args.ucb_coefficient} "
                f"--noop-ucb-multiplier {args.noop_ucb_multiplier} --epsilon {args.epsilon} "
                f"--noop-epsilon-multiplier {args.noop_epsilon_multiplier} "
                f"{'--random-policy ' if args.random_policy else ''}"
                f"--device cuda --role remote "
                f"--seed {800_000 + iter_idx * 10_000} --log-every-seconds 60 "
                f"--stop-file {remote_stop_file}"
            )
            _, remote_stdout, remote_stderr = ssh.exec_command(remote_cmd)
            print(json.dumps({"event": "iteration_started", "iteration": iter_idx, "run_name": run_name}), flush=True)

            remote_log_path = log_dir / "remote_generate.log"
            remote_stop_sent = False
            with remote_log_path.open("w", encoding="utf-8") as remote_log:
                remote_log.write("COMMAND " + remote_cmd + "\n")
                while True:
                    if args.stop_file.exists() and not remote_stop_sent:
                        ssh.exec_command(f"touch {remote_stop_file}")[1].channel.recv_exit_status()
                        remote_stop_sent = True
                    while remote_stdout.channel.recv_ready():
                        text = remote_stdout.channel.recv(65536).decode("utf-8", errors="replace")
                        remote_log.write(text)
                        remote_log.flush()
                    while remote_stderr.channel.recv_stderr_ready():
                        text = remote_stderr.channel.recv_stderr(65536).decode("utf-8", errors="replace")
                        remote_log.write(text)
                        remote_log.flush()
                    local_done = local_proc.poll() is not None
                    remote_done = remote_stdout.channel.exit_status_ready()
                    if local_done and remote_done:
                        break
                    time.sleep(5)

            local_rc = local_proc.wait()
            local_out.close()
            remote_rc = remote_stdout.channel.recv_exit_status()
            if local_rc != 0:
                raise RuntimeError(f"local generation failed rc={local_rc}; see {local_log}")
            if remote_rc != 0:
                raise RuntimeError(f"remote generation failed rc={remote_rc}; see {remote_log_path}")

            downloaded = download_remote_parts(sftp, remote_inc, inc_dir)
            local_parts = len(list(inc_dir.glob("*.parquet")))
            print(json.dumps({"event": "generation_done", "iteration": iter_idx, "parts": local_parts, "downloaded": downloaded}), flush=True)

            prepare_log = log_dir / "prepare.log"
            run_checked(
                [
                    str(args.python),
                    str(args.main_root / "scripts" / "prepare_training_dataset.py"),
                    "--input-dir", str(inc_dir),
                    "--output-dir", str(prepared_dir),
                ],
                args.main_root,
                prepare_log,
            )

            model_base = args.main_root / "models" / f"torch_resnet_tensor_loop_iter_{iter_idx:03d}.pt"
            train_log = log_dir / "train.log"
            recent_paths, replay_paths, recent_game_count, replay_game_count = build_recent_replay_paths(
                args.main_root / "data" / "processed",
                iter_idx,
                args.recent_games,
                args.replay_games,
                args.replay_required_column,
            )
            train_cmd = [
                str(args.python),
                str(args.main_root / "scripts" / "train_resnet_model.py"),
                "--model-path", str(model_base),
                "--max-rows", str(args.training_max_rows),
                "--epochs", str(args.epochs),
            ]
            if replay_paths:
                for path in recent_paths:
                    train_cmd.extend(["--recent-dataset-path", str(path)])
                for path in replay_paths:
                    train_cmd.extend(["--replay-dataset-path", str(path)])
                train_cmd.extend(["--recent-fraction", str(args.recent_fraction)])
                print(
                    json.dumps(
                        {
                            "event": "training_mix",
                            "iteration": iter_idx,
                            "recent_paths": [str(path) for path in recent_paths],
                            "replay_paths": [str(path) for path in replay_paths],
                            "recent_games": recent_game_count,
                            "recent_game_target": args.recent_games,
                            "replay_games": replay_game_count,
                            "replay_game_target": args.replay_games,
                            "recent_fraction": args.recent_fraction,
                        }
                    ),
                    flush=True,
                )
            else:
                for path in recent_paths or [prepared_dir]:
                    train_cmd.extend(["--dataset-path", str(path)])
                print(
                    json.dumps(
                        {
                            "event": "training_mix",
                            "iteration": iter_idx,
                            "recent_paths": [str(path) for path in (recent_paths or [prepared_dir])],
                            "replay_paths": [],
                            "recent_games": recent_game_count,
                            "recent_game_target": args.recent_games,
                            "replay_games": 0,
                            "replay_game_target": args.replay_games,
                            "recent_fraction": 1.0,
                        }
                    ),
                    flush=True,
                )
            run_checked(
                train_cmd,
                args.main_root,
                train_log,
            )
            promoted = model_base.with_name(f"{model_base.stem}_last{model_base.suffix}")
            if not promoted.exists():
                promoted = model_base
            should_promote, win_rate = run_eval_gate(args, promoted, iter_idx, log_dir)
            if should_promote:
                backup = args.active_model.with_name(f"{args.active_model.stem}_backup_iter_{iter_idx}_{int(time.time())}{args.active_model.suffix}")
                shutil.copy2(args.active_model, backup)
                shutil.copy2(promoted, args.active_model)
                print(json.dumps({"event": "promoted", "iteration": iter_idx, "model": str(promoted), "active": str(args.active_model), "eval_win_rate": win_rate}), flush=True)
            else:
                print(json.dumps({"event": "promotion_skipped", "iteration": iter_idx, "model": str(promoted), "active": str(args.active_model), "eval_win_rate": win_rate}), flush=True)

            iter_idx += 1
            if args.stop_file.exists():
                print(json.dumps({"event": "stop_requested", "iteration": iter_idx - 1, "when": "after_iteration", "stop_file": str(args.stop_file)}), flush=True)
                break
            if not args.loop_forever:
                break
    finally:
        sftp.close()
        ssh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
