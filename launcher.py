"""
Unified operator entrypoint for FedHealth.
"""

from __future__ import annotations

import argparse
import importlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import uvicorn

from utils.prepare_data import generate_synthetic_data, prepare_data
from utils.runtime import create_run_context, load_config


def _base_command() -> List[str]:
    return [sys.executable]


def _spawn(command: List[str], cwd: Path, log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    print(f"[launcher] starting: {' '.join(command)}")
    return subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=handle,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )


def _terminate(processes: List[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
        except Exception:
            pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except Exception:
            process.kill()


def command_prepare_data(args) -> None:
    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})

    if args.synthetic:
        generate_synthetic_data(
            output_dir=args.output_dir or paths_cfg.get("data_dir", "./data"),
            num_clients=args.num_clients or data_cfg.get("num_clients", 5),
            samples_per_client=args.samples_per_client,
            seed=args.seed or data_cfg.get("partition_seed", 42),
        )
    else:
        prepare_data(
            data_source=args.data_source or paths_cfg.get("data_dir", "./data"),
            output_dir=args.output_dir or paths_cfg.get("data_dir", "./data"),
            num_clients=args.num_clients or data_cfg.get("num_clients", 5),
            alpha=args.alpha if args.alpha is not None else data_cfg.get("dirichlet_alpha", 0.5),
            seed=args.seed or data_cfg.get("partition_seed", 42),
        )


def command_train_server(args) -> None:
    command = _base_command() + ["server.py", "--config", args.config]
    if args.profile:
        command += ["--profile", args.profile]
    if args.preset:
        command += ["--preset", args.preset]
    if args.run_dir:
        command += ["--run-dir", args.run_dir]
    if args.rounds:
        command += ["--rounds", str(args.rounds)]
    if args.min_clients:
        command += ["--min-clients", str(args.min_clients)]
    if args.server_address:
        command += ["--server-address", args.server_address]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def command_train_client(args) -> None:
    command = _base_command() + ["client.py", "--client-id", str(args.client_id), "--config", args.config]
    if args.profile:
        command += ["--profile", args.profile]
    if args.preset:
        command += ["--preset", args.preset]
    if args.server:
        command += ["--server", args.server]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def command_train_local(args) -> None:
    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    project_root = Path(__file__).resolve().parent
    run_context = create_run_context(cfg, run_dir=args.run_dir)
    log_root = Path(cfg.get("runtime", {}).get("launcher_log_dir", "./runs/launcher"))
    client_count = args.client_count or cfg.get("launcher", {}).get("local_client_count", 3)
    server_address = cfg.get("federated", {}).get("server_address", "127.0.0.1:8080")

    processes: List[subprocess.Popen] = []
    try:
        server_cmd = _base_command() + [
            "server.py",
            "--config",
            args.config,
            "--run-dir",
            run_context.run_dir,
        ]
        if args.profile:
            server_cmd += ["--profile", args.profile]
        if args.preset:
            server_cmd += ["--preset", args.preset]
        if args.rounds:
            server_cmd += ["--rounds", str(args.rounds)]
        if args.min_clients:
            server_cmd += ["--min-clients", str(args.min_clients)]
        processes.append(_spawn(server_cmd, project_root, Path(log_root) / f"{run_context.run_id}_server.log"))

        time.sleep(float(cfg.get("launcher", {}).get("startup_grace_seconds", 4.0)))
        for client_id in range(1, client_count + 1):
            client_cmd = _base_command() + [
                "client.py",
                "--config",
                args.config,
                "--client-id",
                str(client_id),
                "--server",
                server_address,
            ]
            if args.profile:
                client_cmd += ["--profile", args.profile]
            if args.preset:
                client_cmd += ["--preset", args.preset]
            processes.append(
                _spawn(client_cmd, project_root, Path(log_root) / f"{run_context.run_id}_client_{client_id}.log")
            )
            time.sleep(float(cfg.get("launcher", {}).get("client_start_delay_seconds", 2.0)))

        exit_code = processes[0].wait()
        if exit_code != 0:
            raise SystemExit(exit_code)
    finally:
        _terminate(processes[1:])


def command_serve_monitoring(args) -> None:
    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    monitoring_cfg = cfg.get("monitoring", {})
    os.environ["FEDHEALTH_CONFIG"] = args.config
    if args.profile:
        os.environ["FEDHEALTH_PROFILE"] = args.profile
    import monitoring_server

    monitoring_module = importlib.reload(monitoring_server)
    uvicorn.run(
        monitoring_module.app,
        host=args.host or monitoring_cfg.get("host", "127.0.0.1"),
        port=args.port or monitoring_cfg.get("port", 8000),
        reload=bool(monitoring_cfg.get("reload", False)),
    )


def command_serve_realtime(args) -> None:
    command = _base_command() + ["-m", "realtime.ecg_stream", "--config", args.config]
    if args.profile:
        command += ["--profile", args.profile]
    if args.preset:
        command += ["--preset", args.preset]
    if args.run_dir:
        command += ["--run-dir", args.run_dir]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def command_demo_stream(args) -> None:
    command = _base_command() + ["demo_ecg_client.py", "--duration", str(args.duration)]
    if args.uri:
        command += ["--uri", args.uri]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def command_evaluate(args) -> None:
    command = _base_command() + ["evaluate_best_model.py", "--config", args.config]
    if args.profile:
        command += ["--profile", args.profile]
    if args.preset:
        command += ["--preset", args.preset]
    if args.run_dir:
        command += ["--run-dir", args.run_dir]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def command_launch_all(args) -> None:
    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    project_root = Path(__file__).resolve().parent
    run_context = create_run_context(cfg, run_dir=args.run_dir)
    log_root = Path(cfg.get("runtime", {}).get("launcher_log_dir", "./runs/launcher"))
    processes: List[subprocess.Popen] = []
    try:
        monitoring_cmd = _base_command() + [
            "launcher.py",
            "serve-monitoring",
            "--config",
            args.config,
        ]
        if args.profile:
            monitoring_cmd += ["--profile", args.profile]
        if args.preset:
            monitoring_cmd += ["--preset", args.preset]
        processes.append(_spawn(monitoring_cmd, project_root, Path(log_root) / f"{run_context.run_id}_monitoring.log"))

        time.sleep(2)
        train_args = argparse.Namespace(
            config=args.config,
            profile=args.profile,
            preset=args.preset,
            run_dir=run_context.run_dir,
            client_count=args.client_count,
            rounds=args.rounds,
            min_clients=args.min_clients,
        )
        command_train_local(train_args)

        if args.with_realtime:
            realtime_cmd = _base_command() + [
                "launcher.py",
                "serve-realtime",
                "--config",
                args.config,
                "--run-dir",
                run_context.run_dir,
            ]
            if args.profile:
                realtime_cmd += ["--profile", args.profile]
            if args.preset:
                realtime_cmd += ["--preset", args.preset]
            processes.append(_spawn(realtime_cmd, project_root, Path(log_root) / f"{run_context.run_id}_realtime.log"))
            time.sleep(3)

        if args.with_demo_stream:
            demo_cmd = _base_command() + [
                "launcher.py",
                "demo-stream",
                "--duration",
                str(args.demo_duration),
            ]
            processes.append(_spawn(demo_cmd, project_root, Path(log_root) / f"{run_context.run_id}_demo_stream.log"))

        print(f"[launcher] dashboard should be available at {cfg.get('launcher', {}).get('monitoring_url', 'http://127.0.0.1:8000')}")
        while processes:
            time.sleep(1)
            alive = [process for process in processes if process.poll() is None]
            if len(alive) != len(processes):
                break
    finally:
        _terminate(processes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FedHealth launcher")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data")
    prepare.add_argument("--config", default="config.yaml")
    prepare.add_argument("--profile", default=None)
    prepare.add_argument("--preset", default=None)
    prepare.add_argument("--data-source", default=None)
    prepare.add_argument("--output-dir", default=None)
    prepare.add_argument("--num-clients", type=int, default=None)
    prepare.add_argument("--alpha", type=float, default=None)
    prepare.add_argument("--seed", type=int, default=None)
    prepare.add_argument("--synthetic", action="store_true")
    prepare.add_argument("--samples-per-client", type=int, default=2000)
    prepare.set_defaults(func=command_prepare_data)

    train_server = subparsers.add_parser("train-server")
    train_server.add_argument("--config", default="config.yaml")
    train_server.add_argument("--profile", default=None)
    train_server.add_argument("--preset", default=None)
    train_server.add_argument("--run-dir", default=None)
    train_server.add_argument("--rounds", type=int, default=None)
    train_server.add_argument("--min-clients", type=int, default=None)
    train_server.add_argument("--server-address", default=None)
    train_server.set_defaults(func=command_train_server)

    train_client = subparsers.add_parser("train-client")
    train_client.add_argument("--config", default="config.yaml")
    train_client.add_argument("--profile", default=None)
    train_client.add_argument("--preset", default=None)
    train_client.add_argument("--client-id", type=int, required=True)
    train_client.add_argument("--server", default=None)
    train_client.set_defaults(func=command_train_client)

    train_local = subparsers.add_parser("train-local")
    train_local.add_argument("--config", default="config.yaml")
    train_local.add_argument("--profile", default=None)
    train_local.add_argument("--preset", default=None)
    train_local.add_argument("--run-dir", default=None)
    train_local.add_argument("--client-count", type=int, default=None)
    train_local.add_argument("--rounds", type=int, default=None)
    train_local.add_argument("--min-clients", type=int, default=None)
    train_local.set_defaults(func=command_train_local)

    serve_monitoring = subparsers.add_parser("serve-monitoring")
    serve_monitoring.add_argument("--config", default="config.yaml")
    serve_monitoring.add_argument("--profile", default=None)
    serve_monitoring.add_argument("--preset", default=None)
    serve_monitoring.add_argument("--host", default=None)
    serve_monitoring.add_argument("--port", type=int, default=None)
    serve_monitoring.set_defaults(func=command_serve_monitoring)

    serve_realtime = subparsers.add_parser("serve-realtime")
    serve_realtime.add_argument("--config", default="config.yaml")
    serve_realtime.add_argument("--profile", default=None)
    serve_realtime.add_argument("--preset", default=None)
    serve_realtime.add_argument("--run-dir", default=None)
    serve_realtime.set_defaults(func=command_serve_realtime)

    demo_stream = subparsers.add_parser("demo-stream")
    demo_stream.add_argument("--uri", default=None)
    demo_stream.add_argument("--duration", type=float, default=30.0)
    demo_stream.set_defaults(func=command_demo_stream)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--config", default="config.yaml")
    evaluate.add_argument("--profile", default=None)
    evaluate.add_argument("--preset", default=None)
    evaluate.add_argument("--run-dir", default=None)
    evaluate.set_defaults(func=command_evaluate)

    launch_all = subparsers.add_parser("launch-all")
    launch_all.add_argument("--config", default="config.yaml")
    launch_all.add_argument("--profile", default=None)
    launch_all.add_argument("--preset", default=None)
    launch_all.add_argument("--run-dir", default=None)
    launch_all.add_argument("--client-count", type=int, default=None)
    launch_all.add_argument("--rounds", type=int, default=None)
    launch_all.add_argument("--min-clients", type=int, default=None)
    launch_all.add_argument("--with-realtime", action="store_true")
    launch_all.add_argument("--with-demo-stream", action="store_true")
    launch_all.add_argument("--demo-duration", type=float, default=30.0)
    launch_all.set_defaults(func=command_launch_all)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
