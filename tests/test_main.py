import copy
import pytest 
import sys
from pathlib import Path
from scripts.train import (_resolve_cli_overrides, 
                           parse_cli_args, 
                           _validate_config, )

# to be refactored to use @pytest.mark.parametrize
def test_parse_cli_args(monkeypatch, capsys, tmpdir):

    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "fresh"])
    args = parse_cli_args()

    assert args.mode == "fresh"

    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "invalid"])
    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()

    assert exc_info.value.code == 2
    assert "argument --mode: invalid choice: 'invalid'" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "resume"])

    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()

    assert exc_info.value.code == 2
    assert "--run-dir must be provided in resume mode." in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "resume", "--run-dir", str(tmpdir)])
    args = parse_cli_args()
    assert args.run_dir == str(tmpdir)

    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "resume", "--run-dir", str(tmpdir), "--device", "mps"])
    args = parse_cli_args()
    assert args.device == "mps"


    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "resume", "--run-dir", str(tmpdir), "--device", "invalid"])
    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()
    assert exc_info.value.code == 2    
    assert "argument --device: invalid choice: 'invalid'" in capsys.readouterr().err


    # Default mode and omitted overrides
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = parse_cli_args()

    assert args.mode == "fresh"
    assert args.run_dir is None
    assert args.config is None
    assert args.device is None
    assert args.num_steps is None
    assert args.scheduler_mode is None
    assert args.optimizer_kwargs is None

    # Forbidden override in resume mode
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--mode", "resume",
         "--run-dir", str(tmpdir), "--num-steps", "100"]
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()

    assert exc_info.value.code == 2

    # Valid JSON dictionary
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--optimizer-kwargs", '{"lr": 0.001}']
    )
    args = parse_cli_args()

    assert args.optimizer_kwargs == {"lr": 0.001}

    # Malformed JSON
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--optimizer-kwargs", '{"lr":}']
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()

    assert exc_info.value.code == 2

    # Valid JSON with an invalid type
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--optimizer-kwargs", "[1, 2]"]
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_cli_args()

    assert exc_info.value.code == 2

    # Numerical argument types
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--num-steps", "100", "--max-norm", "0.5"]
    )
    args = parse_cli_args()

    assert args.num_steps == 100
    assert isinstance(args.num_steps, int)
    assert args.max_norm == 0.5
    assert isinstance(args.max_norm, float)

    # Explicit boolean arguments
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--gradient-clipping", "false",
         "--warm-up", "true"]
    )
    args = parse_cli_args()

    assert args.gradient_clipping == "false"
    assert args.warm_up == "true"


@pytest.mark.parametrize(
    ("config", "expected_exception", "expected_message"),
    [
        pytest.param(
            {
                "runtime": {},
                "data": {},
                "model": {},
                "training": {},
                "scheduler": {},
            },
            None,
            None,
            id="valid-configuration",
        ),
        pytest.param(
            [],
            TypeError,
            "Loaded configuration must be a dictionary",
            id="configuration-is-not-a-dictionary",
        ),
        pytest.param(
            {
                "runtime": {},
                "data": {},
                "model": {},
                "scheduler": {},
            },
            ValueError,
            "Missing keys",
            id="missing-required-section",
        ),
        pytest.param(
            {
                "runtime": {},
                "data": {},
                "model": {},
                "training": {},
                "scheduler": {},
                "extra": {},
            },
            ValueError,
            "Unexpected keys",
            id="unexpected-section",
        ),
        pytest.param(
            {
                "runtime": [],
                "data": {},
                "model": {},
                "training": {},
                "scheduler": {},
            },
            TypeError,
            "runtime must be a dictionary",
            id="section-is-not-a-dictionary",
        ),
        pytest.param(
            {
                "runtime": {},
                "data": {},
                "model": {},
                "training": {},
                "scheduler": None,
            },
            None,
            None,
            id="scheduler-may-be-none",
        ),
        pytest.param(
            {
                "runtime": {},
                "data": {},
                "model": {},
                "training": {},
                "scheduler": [],
            },
            TypeError,
            "scheduler must be a dictionary or None",
            id="scheduler-is-invalid-type",
        ),
    ],
)
def test_validate_config(config, expected_exception, expected_message):
    if expected_exception is None:
        _validate_config(config)
    else:
        with pytest.raises(expected_exception, match=expected_message):
            _validate_config(config)


# Omitted CLI arguments leave the supplied configuration unchanged.
def test_resolve_cli_overrides_preserves_config_when_overrides_are_omitted(monkeypatch):
    config = {
        "runtime": {"device": "cpu"},
        "data": {"micro_batch_size": 4},
        "model": {"d_model": 128},
        "training": {
            "optimizer_name": "Adam",
            "optimizer_kwargs": {"lr": 0.001},
            "num_steps": 100,
            "gradient_clipping": True,
            "max_norm": 0.4,
            "gradient_accumulation_steps": 1,
        },
        "scheduler": {
            "schedule": "cosine",
            "schedule_kwargs": {"end_lr": 0.00001},
            "warm_up": True,
        },
    }
    expected_config = copy.deepcopy(config)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = parse_cli_args()

    _resolve_cli_overrides(config, args)
    assert config == expected_config

def test_resolve_cli_overrides_with_overrides(monkeypatch):
    config = {
        "runtime": {"device": "cpu"},
        "data": {"micro_batch_size": 4},
        "model": {"d_model": 128},
        "training": {
            "optimizer_name": "Adam",
            "optimizer_kwargs": {"lr": 0.001},
            "num_steps": 100,
            "gradient_clipping": True,
            "max_norm": 0.4,
            "gradient_accumulation_steps": 1,
        },
        "scheduler": {
            "schedule": "cosine",
            "schedule_kwargs": {"end_lr": 0.00001},
            "warm_up": True,
        },
    }
    expected_config = copy.deepcopy(config)
    expected_config["runtime"]["device"] = "mps"
    expected_config["data"]["micro_batch_size"] = 8
    expected_config["training"].update(
        {
            "optimizer_name": "AdamW",
            "optimizer_kwargs": {"lr": 0.001, "eps": 1e-8},
            "num_steps": 50,
            "gradient_clipping": False,
            "max_norm": 1.0,
            "gradient_accumulation_steps": 2,
        }
    )
    expected_config["scheduler"] = {
        "schedule": "linear",
        "schedule_kwargs": {"end_lr": 0.0001},
        "warm_up": False,
        "warm_up_duration": 5,
        "initial_lr": 0.00002,
        "peak_lr": 0.002,
    }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--device", "mps",
            "--micro-batch-size", "8",
            "--optimizer-name", "AdamW",
            "--optimizer-kwargs", '{"eps": 1e-8}',
            "--num-steps", "50",
            "--gradient-clipping", "false",
            "--max-norm", "1.0",
            "--gradient-accumulation-steps", "2",
            "--scheduler-mode", "enable",
            "--schedule", "linear",
            "--schedule-kwargs", '{"end_lr": 0.0001}',
            "--warm-up", "false",
            "--warm-up-duration", "5",
            "--initial-lr", "0.00002",
            "--peak-lr", "0.002",
        ],
    )
    args = parse_cli_args()

    _resolve_cli_overrides(config, args)
    assert config == expected_config


def test_resolve_cli_overrides_replaces_optimizer_value_and_uses_scheduler_defaults(
    monkeypatch,
):
    config = {
        "runtime": {"device": "cpu"},
        "data": {"micro_batch_size": 4},
        "model": {"d_model": 128},
        "training": {
            "optimizer_name": "Adam",
            "optimizer_kwargs": {"lr": 0.001, "eps": 1e-8},
            "num_steps": 100,
            "gradient_clipping": True,
            "max_norm": 0.4,
            "gradient_accumulation_steps": 1,
        },
        "scheduler": {
            "schedule": "linear",
            "schedule_kwargs": {"end_lr": 0.0003},
            "warm_up": False,
            "warm_up_duration": 3,
            "initial_lr": 0.0005,
            "peak_lr": 0.005,
        },
    }
    expected_config = copy.deepcopy(config)
    expected_config["training"]["optimizer_kwargs"]["lr"] = 0.002
    expected_config["scheduler"] = {
        "schedule": "cosine",
        "schedule_kwargs": {"end_lr": 0.00001},
        "warm_up": True,
        "warm_up_duration": 10,
        "initial_lr": 0.00001,
        "peak_lr": None,
    }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--optimizer-kwargs", '{"lr": 0.002}',
            "--scheduler-mode", "enable",
        ],
    )
    args = parse_cli_args()

    _resolve_cli_overrides(config, args)
    assert config == expected_config


@pytest.mark.parametrize(
    ("initial_scheduler", "cli_args", "expected_scheduler"),
    [
        pytest.param(
            None,
            [],
            None,
            id="preserve-disabled-scheduler",
        ),
        pytest.param(
            None,
            ["--scheduler-mode", "enable"],
            {
                "schedule": "cosine",
                "schedule_kwargs": {"end_lr": 0.00001},
                "warm_up": True,
                "warm_up_duration": 10,
                "initial_lr": 0.00001,
                "peak_lr": None,
            },
            id="enable-disabled-scheduler",
        ),
        pytest.param(
            {"schedule": "cosine"},
            ["--scheduler-mode", "disable"],
            None,
            id="disable-existing-scheduler",
        ),
        pytest.param(
            {"schedule": "cosine"},
            ["--scheduler-mode", "enable", "--schedule", "linear"],
            {
                "schedule": "linear",
                "schedule_kwargs": {},
                "warm_up": True,
                "warm_up_duration": 10,
                "initial_lr": 0.00001,
                "peak_lr": None,
            },
            id="non-cosine-scheduler-without-kwargs",
        ),
    ],
)
def test_resolve_cli_scheduler(
    monkeypatch, initial_scheduler, cli_args, expected_scheduler
):
    config = {
        "runtime": {},
        "data": {},
        "model": {},
        "training": {},
        "scheduler": copy.deepcopy(initial_scheduler),
    }

    expected_config = copy.deepcopy(config)
    expected_config["scheduler"] = expected_scheduler

    monkeypatch.setattr(sys, "argv", ["train.py", *cli_args])
    args = parse_cli_args()

    _resolve_cli_overrides(config, args)

    assert config == expected_config    

def test_resolve_cli_rejects_invalid_optimizer_kwargs(monkeypatch):
    config = {
        "runtime": {},
        "data": {},
        "model": {},
        "training": {"optimizer_kwargs": []},
        "scheduler": None,
    }

    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--optimizer-kwargs", '{"lr": 0.002}'],
    )
    args = parse_cli_args()

    with pytest.raises(
        TypeError,
        match="optimizer_kwargs must be a dictionary",
    ):
        _resolve_cli_overrides(config, args)    

@pytest.mark.parametrize(
    "training_config",
    [
        pytest.param(
            {},
            id="optimizer-kwargs-absent",
        ),
        pytest.param(
            {"optimizer_kwargs": None},
            id="optimizer-kwargs-none",
        ),
    ],
)
def test_resolve_cli_initialises_optimizer_kwargs(
    monkeypatch, training_config
):
    config = {
        "runtime": {},
        "data": {},
        "model": {},
        "training": copy.deepcopy(training_config),
        "scheduler": None,
    }

    expected_config = copy.deepcopy(config)
    expected_config["training"]["optimizer_kwargs"] = {
        "lr": 0.002
    }

    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--optimizer-kwargs", '{"lr": 0.002}'],
    )
    args = parse_cli_args()

    _resolve_cli_overrides(config, args)

    assert config == expected_config

@pytest.mark.parametrize(
    "cli_args",
    [
        pytest.param(
            ["--schedule", "linear"],
            id="scheduler-field-without-mode",
        ),
        pytest.param(
            ["--scheduler-mode", "disable", "--schedule", "linear"],
            id="scheduler-field-with-disable-mode",
        ),
    ],
)
def test_resolve_cli_rejects_invalid_scheduler_arguments(
    monkeypatch, cli_args
):
    config = {
        "runtime": {},
        "data": {},
        "model": {},
        "training": {},
        "scheduler": None,
    }

    monkeypatch.setattr(sys, "argv", ["train.py", *cli_args])
    args = parse_cli_args()

    with pytest.raises(
        ValueError,
        match="Scheduler fields require --scheduler-mode enable",
    ):
        _resolve_cli_overrides(config, args)    