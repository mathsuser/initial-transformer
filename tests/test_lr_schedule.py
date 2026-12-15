# To execute the full testing suite: in terminal after activating the suitable env: pytest
# To execute this test file while printing the details: pytest tests/test_lr_schedule.py -v -s
# To execute a specific test in this file, say test_decay_policies: pytest tests/test_lr_schedule.py::test_decay_policies -v -s



from initial_transformer.config import SchedulerConfig, Scheduler
from initial_transformer.training import _validate_schedule_behavior
import pytest


@pytest.mark.parametrize(
    "schedule, schedule_kwargs, expected",
    [
        ("constant", None, {1: 1, 2: 1, 3: 1}),
        ("exponential", {"gamma": 0.5}, {1: 1, 2: 0.5, 3: 0.25}),
        ("linear", {"end_lr": 0}, {1: 1, 2: 0.5, 3: 0}),
        ("polynomial", {"a": 1, "b": 1}, {1: 1, 2: 0.5, 3: 1 / 3}),
        ("cosine", {"end_lr": 0}, {1: 1, 2: 0.5, 3: 0}),
    ],
)
def test_decay_policies(schedule, schedule_kwargs, expected):
    scheduler_cfg = SchedulerConfig(
        schedule=schedule,
        schedule_kwargs=schedule_kwargs,
        warm_up=False,
    )
    scheduler = Scheduler(config=scheduler_cfg, num_steps=3, optimizer_lr=1)
    assert scheduler.get_schedule() == pytest.approx(expected)


def test_warm_up_behavior():
    cst_scheduler_cfg = SchedulerConfig(warm_up=True,
                                    warm_up_duration=2,
                                    initial_lr=1,
                                    )
    linear_scheduler_cfg = SchedulerConfig(
                                    schedule="linear",
                                    schedule_kwargs={"end_lr":0.5},
                                    warm_up=True,
                                    warm_up_duration=2,
                                    initial_lr=1,
                                    )
    constant_scheduler = Scheduler(config=cst_scheduler_cfg, num_steps=4, optimizer_lr=3)
    linear_scheduler = Scheduler(config=linear_scheduler_cfg, num_steps=4, optimizer_lr=3)
    output_constant_warm_up = constant_scheduler.get_schedule()
    output_linear_warm_up = linear_scheduler.get_schedule()
    expected_constant_warm_up = {1: 1,
                        2: 2,
                        3: 3,
                        4: 3}
    expected_linear_warm_up = {1: 1,
                            2: 2,
                            3: 3,
                            4: 0.5}
    assert output_constant_warm_up == expected_constant_warm_up
    assert output_linear_warm_up == expected_linear_warm_up

    
def test_invalid_scheduler_configurations():
    # invalid policy-specific hyperparameters
    with pytest.raises(ValueError, match= "Unsupported linear options: 'horizon'"):
        linear_scheduler_cfg = SchedulerConfig(
                                            schedule="linear",
                                            schedule_kwargs={"horizon":0.5},
                                            warm_up=True,
                                            warm_up_duration=2,
                                            initial_lr=1,
                                            )
        linear_scheduler = Scheduler(config=linear_scheduler_cfg, num_steps= 10, optimizer_lr= 20)

    # missing required hyperparameters
    with pytest.raises(ValueError, match= "Missing polynomial options: b"):
        polynomial_scheduler_cfg = SchedulerConfig(
                                                schedule="polynomial",
                                                schedule_kwargs={"a":0.5},
                                                warm_up=True,
                                                warm_up_duration=2,
                                                initial_lr=1,
                                                )
        polynomial_scheduler = Scheduler(config=polynomial_scheduler_cfg, num_steps= 10, optimizer_lr= 20)    

    # incompatible learning rates
    with pytest.raises(ValueError, match= "initial_lr must be strictly less than peak_lr."):
        scheduler_cfg = SchedulerConfig(warm_up=True,
                                                warm_up_duration=2,
                                                initial_lr=1,
                                                peak_lr= 0.5
                                                )
        scheduler = Scheduler(config=scheduler_cfg, num_steps= 10, optimizer_lr= 20)

    # incompatible warm-up duration 
    with pytest.raises(ValueError, match= "warm_up_duration must be strictly less than num_steps."):
        scheduler_cfg = SchedulerConfig(warm_up=True,
                                                    warm_up_duration=5,
                                                    initial_lr=1
                                                    )
        cheduler = Scheduler(config=scheduler_cfg, num_steps= 4, optimizer_lr= 20)

    # invalid step index
    with pytest.raises(ValueError, match=r"^step must be in \[1, 4\]$"):
        scheduler_cfg = SchedulerConfig(warm_up=True,
                                                    warm_up_duration=2,
                                                    initial_lr=1
                                                    )
        scheduler = Scheduler(config=scheduler_cfg, num_steps= 4, optimizer_lr= 20)
        lr = scheduler.get_lr(step= 5)


def test_invalid_external_schedules():
    invalid_schedule_1 = {1: 1, 4: 2}
    invalid_schedule_2 = {1: 1, 2.5: 2}
    invalid_schedule_3 = {1: 1, 2: -4}

    with pytest.raises(ValueError, match=r"^lr_schedule must cover every step from 1 to 2$"):
        _validate_schedule_behavior(invalid_schedule_1, num_steps=2)

    with pytest.raises(TypeError, match=r"^lr_schedule steps must be integers$"):
        _validate_schedule_behavior(invalid_schedule_2, num_steps=2)

    with pytest.raises(ValueError, match=r"^lr_schedule learning rate at step 2 must be finite and non-negative$"):
        _validate_schedule_behavior(invalid_schedule_3, num_steps=2)


