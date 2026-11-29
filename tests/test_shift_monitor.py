from phystta.monitoring import ShiftMonitor, detection_delay


def test_shift_monitor_alerts_after_consecutive_exceedances():
    mon = ShiftMonitor(alert_quantile=0.9, min_consecutive_alerts=2)
    mon.calibrate({"mmd": [0.1, 0.12, 0.09, 0.11, 0.1, 0.13]})
    e1 = mon.update("mmd", 0.2, 0)
    e2 = mon.update("mmd", 0.21, 1)
    assert e1.alert is False
    assert e2.alert is True


def test_detection_delay():
    mon = ShiftMonitor(alert_quantile=0.9, min_consecutive_alerts=1)
    mon.calibrate({"mmd": [0.1, 0.1, 0.1, 0.1, 0.1]})
    events = [mon.update("mmd", s, i) for i, s in enumerate([0.05, 0.07, 0.2])]
    d = detection_delay(events, drift_start_step=1)
    assert d >= 0


def test_missing_score_breaks_run_and_failed_calibration_preserves_threshold():
    import pytest
    mon = ShiftMonitor(0.8, 2)
    mon.calibrate({"x":[0.,0.,0.,0.,0.]})
    mon.update("x",1.,1)
    assert mon.update("x",float("nan"),2).reason == "missing_score"
    assert not mon.update("x",1.,3).alert
    with pytest.raises(RuntimeError):
        mon.calibrate({"other":[1.]})
    assert mon.calibration()["baseline_counts"] == {"x":5}
    assert mon.update("x",1.,4).alert
    mon.reset()
    assert not mon.update("x",1.,5).alert
