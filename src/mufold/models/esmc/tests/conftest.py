import json

import numpy as np
import pytest


def pytest_addoption(parser):
    parser.addoption("--esmc-parity-errors", action="store_true", help="Report ESMC parity maximum absolute errors")


@pytest.fixture(autouse=True)
def measure_parity_errors(request, monkeypatch):
    if not request.config.getoption("--esmc-parity-errors") or request.node.path.name != "test_parity.py":
        return
    original = request.module.close
    record_property = request.getfixturevalue("record_property")

    def measured(actual, expected, **kwargs):
        delta = float(np.max(np.abs(np.asarray(actual).astype(np.float64) - expected)))
        record_property("esmc_max_abs_error", delta)
        original(actual, expected, **kwargs)

    monkeypatch.setattr(request.module, "close", measured)


def pytest_terminal_summary(terminalreporter):
    errors = {}
    for reports in terminalreporter.stats.values():
        for report in reports:
            for name, value in getattr(report, "user_properties", ()):
                if name == "esmc_max_abs_error":
                    errors[report.nodeid] = max(value, errors.get(report.nodeid, 0.0))
    if errors:
        terminalreporter.write_sep("-", "ESMC parity maximum absolute errors")
        terminalreporter.write_line(json.dumps(errors, indent=2, sort_keys=True))
