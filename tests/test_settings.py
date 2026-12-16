"""The settings table: every default passes its own checks."""

from bratan_ai.settings import CHECKED, SETTINGS


def test_every_setting_default_is_one_its_own_checks_accept():
    for name in CHECKED:
        setting = SETTINGS[name]
        default = setting.default
        if setting.kind == "usd":
            default = f"{default / 1_000_000:.2f}"
        stored = setting.check(default)
        assert setting.load(str(stored)) == setting.default, name
