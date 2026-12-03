"""The iOS shell: what Xcode on the build machine will refuse.

Codemagic builds on the newest Xcode. Xcode 27 refuses to archive any target
below iOS 15, and every Capacitor 7 plugin pod still says 14.0, so build 17
failed at archive on 2026-12-03 while every check before it was green.
``mobile/scripts/check-native.mjs`` asserts the same, but only inside the
mobile CI; this gates every push.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IOS = ROOT / "mobile" / "ios" / "App"


def test_the_app_targets_ios_15() -> None:
    pbx = (IOS / "App.xcodeproj" / "project.pbxproj").read_text(encoding="utf-8")
    targets = re.findall(r"IPHONEOS_DEPLOYMENT_TARGET = ([0-9.]+);", pbx)
    assert targets and all(float(t) >= 15.0 for t in targets)


def test_every_pod_is_raised_to_ios_15() -> None:
    pod = (IOS / "Podfile").read_text(encoding="utf-8")
    hook = pod[pod.index("post_install"):]
    assert "installer.pods_project.targets.each" in hook
    assert "config.build_settings['IPHONEOS_DEPLOYMENT_TARGET'] = '15.0'" in hook
