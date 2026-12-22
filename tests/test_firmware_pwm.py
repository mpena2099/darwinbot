"""firmware/esp32/src/pwm_motion.h, compiled on the PC: staggered start and speed limit."""

import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "firmware" / "esp32" / "src"

MAIN = """
#include <cmath>
#include <cstdio>
#include "pwm_motion.h"
using darwinbot_esp32::PwmMotion;
#define CHECK(x) if (!(x)) { std::printf("line %d: %s\\n", __LINE__, #x); return 1; }
int main() {
    PwmMotion m;
    // boot: joint k gets its first pulse k * kStagger ticks in, never two at once
    int live = 0;
    for (uint32_t t = 0; t < 16 * PwmMotion::kStagger; ++t) {
        int now = 0;
        for (int k = 0; k < 16; ++k) now += m.live(k, t);
        CHECK(now - live <= 1);
        live = now;
    }
    CHECK(live == 16);
    // a restart staggers again, also across the wrap of the tick counter
    const uint32_t late = 0xFFFFFFFBu;
    m.start(late);
    CHECK(m.live(0, late) && !m.live(1, late + 9) && m.live(1, late + 10));
    // a jump of the goal is crossed at the limit, both ways, and lands on it
    m.set(3, 2048.0f);
    float at = 2048.0f;
    for (int t = 0; t < 10; ++t) {
        const float next = m.move(3, 2500.0f, 50.0f);
        CHECK(next - at <= 50.0f && next >= at);
        at = next;
    }
    CHECK(at == 2500.0f);
    CHECK(m.move(3, 2000.0f, 50.0f) == 2450.0f);
    // a goal within the limit is followed exactly
    CHECK(m.move(3, 2460.0f, 50.0f) == 2460.0f);
    return 0;
}
"""


def test_pwm_motion(tmp_path):
    cxx = next((c for c in ("g++", "clang++", "c++") if shutil.which(c)), None)
    if cxx is None:
        pytest.skip("no C++ compiler")
    main = tmp_path / "main.cpp"
    main.write_text(MAIN)
    exe = tmp_path / "pwm"
    subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{SRC}",
                    str(main), "-o", str(exe)], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
