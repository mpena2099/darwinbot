// How the PWM path moves hobby servos that report nothing back: which channels
// get pulses yet, and how far a joint goal may move in one control tick. Plain
// C++ with no Arduino in it, so tests/test_firmware_pwm.py runs it on a PC.
#pragma once

#include <cstdint>

namespace darwinbot_esp32 {

class PwmMotion {
public:
    static constexpr int kMax = 16;
    // Ticks between two servos getting their first pulse (0.2 s at 50 Hz). The
    // first pulse makes a servo jump from wherever it is, at full speed: one at
    // a time keeps the inrush current to one servo.
    static constexpr uint32_t kStagger = 10;

    // Restart the staggered power-up at `tick`: after boot, after the driver
    // board came back, and after the servos were limp.
    void start(uint32_t tick) { start_ = tick; }

    // True once joint k (0, 1, 2... in wiring order) may get pulses.
    bool live(int k, uint32_t tick) const {
        return tick - start_ >= static_cast<uint32_t>(k) * kStagger;
    }

    // Goal position of joint k, in steps, before the first move() of it.
    void set(int k, float steps) { at_[k] = steps; }

    // Move joint k towards `goal` by at most `max_step` steps, and return where
    // it is now. A bus servo has a speed register for this; a PWM servo would
    // cross any jump of the goal at full speed.
    float move(int k, float goal, float max_step) {
        const float d = goal - at_[k];
        at_[k] = d > max_step ? at_[k] + max_step : d < -max_step ? at_[k] - max_step : goal;
        return at_[k];
    }

private:
    uint32_t start_ = 0;
    float at_[kMax] = {};
};

}  // namespace darwinbot_esp32
