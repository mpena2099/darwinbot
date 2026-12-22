#include "pwm.h"

#include <Arduino.h>
#include <Wire.h>

namespace darwinbot_esp32 {
namespace {

constexpr uint8_t kMode1 = 0x00;
constexpr uint8_t kMode2 = 0x01;
constexpr uint8_t kPrescale = 0xFE;
constexpr uint8_t kLed0OnL = 0x06;
constexpr uint8_t kSleep = 0x10;
constexpr uint8_t kAutoIncrement = 0x20;
// 25 MHz oscillator / (4096 counts * 50 Hz) - 1, rounded: about 50 Hz.
constexpr uint8_t kPrescale50Hz = 121;
constexpr float kHalfPi = 1.5707963267948966f;

uint16_t clamp_pulse(float us) {
    if (us < 500.0f) return 500;
    if (us > 2500.0f) return 2500;
    return static_cast<uint16_t>(us + 0.5f);
}

}  // namespace

uint16_t joint_pulse(float rad) {
    return clamp_pulse(1500.0f + rad * (1000.0f / kHalfPi));
}

uint16_t wheel_pulse(float speed, float wheel_speed) {
    if (!(wheel_speed > 0.0f)) return 1500;
    float us = 1500.0f + 500.0f * speed / wheel_speed;
    if (us < 1000.0f) us = 1000.0f;
    if (us > 2000.0f) us = 2000.0f;
    return static_cast<uint16_t>(us + 0.5f);
}

bool Pwm::write_reg(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(kPwmAddress);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

bool Pwm::begin() {
    Wire.begin(kPwmSdaPin, kPwmSclPin);
    Wire.setClock(400000);
    // Sleep, set the 50 Hz prescale, then wake with the oscillator running.
    if (!write_reg(kMode1, kSleep)) return false;
    if (!write_reg(kPrescale, kPrescale50Hz)) return false;
    write_reg(kMode2, 0x04);   // totem pole outputs
    write_reg(kMode1, kAutoIncrement);
    delay(5);                  // the oscillator needs 500 us to settle
    return true;
}

bool Pwm::healthy() {
    Wire.beginTransmission(kPwmAddress);
    Wire.write(kMode1);
    if (Wire.endTransmission() != 0) return false;
    if (Wire.requestFrom(kPwmAddress, static_cast<uint8_t>(1)) != 1) return false;
    return Wire.read() == kAutoIncrement;
}

void Pwm::set_pulse(uint8_t channel, uint16_t us) {
    if (channel > 15) return;
    uint32_t off = static_cast<uint32_t>(us) * 4096u / 20000u;   // 20 ms period
    if (off > 4095u) off = 4095u;
    Wire.beginTransmission(kPwmAddress);
    Wire.write(static_cast<uint8_t>(kLed0OnL + 4 * channel));
    Wire.write(0);                              // ON_L
    Wire.write(0);                              // ON_H: pulse starts at 0
    Wire.write(static_cast<uint8_t>(off));      // OFF_L
    // us == 0: the full-OFF bit, no pulse at all, so a hobby servo goes limp
    Wire.write(static_cast<uint8_t>(us == 0 ? 0x10 : off >> 8)); // OFF_H
    Wire.endTransmission();
}

}  // namespace darwinbot_esp32
