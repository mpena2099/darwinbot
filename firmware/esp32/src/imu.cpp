#include "imu.h"

#include <Arduino.h>
#include <Wire.h>

#include <cmath>

namespace darwinbot_esp32 {
namespace {

constexpr uint8_t kPwrMgmt1 = 0x6B;
constexpr uint8_t kSampleRate = 0x19;
constexpr uint8_t kConfig = 0x1A;
constexpr uint8_t kGyroConfig = 0x1B;
constexpr uint8_t kAccelConfig = 0x1C;
constexpr uint8_t kAccelXoutH = 0x3B;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kAlpha = 0.98f;          // gyro share of the complementary filter
constexpr float kGyroToRad = kPi / (180.0f * 131.0f);   // +/-250 deg/s, 131 LSB/(deg/s)

}  // namespace

bool Imu::write_reg(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(kImuAddress);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

bool Imu::begin() {
    Wire.begin(kImuSdaPin, kImuSclPin);
    Wire.setClock(400000);
    if (!write_reg(kPwrMgmt1, 0x00)) return false;   // wake from sleep
    write_reg(kSampleRate, 4);                       // 200 Hz
    write_reg(kConfig, 0x03);                        // 44 Hz low-pass filter
    write_reg(kGyroConfig, 0x00);                    // +/-250 deg/s
    write_reg(kAccelConfig, 0x00);                   // +/-2 g
    present_ = true;
    last_ms_ = millis();
    return true;
}

bool Imu::read_raw(int16_t out[7]) {
    Wire.beginTransmission(kImuAddress);
    Wire.write(kAccelXoutH);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(static_cast<uint8_t>(kImuAddress), static_cast<uint8_t>(14)) != 14) {
        return false;
    }
    for (int i = 0; i < 7; ++i) {
        const uint8_t hi = static_cast<uint8_t>(Wire.read());
        const uint8_t lo = static_cast<uint8_t>(Wire.read());
        out[i] = static_cast<int16_t>((hi << 8) | lo);
    }
    return true;
}

void Imu::update() {
    if (!present_) return;
    int16_t raw[7];   // ax, ay, az, temperature, gx, gy, gz
    if (!read_raw(raw)) return;

    const uint32_t now = millis();
    float dt = (now - last_ms_) / 1000.0f;
    last_ms_ = now;
    if (dt <= 0.0f || dt > 0.1f) dt = 0.02f;   // first read, or a long pause

    const float ax = static_cast<float>(raw[0]);
    const float ay = static_cast<float>(raw[1]);
    const float az = static_cast<float>(raw[2]);
    const float acc_roll = std::atan2(ay, az);
    const float acc_pitch = std::atan2(-ax, std::sqrt(ay * ay + az * az));
    const float gyro_roll = static_cast<float>(raw[4]) * kGyroToRad;
    const float gyro_pitch = static_cast<float>(raw[5]) * kGyroToRad;

    roll_ = kAlpha * (roll_ + gyro_roll * dt) + (1.0f - kAlpha) * acc_roll;
    pitch_ = kAlpha * (pitch_ + gyro_pitch * dt) + (1.0f - kAlpha) * acc_pitch;
}

}  // namespace darwinbot_esp32
