// MPU-6050 inertial sensor on the I2C bus (address 0x68), with a
// complementary filter that gives the torso roll and pitch in radians.
//
// The controller does not use these angles yet: they only reach the telemetry.
// Untested on hardware. SDA is GPIO 21 and SCL GPIO 22, the same bus as the
// PCA9685; when the chip does not answer at boot the firmware logs it once and
// carries on with roll and pitch at 0.
#pragma once

#include <cstdint>

namespace darwinbot_esp32 {

constexpr int kImuSdaPin = 21;
constexpr int kImuSclPin = 22;
constexpr uint8_t kImuAddress = 0x68;

class Imu {
public:
    // Wakes the chip and sets its ranges. False if it does not answer.
    bool begin();

    bool present() const { return present_; }

    // Reads acceleration and rotation and updates roll() and pitch(). Does
    // nothing while the chip is absent.
    void update();

    float roll() const { return roll_; }     // rad
    float pitch() const { return pitch_; }   // rad

private:
    bool write_reg(uint8_t reg, uint8_t value);
    bool read_raw(int16_t out[7]);
    bool present_ = false;
    float roll_ = 0.0f;
    float pitch_ = 0.0f;
    uint32_t last_ms_ = 0;
};

}  // namespace darwinbot_esp32
