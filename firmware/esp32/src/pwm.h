// PCA9685 16-channel PWM driver for hobby servos (MG996R and the like) over
// I2C, and the mapping from the core's targets to pulse widths.
//
// Joints: 1500 us at 0 rad, +/-90 degrees at 500 and 2500 us, linear and
// clamped. Wheels (continuous rotation): 1500 us neutral and 1000..2000 us
// over -wheel_speed..+wheel_speed.
//
// Untested on hardware. Wire the board's SDA to GPIO 21 and SCL to GPIO 22,
// power the servos from a separate 6 V UBEC and join its ground to the ESP32's.
#pragma once

#include <cstdint>

namespace darwinbot_esp32 {

constexpr int kPwmSdaPin = 21;
constexpr int kPwmSclPin = 22;
constexpr uint8_t kPwmAddress = 0x40;

// Pulse width in microseconds for a joint target angle in radians.
uint16_t joint_pulse(float rad);

// Pulse width in microseconds for a wheel speed in rad/s; wheel_speed is the
// top speed the control file carries.
uint16_t wheel_pulse(float speed, float wheel_speed);

class Pwm {
public:
    // Starts I2C and the PCA9685 at 50 Hz. False if the board does not answer.
    bool begin();

    // True while the board answers and still has the settings of begin(). A
    // board that lost its supply comes back asleep, with every output off.
    bool healthy();

    // Duty for one channel (0 to 15), as a pulse width in microseconds.
    void set_pulse(uint8_t channel, uint16_t us);

private:
    bool write_reg(uint8_t reg, uint8_t value);
};

}  // namespace darwinbot_esp32
