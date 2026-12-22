# Formato do arquivo de controle

Arquivo JSON gerado por `experiments/export.py` e lido pelo firmware do
ESP32. Descreve um robô já evoluído: quais servos
existem e o controlador que cada um segue. O firmware não precisa saber nada
sobre evolução, morfologia ou MuJoCo.

Este é o formato 5, do controlador com dois harmônicos por junta, retorno de
carga (Tegotae), comando de direção, comando de velocidade e acoplamento de
fase entre juntas. Os formatos 2, 3 e 4 continuam sendo lidos, com os ganhos que
faltam (direção no 2, velocidade no 2 e no 3, acoplamento no 2, 3 e 4) iguais a
zero. O formato 1 (um seno por junta, em malha aberta) não é mais lido nem
gerado.

## Exemplo

```json
{
  "format": 5,
  "robot": "8servos-mid-trot",
  "fitness": 0.11,
  "control_hz": 50,
  "ramp_time": 0.5,
  "load_full_scale": 0.7,
  "servo_speed": 4.71,
  "wheel_speed": 4.71,
  "driver": "bus",
  "frequency": 1.31,
  "servos": [
    {"id": 1, "name": "s8_pitch", "mode": "position",
     "amp1": 0.11, "phase1": 2.38, "offset": -0.33,
     "amp2": 0.11, "phase2": 1.97, "sigma": 0.62,
     "steer_gain": 0.40, "steer_shift": 0.15,
     "speed_gain": 0.50, "speed_shift": 0.10,
     "couple_to": 3, "couple_k": 1.20, "couple_lag": 0.00,
     "sign": -1, "zero": 2048, "min": -1.3, "max": 1.3},
    {"id": 2, "name": "s4_roll", "mode": "position",
     "amp1": 0.20, "phase1": 5.71, "offset": 0.10,
     "amp2": 0.00, "phase2": 0.00, "sigma": -1.20,
     "steer_gain": -0.25, "steer_shift": -0.10,
     "speed_gain": 0.20, "speed_shift": -0.05,
     "couple_to": 0, "couple_k": 0.80, "couple_lag": -0.50,
     "sign": 1, "zero": 2048, "min": -0.9, "max": 0.9},
    {"id": 3, "name": "s9_wheel", "mode": "wheel",
     "speed": 4.0, "steer_gain": 0.0, "steer_shift": 2.5,
     "speed_gain": 0.0, "speed_shift": -1.5,
     "couple_to": -1, "couple_k": 0.0, "couple_lag": 0.0, "sign": 1}
  ]
}
```

## Campos

| Campo | Tipo | Significado |
|---|---|---|
| `format` | int | versão deste formato (5); o firmware também lê os formatos 2, 3 e 4, sem os ganhos e o acoplamento que faltam |
| `robot` | str | tipo do robô, igual a `replay.py --list` |
| `fitness` | float | só informativo |
| `control_hz` | int | frequência do laço de controle; a simulação usa a mesma (50) |
| `ramp_time` | float, s | tempo da rampa de partida, igual a `controller.RAMP_TIME` |
| `load_full_scale` | float | opcional, padrão `0.7`: fração do torque máximo do STS3215 que vale `N = 1`; é a `SERVO_TORQUE` da simulação (70% do torque de travamento) |
| `servo_speed` | float, rad/s | opcional, padrão `4.71`, deve ser positivo: velocidade sem carga do servo do kit (`hardware.SERVO.speed`); o firmware limita a amplitude (`(amp1 + 2 * amp2) * (omega + |sigma|) <= servo_speed`) |
| `wheel_speed` | float, rad/s | opcional, padrão `servo_speed`, deve ser positivo: velocidade máxima de uma roda (`controller.WHEEL_SPEED`, de `hardware.SERVO.wheel_speed`); o firmware corta a velocidade das rodas nela, sem mudar o limite das juntas. Arquivos antigos, sem o campo, usam `servo_speed` |
| `driver` | string, opcional | `"bus"` (padrão, ausente do arquivo): servos STS3215 no barramento half-duplex; `"pwm"`: servos PWM de hobby num PCA9685 por I2C, com `id` de 0 a 15 (canal), sem leitura de carga nem de tensão |
| `clip_mode` | string, opcional | só em arquivos antigos: o export omite o campo. `"command"` (corta `servo_speed` depois dos comandos de direção e velocidade) é o único aceito; `"headroom"` foi removido na v0.5.0 e o arquivo é recusado, então exporte o robô de novo |
| `frequency` | float, Hz | frequência natural global; `omega = 2π · frequency` |
| `servos` | lista | um item por servo, na ordem do layout (a ordem do modelo; `id` = posição + 1) |

Por servo:

| Campo | Modo | Significado |
|---|---|---|
| `id` | todos | ID do servo no barramento (1 a 253) ou, com `driver` = `pwm`, o canal do PCA9685 (0 a 15) |
| `name` | todos | `s<vaga>_<eixo>`: vaga do módulo na árvore do corpo e eixo (`pitch`, `yaw`, `roll` ou `wheel`), para montar e depurar |
| `mode` | todos | `position` (junta) ou `wheel` (rotação contínua) |
| `amp1`, `phase1` | position | amplitude base (rad) e fase (rad) do primeiro harmônico, antes da direção |
| `amp2`, `phase2` | position | amplitude base (rad) e fase (rad) do segundo harmônico, antes da direção |
| `offset` | position | posição central base, em rad, antes da direção |
| `sigma` | position | ganho do retorno de carga, em rad/s (com sinal); `0` desliga o retorno |
| `steer_gain` | position | ganho de amplitude: o fator `1 + c * steer_gain` é cortado em `[0, 2]` |
| `steer_shift` | position | deslocamento do offset central com o comando `c`, em rad |
| `speed_gain` | position | ganho de amplitude com o comando de velocidade: o fator `1 - d * speed_gain`, com `d = 1 - s`, é cortado em `[0, 2]` |
| `speed_shift` | position | deslocamento do offset central com o comando de velocidade, `d * speed_shift`, em rad |
| `couple_to` | todos | parceiro do acoplamento: índice do servo na ordem do layout, ou `-1` sem parceiro (rodas: sempre `-1`) |
| `couple_k` | todos | força do acoplamento de fase, em rad/s (`0` desliga; rodas: sempre `0`) |
| `couple_lag` | todos | defasagem do acoplamento, em rad (rodas: sempre `0`) |
| `min`, `max` | position | limites da junta em radianos; o firmware corta o alvo neles |
| `speed` | wheel | velocidade base em rad/s (positiva anda para a frente), antes da direção |
| `steer_shift` | wheel | mudança da velocidade com o comando `c`, em rad/s, cortada em `±wheel_speed` (`WHEEL_RANGE`) |
| `speed_shift` | wheel | mudança da velocidade com o comando de velocidade, `d * speed_shift`, em rad/s; a soma com `steer_shift` é cortada uma vez em `WHEEL_RANGE` |
| `sign` | todos | `1` ou `-1`: corrige o sentido de montagem do servo |
| `zero` | position | posição do servo (0 a 4095) que corresponde a 0 rad; vem da calibração |

## Comando de direção

O comando `c` vem de fora do arquivo, de um controle remoto ou de um sensor, e
fica em `[-1, 1]`: `0` segue reto, `-1` vira para um lado e `+1` para o outro.
O firmware expõe `set_command(c)`, que corta o valor em `[-1, 1]` e recalcula os
alvos quando o comando muda. O arquivo traz `amp1`, `amp2`, `offset` e `speed`
sem a direção aplicada, então o mesmo `control.json` serve para qualquer
comando. O `steer_gain` da roda não é usado.

## Comando de velocidade

O comando de velocidade `s` também vem de fora, de um controle remoto ou de um
`Twist` do ROS 2, e fica em `[0, 1]`: `1` é a marcha como evoluiu (o padrão, e
o que vale se ninguém chamar `set_speed`) e `0` é a mais lenta que o corpo
aprendeu. Com `d = 1 - s`, cada junta multiplica as duas amplitudes por
`1 - d * speed_gain` e desloca o offset em `d * speed_shift`, e cada roda soma
`d * speed_shift` à velocidade. A frequência é uma só para o corpo todo e não
muda. O firmware expõe `set_speed(s)`, que corta o valor em `[0, 1]` e
recalcula os alvos; direção e velocidade valem ao mesmo tempo. O `speed_gain`
da roda não é usado.

## Acoplamento de fase

Opcional, fora das duas fases do controlador Tegotae. Cada junta pode sentir o
movimento de outra junta: `couple_to` diz qual, pelo índice na ordem do layout
(0 é o primeiro servo do arquivo). `couple_k` (rad/s) é a força e `couple_lag`
(rad) a defasagem desejada. Duas juntas com o mesmo `couple_k` e `couple_lag`
zero puxam as fases uma para a outra até ficarem em fase; uma defasagem de
`pi` as mantém em oposição.

O mapa de parceiros vem da árvore do corpo: o parceiro de uma junta é a junta
ancestral mais próxima; uma junta sem ancestral junta é a raiz de um membro, e
as raízes formam um anel na ordem do layout (o parceiro de cada raiz é a raiz
anterior, e o da primeira é a última). Com menos de duas raízes a raiz fica sem
parceiro (`couple_to = -1`). Rodas nunca acoplam: gravam `couple_to = -1`,
`couple_k = 0` e `couple_lag = 0`. Nos formatos 2, 3 e 4 o acoplamento é
desligado (`couple_to = -1`, `couple_k = couple_lag = 0`).

## Regras do firmware

Cada servo de posição `i` tem uma fase `theta_i`, estado do firmware, que
começa em 0 na partida. A cada tick, de período `dt = 1 / control_hz`, com
`t` = tempo desde a partida, e `omega = 2π · frequency`:

```
c       = clamp(comando, -1, 1)                   # 0 reto, -1 e +1 nos extremos
s       = clamp(comando_velocidade, 0, 1)         # 1 = marcha evoluída
d       = 1 - s
ganho   = clamp(1 + c * steer_gain, 0, 2)         # position
        * clamp(1 - d * speed_gain, 0, 2)
N       = sign * (carga_lida / carga_máxima) / load_full_scale   # cortado em -1 e 1
repetir 5 vezes, com h = dt / 5:                   # mesmos 4 ms da simulação
    acopla = 0
    se couple_to >= 0:
        acopla += couple_k * sin(theta[couple_to] - theta - couple_lag)
    para j com couple_to[j] == i:
        acopla += couple_k[j] * sin(theta[j] - theta + couple_lag[j])
    dtheta = omega - sigma * N * cos(theta) + acopla   # Tegotae + acoplamento
    theta  = theta + h * dtheta
theta   = theta mod 2π                            # uma vez por tick, mantém a precisão do float

amp1    = amp1_base * ganho                       # position, antes do corte de velocidade
amp2    = amp2_base * ganho
offset  = offset_base + c * steer_shift + d * speed_shift
pico    = (amp1 + 2 * amp2) * (omega + |sigma|)         # a fase avança até omega + |sigma|
k       = min(1, servo_speed / pico)                   # corte pela velocidade do servo
amp1    = amp1 * k
amp2    = amp2 * k

ramp    = min(1, t / ramp_time)
alvo    = ramp * (offset + amp1 * sin(theta + phase1)
                         + amp2 * sin(2 * theta + phase2))
alvo    = clamp(alvo, min, max)
passos  = zero + sign * alvo * 4096 / (2π)

speed   = clamp(speed_base + c * steer_shift + d * speed_shift, -wheel_speed, wheel_speed)   # wheel
vel     = ramp * speed * sign                     # wheel
```

- `carga_lida / carga_máxima` é a carga do servo dividida pelo torque máximo.
  A simulação normaliza pela fração `load_full_scale` desse torque (0,7), então
  a leitura é dividida por ela: 70% do torque máximo vira `N = 1`. No STS3215 vem do
  registro de carga presente (0x3C e 0x3D, 0 a 1000 em décimos de por cento do
  torque máximo, com um bit de direção). Multiplicar por `sign` leva a leitura
  para o sentido do eixo da junta, que é o sentido usado na simulação. Se o
  sinal da leitura ficar trocado em relação ao eixo, inverta-o aqui, não em
  `sigma`.
- Com `sigma = 0` a fase avança a `omega` e o controlador volta a ser um CPG em
  malha aberta. Com `sigma` diferente de zero, uma perna que sustenta peso
  atrasa ou adianta a própria fase conforme a carga (Tegotae, Owaki et al.), e
  as pernas se coordenam sem acoplamento programado entre elas.
- O acoplamento é calculado com as fases do início do subpasso, como na
  simulação: cada termo usa `theta` antes da atualização. Com todos os
  `couple_k` iguais a zero nada muda em relação ao formato 4. O núcleo
  portátil em `firmware/core` lê `couple_to`, `couple_k` e `couple_lag` de
  cada servo e aplica a mesma conta a cada subpasso do tick.
- A fase é integrada em 5 subpassos de 4 ms por tick, como na simulação
  (passo de física de 4 ms, alvo recalculado a cada 20 ms). A carga `N` é lida
  uma vez por tick e usada nos 5 subpassos; na simulação ela é atualizada a
  cada 4 ms, diferença pequena porque a carga varia devagar.
- O arquivo traz as amplitudes e offsets decodificados, antes da direção, da
  velocidade e do corte de velocidade. O firmware aplica os ganhos e
  deslocamentos dos dois comandos e só então refaz o corte `(amp1 + 2 * amp2) * (omega + |sigma|) <= servo_speed` (padrão 4,71 rad/s), com as
  duas amplitudes reduzidas na mesma proporção quando passam disso.
- Nas rodas o `steer_shift` é uma mudança de velocidade em rad/s, cortada em
  `WHEEL_RANGE` (a velocidade máxima da roda, `wheel_speed`, com sinal). Rodas
  ignoram fase e carga: só `speed`, com a direção e a rampa.
- Com `driver` = `pwm` os `id` são canais 0 a 15 do PCA9685 e o firmware não lê
  carga nem tensão: a carga que chega ao núcleo é sempre 0 e armar só começa a
  enviar pulsos. Junta: 1500 us em 0 rad, 500 a 2500 us em ±90°, linear e
  cortado. Roda: 1500 us parada, 1000 a 2000 us de `-wheel_speed` a
  `+wheel_speed`. O barramento STS3215 (`driver` = `bus`) não muda.
- O `steer_gain` e o `speed_gain` da roda não são usados, mas os campos são
  gravados para o formato ser uniforme; arquivos do formato 2 são lidos com
  `steer_gain = steer_shift = 0` e os dos formatos 2 e 3 com
  `speed_gain = speed_shift = 0`.
- É a mesma conta de `controller.py` (`phase_rate`, `servo_targets`), com o
  mesmo `ramp_time` e o mesmo `control_hz` da simulação, para o robô real
  repetir o que foi evoluído.

## Calibração

`zero` e `sign` dependem de como cada servo foi montado e não saem da
simulação. O export grava `zero = 2048` e `sign` conforme o eixo da junta
(`-1` quando o módulo é espelhado) e o lado da roda; o modo de calibração do
firmware mede o `zero` real, na pose reta do robô, e atualiza o arquivo.

Um servo PWM (`"driver": "pwm"`) não informa a posição, então o `zero` dele é
ajustado à mão: `2048` corresponde a um pulso de 1500 µs, e cada grau vale 11,4
contagens (11,1 µs). O encaixe do braço do MG996R tem 25 dentes, um a cada
14,4°, e por isso a junta pode ficar até 7° fora da pose reta antes do ajuste.
