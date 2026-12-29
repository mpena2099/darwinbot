# DarwinBot

**Evolving robots designed to be built.**

[![tests](https://github.com/mpena2099/darwinbot/actions/workflows/tests.yml/badge.svg)](https://github.com/mpena2099/darwinbot/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-online-2e7d32.svg)](https://mpena2099.github.io/darwinbot/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/sim-MuJoCo-0b6e99.svg)](https://mujoco.org)
[![Discussions](https://img.shields.io/badge/chat-Discussions-555.svg)](https://github.com/mpena2099/darwinbot/discussions)

Quality-diversity evolution of robot bodies and locomotion controllers, built
from real parts so the result can be printed and assembled.

![The four v0.4.0 robots, each on its own ground: a belly crawler on the flat, a crawler on steps, a wheel-leg roller on rubble and a trotter on rough ground](docs/img/gait.gif)

Every robot is a tree of real modules (Karl Sims and Revolve2 style) driven by
Feetech STS3215 servos, or by cheap MG996R ones with the
[MG996R kit](https://mpena2099.github.io/darwinbot/hardware-profiles/#the-mg996r-kit). Bodies are evolved with a MAP-Elites archive laid out by
behaviour and cost, while a central pattern generator with load feedback
(Tegotae) is tuned with CMA-ES for each candidate body. Any robot in the archive
can be exported as printable parts, a bill of materials and a control file for an
ESP32. The firmware core and the ESP32 layer exist, but neither has run on a
real robot yet.

> **Status:** the robots are evolved and validated in simulation only. No robot
> has been printed or assembled yet, the parts have never been fitted together,
> and the servo measures they are built around are placeholders until a real
> STS3215 is measured. Treat an export as a design to check, not a kit known to
> work. Building the first one is the next milestone
> ([roadmap](https://mpena2099.github.io/darwinbot/roadmap/)).

## Why evolve instead of design?

A designed robot is quicker to get, predictable and easy to understand, but it
stays close to shapes people already know. Evolution tunes the body and its
movement together, gives many different robots at once and can reach shapes
nobody would think of. The price is a lot of computing time, results that are
hard to explain, and a habit of exploiting flaws in the simulator.

For now, design wins: in our first small test, limited to 4 servos, a simple
hand-designed four-wheeled car beat the evolved robots. The goal is a robot that
nobody could have designed by hand, and that is still to be proven
([more on this](https://mpena2099.github.io/darwinbot/results/#designed-or-evolved)).

## What evolution came up with

| The four v0.4.0 robots | Printable parts of the trotter |
|---|---|
| ![The four v0.4.0 robots](docs/img/robots.png) | ![Printable parts of 12servos-low-trot-415](docs/img/parts.png) |
| Two crawlers (6 and 7 servos), a roller with wheels on legs and a trotter (12 servos each). All four cross rough ground, steps and rubble and turn both ways. | Every part fits a 220 mm print bed, and links pass a simple bending check at the servo's stall torque. |

Trained on four environments: flat floor, bumps, low steps and rubble
([all environments](https://mpena2099.github.io/darwinbot/environments/)).

### On a cheap kit: MG996R servos

![The four v0.5.0 robots on the MG996R kit: a roller with two wheels on legs on the flat, a four-legged walker on rough ground, a six-legged trotter on steps and another on rubble](docs/img/gait-mg996r.gif)

Four robots evolved for the MG996R, a hobby servo about 4 to 8 times cheaper
than the STS3215: one with two wheels and three that only have legs. It has
about a third of the torque and reports nothing back, so these robots are slower
than the ones above (6 to 8 cm/s) and need a 6 V supply of 10 to 16 A. All four
turn both ways. Given 40 s, the three legged ones climb steps and cross rubble;
the wheeled one stops at the first 3 cm step. This is simulation only: the kit's
measures come from the datasheet, so do not print one yet.
[Numbers and limits →](https://mpena2099.github.io/darwinbot/results/#the-mg996r-robots-v050)

[Full results →](https://mpena2099.github.io/darwinbot/results/) (numbers, the
archive map and training progress)

## Quick start

```bash
python -m venv venv && source venv/bin/activate && pip install -e ".[cad]"   # install (cad: STL parts)
python experiments/train.py                                           # evolve (flat ground)
python experiments/replay.py --list                                   # see the robot types, then:
python experiments/replay.py --type 8servos-mid-trot                  # watch one
python experiments/export.py --type 8servos-mid-trot                  # parts, BOM, control file
```

The v0.4.0 robots trained on the `steer` preset (`--preset steer`: four
environments, steering commands), as 21 islands over five days
([how to train a showcase](https://mpena2099.github.io/darwinbot/results/#showcase)).

To train for your own limits (no wheels, at most N servos, a number of legs,
a smaller printer) without writing the command by hand, fill in the
[command builder](https://mpena2099.github.io/darwinbot/command-builder/); the
options are described in
[Your robot](https://mpena2099.github.io/darwinbot/your-robot/). For other
servos, another battery or a different printer, copy the default
[hardware profile](https://mpena2099.github.io/darwinbot/hardware-profiles/)
and pass it with `--profile`. To start from a robot you drew yourself, write
it as YAML and seed an archive with `experiments/seed.py`
([Starting from your own design](https://mpena2099.github.io/darwinbot/own-design/)).

To watch the robots without training, download their snapshot from the
[v0.4.0 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.4.0):

```bash
curl -LO https://github.com/mpena2099/darwinbot/releases/download/v0.4.0/showcase.snap.pkl
python experiments/replay.py --snapshot showcase.snap.pkl --list
python experiments/replay.py --snapshot showcase.snap.pkl --type 12servos-low-trot-415 --speed 0.5
```

The release also carries the merged archive of the run (body model 28) and a
print package for each of the four robots: STL parts, bill of materials,
assembly guide and control file. The
[v0.5.0 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.5.0)
carries the same for the MG996R robots, with print packages corrected in the
[v0.5.1 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.5.1). Older robots are in the
[showcase-2](https://github.com/mpena2099/darwinbot/releases/tag/showcase-2) and
[showcase-3](https://github.com/mpena2099/darwinbot/releases/tag/showcase-3)
releases; `experiments/migrate_archive.py` brings their archives up to the
current code.
Every release and unreleased change is listed in the [changelog](CHANGELOG.md).

## Documentation

Full documentation: <https://mpena2099.github.io/darwinbot/>. To preview it
locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

- [Gallery](docs/site/index.html): interactive map of the archive and a 3D replay of each robot
- Beginner guide to evolutionary algorithms: [English](docs/evolution-guide.md) · [Português](docs/guia-evolucao.md)
- [Control file format](docs/formato-controle.md) and [hardware data](docs/hardware-dados.md) (Portuguese)
- [Related work](https://mpena2099.github.io/darwinbot/related-work/): where DarwinBot sits among other evolvable-robot projects
- [Contributing](CONTRIBUTING.md)

## Resumo em português

Quem está começando com algoritmos evolutivos pode ler antes o
[guia em português](docs/guia-evolucao.md).

O DarwinBot inventa robôs e ensina cada um a andar, numa simulação física
(MuJoCo). A evolução decide o corpo, uma árvore de módulos: quantas pernas, de que
tamanho (medidas contínuas, em milímetros), em que direção cada junta gira, onde
cada peça se prende no tronco, e se a perna termina numa roda. Há também módulos
passivos sem servo: cauda com contrapeso, patim, espeto e roda
livre. Só entram corpos que a impressora e o servo aguentam: peças de até
220 mm, links que não dobram sob o torque do servo e tronco cortado em placas
emendadas. Para cada
corpo, um otimizador (CMA-ES) procura o ritmo de movimento das juntas, com dois
harmônicos e um retorno da carga dos servos, que leva o robô mais longe. Em vez de
um único vencedor, o programa guarda o melhor robô de cada comportamento (MAP-Elites
por tempo de contato com o chão, altura do tronco, número de servos, número de
pernas e custo de transporte), formando um
catálogo de soluções diferentes. Os robôs são montados com peças reais (servos
STS3215, peças impressas em 3D, ESP32 e bateria LiPo), treinados com física
propositalmente variada para resistir às diferenças entre simulação e mundo real,
e qualquer um deles pode ser exportado como peças STL, lista de materiais, guia de
montagem e arquivo de controle. O núcleo do firmware e a camada do ESP32 já existem, mas ainda não rodaram num robô de verdade. Por enquanto, projetar
ainda ganha de evoluir: no primeiro teste pequeno, com até 4 servos, um carrinho simples de
quatro rodas, projetado, andou melhor que os robôs evoluídos. A meta é um robô que
ninguém conseguiria projetar, e isso ainda está por provar. Quem quiser limitar o corpo (sem rodas, poucos
servos, impressora menor) monta o comando de treino no
[montador de comandos](https://mpena2099.github.io/darwinbot/command-builder/). Código e documentação técnica em inglês; os dados
de hardware em `docs/` estão em português.

## License

MIT, see [LICENSE](LICENSE). To cite this project, use the "Cite this
repository" button on GitHub (`CITATION.cff`).
