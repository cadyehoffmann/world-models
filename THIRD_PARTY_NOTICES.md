# Third-Party Notices

## OpenAI Gym — CarRacing-v0

- **Original author:** Oleg Klimov
- **Copyright:** Copyright (c) 2016 OpenAI
- **License:** MIT
- **Source:** [Gym 0.9.4](https://pypi.org/project/gym/0.9.4/)
- **Repository:** [OpenAI Gym](https://github.com/openai/gym)
- **License text:** [GYM_LICENSE.md](licenses/GYM_LICENSE.md)

The following files contain adaptations or ports of the original CarRacing implementation:

- `src/carracing_v0/car_racing.py`
- `src/carracing_v0/car_dynamics.py`
- `demo/browser/src/physics/car-racing.js`
- `demo/browser/src/physics/car-dynamics.js`

Modifications include modern Python and Gymnasium compatibility, custom rendering, JavaScript physics integration, and browser-based simulation.

The retained license text is from the official Gym repository. The exact historical license file accompanying the Gym 0.9.4 distribution was not located.

## World Models

This project implements and extends the methodology introduced by David Ha and Jürgen Schmidhuber.

References:

- [World Models (2018)](https://arxiv.org/abs/1803.10122)
- [Recurrent World Models Facilitate Policy Evolution (2018)](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution)
- [Original implementation](https://github.com/hardmaru/WorldModelsExperiments)
- [Original interactive article](https://worldmodels.github.io/)

Our neural networks were implemented in PyTorch and independently trained on our collected CarRacing dataset.

## Dependencies

External software dependencies retain their respective licenses. Python and JavaScript dependencies are documented in `environment.yml`, `demo/browser/package.json`, and `demo/browser/package-lock.json`.

Additional research references and implementation details are provided in [PROJECT_NOTES.md](PROJECT_NOTES.md) and [references.bib](references.bib).

## Upstream Repository Versions

Repositories consulted during development:

- WorldModelsExperiments: `fd982b9691a941b52c6addbde29bc801ca6202c8`
- worldmodels.github.io: `351ca7e1bb6d2737db0571747830de76dd404be8`
- abhi183/world-model: `e8bb755da15b485180b18852025e03c98e624942`

The CarRacing source was obtained from the Gym 0.9.4
source distribution.
