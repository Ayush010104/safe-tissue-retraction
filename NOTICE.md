# Third-party code

This project builds on, and `setup.sh` downloads, the following MIT-licensed work. It is not redistributed here.

- **tissue_retract**: Autonomous Soft Tissue Retraction Using Demonstration-Guided Reinforcement Learning
  (A. Singh, W. Shi, M. D. Wang, MICCAI 2023 AE-CAI workshop, arXiv:2309.00837).
  https://github.com/Amritpal-001/tissue_retract. MIT License, Copyright (c) 2023 Amritpal Singh.
- **SurRoL**: an open-source RL-centered surgical robot learning platform (J. Xu et al., IROS 2021),
  included in tissue_retract. MIT License, Copyright (c) 2021 Med-AIR@CUHK.

The task files in `surrol_ext/` subclass the tissue-retraction task of tissue_retract and are copied into its
SurRoL package by `setup.sh`.
