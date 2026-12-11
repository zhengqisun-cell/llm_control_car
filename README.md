# llm_control_car

This repository contains a voice-driven LLM control pipeline for a simulated car, with optional visual grounding support via GroundingDINO.

## Project Structure

- `01_sim_control/`: MuJoCo simulation scene, car dynamics, control server, preset task definitions.
- `02_voice_llm_bridge/`: voice input, LLM intent routing, and command bridge to simulator.
- `GroundingDINO/`: local copy of GroundingDINO used for visual grounding/object detection.

## Quick Start

1. Start simulator control server:

```bash
python 01_sim_control/car_control.py
```

2. Start voice/LLM bridge:

```bash
export OPENAI_API_KEY="your-key-here"
python 02_voice_llm_bridge/voice_bridge.py
```

3. Speak or type commands (for example: `go to workspace`, `forward 0.5m`, `stop`).

## GroundingDINO Attribution and Citation

This project uses GroundingDINO code and model assets from the official IDEA Research repository:

- GroundingDINO repository: `https://github.com/IDEA-Research/GroundingDINO`
- GroundingDINO paper: `https://arxiv.org/abs/2303.05499`

If you use this project in academic work, please cite GroundingDINO:

```bibtex
@article{liu2023grounding,
  title={Grounding dino: Marrying dino with grounded pre-training for open-set object detection},
  author={Liu, Shilong and Zeng, Zhaoyang and Ren, Tianhe and Li, Feng and Zhang, Hao and Yang, Jie and Li, Chunyuan and Yang, Jianwei and Su, Hang and Zhu, Jun and others},
  journal={arXiv preprint arXiv:2303.05499},
  year={2023}
}
```

## License Notes

- This repository contains third-party components under their own licenses.
- GroundingDINO license text is available at: `GroundingDINO/LICENSE`.
