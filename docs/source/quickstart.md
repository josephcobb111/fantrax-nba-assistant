# Quick Start

## Install

Create a virtual environment with Python 3.10+ and install from git:

```bash
pip install git+ssh://git@github.com/josephcobb111/fantrax-nba-assistant.git
```

Or install locally in editable mode:

```bash
pip install -e ".[dev]"
```

## Configure & Run

```bash
cp .env.example .env
cp config.example.yaml config.yaml
fantrax-nba doctor
fantrax-nba lineup-check --dry-run
```
