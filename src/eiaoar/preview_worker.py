"""Seeded preview generation isolated from diagnostic RNG state."""

import sys
from eiaoar.config import load_config
from eiaoar.runtime import seed_everything


def main():
    config = load_config(sys.argv[1])
    seed_everything(config.randomness["seed"], config.randomness["deterministic"])
    from eiaoar.data import save_previews
    save_previews(config, sys.argv[2])


if __name__ == "__main__":
    main()
