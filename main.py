import json
import os
from game_engine import WerewolfGame
from llm_tasks import setup_openai


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, "config.json")
    output_dir = os.path.join(base_dir, "outputs")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    setup_openai(config.get("api_key"))

    os.makedirs(output_dir, exist_ok=True)
    run_id = 1
    while os.path.exists(os.path.join(output_dir, f"run_{run_id}_state.json")):
        run_id += 1

    game = WerewolfGame(config=config, output_dir=output_dir, run_id=run_id)
    game.run()


if __name__ == "__main__":
    main()