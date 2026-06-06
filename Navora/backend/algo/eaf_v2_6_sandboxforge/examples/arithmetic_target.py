from eaf import EngineConfig, optimize


def main() -> None:
    target = 42

    def score(x: int) -> float:
        return -abs(target - x)

    operators = {
        "inc": lambda x: x + 1,
        "dec": lambda x: x - 1,
        "dbl": lambda x: x * 2,
        "plus_five": lambda x: x + 5,
        "half_floor": lambda x: x // 2,
    }

    cfg = EngineConfig(max_depth=6, beam_width=8, seq_depth=2, seq_lookahead_width=5, target_score=0)
    result = optimize(initial=1, operators=operators, score=score, config=cfg)
    print("champion:", result.champion)
    print("score:", result.champion_score)
    print("path:", result.path)
    print("evaluations:", result.report.evaluations)


if __name__ == "__main__":
    main()
