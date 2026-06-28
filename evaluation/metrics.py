from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import statistics


@dataclass
class EvaluationSummary:
    case_name: str
    scenario: str
    control_method: str
    cav_penetration: float
    lane_count: int
    fixed_gap_m: float | None
    seed: int
    total_reward: float
    control_active_ratio: float
    mean_coverage_ratio: float
    fallback_used_count: int
    mean_selected_cav_count: float
    mean_speed_limit_kmh: float
    mean_target_gap_m: float


def summarize_case(case, rewards, infos):
    if not infos:
        infos = [{}]

    def mean(key, default=0.0):
        values = [float(info.get(key, default)) for info in infos]
        return statistics.fmean(values) if values else default

    active_count = sum(1 for info in infos if info.get("control_active", False))
    return EvaluationSummary(
        case_name=case.name,
        scenario=case.scenario.name,
        control_method=case.control_method,
        cav_penetration=case.scenario.cav_penetration,
        lane_count=case.scenario.lane_count,
        fixed_gap_m=case.scenario.fixed_gap_m,
        seed=case.seed,
        total_reward=float(sum(rewards)),
        control_active_ratio=active_count / max(len(infos), 1),
        mean_coverage_ratio=mean("coverage_ratio"),
        fallback_used_count=sum(1 for info in infos if info.get("fallback_used", False)),
        mean_selected_cav_count=mean("selected_cav_count"),
        mean_speed_limit_kmh=mean("speed_limit_kmh"),
        mean_target_gap_m=mean("target_gap_m"),
    )


def append_summary_csv(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(summary)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
