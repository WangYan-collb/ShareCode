import numpy as np
import traci


class moving_bottleneck:
    """Select CAVs for proactive moving-bottleneck construction.

    The class keeps the original public fields used by the old environment:
    `cav_id`, `controlled_position`, `start_position`, `end_position`,
    `lane_number`, `controlled_edge`, and `Exclusionjudgment`.
    """

    def __init__(self):
        self.lane_number = 4
        self.start_position = 0.0
        self.end_position = 0.0
        self.controlled_edge = "E1"
        self.cav_id = []
        self.controlled_position = np.zeros(self.lane_number)
        self.controlled_laneid = np.full(self.lane_number, "", dtype="<U20")
        self.coverage_ratio = 0.0
        self.fallback_used = False

    def get_controlledarea_info(self):
        self.controlled_laneid = np.full(self.lane_number, "", dtype="<U20")
        for i in range(self.lane_number):
            self.controlled_laneid[i] = f"{self.controlled_edge}_{i}"

    def _candidate_cavs_by_lane(self):
        candidates = {}
        active_ids = set(traci.vehicle.getIDList())
        for lane_index, lane_id in enumerate(self.controlled_laneid):
            lane_candidates = []
            try:
                lane_vehicle_ids = traci.lane.getLastStepVehicleIDs(lane_id)
            except traci.TraCIException:
                candidates[lane_index] = lane_candidates
                continue

            for vehicle_id in lane_vehicle_ids:
                if vehicle_id not in active_ids or not vehicle_id.startswith("CAV."):
                    continue
                try:
                    position = traci.vehicle.getLanePosition(vehicle_id)
                    speed = traci.vehicle.getSpeed(vehicle_id)
                except traci.TraCIException:
                    continue
                if self.start_position <= position <= self.end_position:
                    lane_candidates.append((vehicle_id, position, speed))
            candidates[lane_index] = lane_candidates
        return candidates

    def _fallback_all_zone_cavs(self, candidates):
        all_cavs = []
        for lane_candidates in candidates.values():
            all_cavs.extend(lane_candidates)
        all_cavs.sort(key=lambda item: item[1])
        self.cav_id = [vehicle_id for vehicle_id, _, _ in all_cavs]
        self.controlled_position = np.zeros(self.lane_number)
        for idx, (_, position, _) in enumerate(all_cavs[: self.lane_number]):
            self.controlled_position[idx] = position
        self.fallback_used = True
        return self.cav_id

    def Exclusionjudgment(self, delt):
        """Select a feasible cross-lane CAV formation.

        `delt` is now the target longitudinal search gap in meters. It should
        come from a speed-aware headway formula rather than a fixed constant.
        """
        self.get_controlledarea_info()
        target_gap = max(float(delt), 1.0)
        candidates = self._candidate_cavs_by_lane()
        selected = []
        anchor = float(self.start_position)

        for lane_index in range(self.lane_number):
            lane_candidates = candidates.get(lane_index, [])
            if not lane_candidates:
                continue
            target_position = anchor + lane_index * target_gap
            vehicle_id, position, speed = min(
                lane_candidates,
                key=lambda item: (abs(item[1] - target_position), abs(item[2])),
            )
            selected.append((lane_index, vehicle_id, position))

        covered_lanes = {lane_index for lane_index, _, _ in selected}
        self.coverage_ratio = len(covered_lanes) / float(max(self.lane_number, 1))

        if self.coverage_ratio < 1.0:
            return self._fallback_all_zone_cavs(candidates)

        self.fallback_used = False
        self.cav_id = [vehicle_id for _, vehicle_id, _ in selected]
        self.controlled_position = np.zeros(self.lane_number)
        for lane_index, _, position in selected:
            self.controlled_position[lane_index] = position
        return self.cav_id

    def check_positions_conflict(self):
        non_zero_positions = [pos for pos in self.controlled_position if pos > 0]
        for i in range(len(non_zero_positions) - 1):
            if abs(non_zero_positions[i] - non_zero_positions[i + 1]) <= 5:
                return i + 1
        return -1
