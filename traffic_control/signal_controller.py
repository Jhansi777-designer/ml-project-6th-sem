# traffic_control/signal_controller.py
import time
from dataclasses import dataclass

@dataclass
class Phase:
    lane: int
    state: str   # "GREEN", "YELLOW"
    remaining_s: float

class SignalController:
    def __init__(self, num_lanes=4, base_green=10.0, yellow=3.0, scale=1.5):
        self.num_lanes = num_lanes
        self.base_green = base_green  # base green time
        self.yellow = yellow          # fixed yellow time
        self.scale = scale            # extra seconds per vehicle
        self.state = "GREEN"
        self.current_lane = None
        self.priority_order = []
        self.index_in_order = 0
        self.end_time = 0

    def update(self, counts, emergencies):
        now = time.time()

        # 1. Emergency vehicle priority
        for lane, has_em in emergencies.items():
            if has_em:
                self.current_lane = lane
                self.state = "GREEN"
                self.end_time = now + self.base_green
                return Phase(lane, "GREEN", self.end_time - now)

        # 2. If no priority order → sort lanes by vehicle count
        if not self.priority_order:
            self.priority_order = sorted(counts.keys(), key=lambda l: counts[l], reverse=True)
            self.index_in_order = 0
            self.current_lane = self.priority_order[0]
            green_time = self.base_green + self.scale * counts[self.current_lane]
            self.state = "GREEN"
            self.end_time = now + green_time

        # 3. If still within current phase → continue
        if now < self.end_time:
            return Phase(self.current_lane, self.state, self.end_time - now)

        # 4. If GREEN expired → switch to YELLOW
        if self.state == "GREEN":
            self.state = "YELLOW"
            self.end_time = now + self.yellow
            return Phase(self.current_lane, "YELLOW", self.end_time - now)

        # 5. If YELLOW expired → move to next lane in priority order
        if self.state == "YELLOW":
            self.index_in_order += 1
            if self.index_in_order < len(self.priority_order):
                self.current_lane = self.priority_order[self.index_in_order]
                green_time = self.base_green + self.scale * counts[self.current_lane]
                self.state = "GREEN"
                self.end_time = now + green_time
            else:
                # reset for next full cycle
                self.priority_order = []
                self.current_lane = None
                self.state = "GREEN"
                self.end_time = now + self.base_green

        return Phase(self.current_lane, self.state, self.end_time - now)
