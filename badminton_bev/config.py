\
\
\
\


from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CourtBEVConfig:


    court_length_m: float = 13.40
    court_width_doubles_m: float = 6.10
    court_width_singles_m: float = 5.18


    bev_length_m: float = 16.00
    bev_width_m: float = 8.00


    bev_height_px: int = 160
    bev_width_px: int = 80


    meters_per_pixel: float = 0.10


    delta_t_sec: float = 0.10


    gaussian_sigma_px: float = 2.5


    pck_threshold_m: float = 0.50

    @property
    def margin_y_m(self) -> float:
        return (self.bev_length_m - self.court_length_m) / 2.0

    @property
    def margin_x_m(self) -> float:
        return (self.bev_width_m - self.court_width_doubles_m) / 2.0

    @property
    def net_y_m(self) -> float:

        return self.bev_length_m / 2.0

    @property
    def court_corners_m(self) -> Tuple[Tuple[float, float], ...]:
\
\
\
\
\
\
\

        x0 = self.margin_x_m
        x1 = self.margin_x_m + self.court_width_doubles_m
        y0 = self.margin_y_m
        y1 = self.margin_y_m + self.court_length_m
        return (
            (x0, y0),
            (x1, y0),
            (x1, y1),
            (x0, y1),
        )


DEFAULT_CONFIG = CourtBEVConfig()


VALID_ACTION_TAGS = ("normal", "jump", "occluded")
VALID_CERTAINTY_TAGS = ("certain", "uncertain")
VALID_SPLITS = ("train", "val", "test")


PLAYER_NEAR = "near"
PLAYER_FAR = "far"
PLAYER_CHANNELS = (PLAYER_NEAR, PLAYER_FAR)
