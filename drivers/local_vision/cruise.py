"""Longitudinal control for the Westward simulator. Speeds inside the planner are m/s."""
from collections import deque
from math import isfinite, sqrt
from statistics import median

MPS_PER_MPH = 0.44704
DEFAULT_MAX_MPH = 30.


def stopping_speed(gap, lead_speed=0.):
    """Maximum ego speed with room for response delay, braking and standstill gap."""
    decel, reaction = 3.4, .55
    usable = max(0., gap - 2.7)
    return sqrt((decel*reaction)**2 + lead_speed**2 + 2*decel*usable) - decel*reaction


class VisualLead:
    """Estimate range rate from consecutive ground-contact measurements in the same lane."""
    def __init__(self):
        self.samples = deque(maxlen=6)

    def update(self, now, distance, ego_speed):
        samples = self.samples
        if samples and (now <= samples[-1][0] or now - samples[-1][0] > .65):
            samples.clear()
        if distance is not None:
            if samples:
                t, previous = samples[-1]
                # A large jump is a new object. Its velocity is initially unknown.
                if abs(distance - previous) > 2.0 + (ego_speed + 7.)*(now-t):
                    samples.clear()
            samples.append((now, distance))
        if not samples:
            return None, None
        t, last = samples[-1]
        # Span several decisions: a one-pixel change in the far field can mean metres.
        slopes = [(last-z)/(t-then) for then,z in samples if .35 <= t-then <= 1.05]
        rate = min(5., max(-ego_speed-3., median(slopes))) if slopes else -ego_speed
        # During a brief occlusion extrapolate only the closing motion.
        return max(0., last + min(0., rate)*(now-t)), max(0., ego_speed + rate)


def following_target(cruise, ego, lead, gap):
    # Range is front-bumper clearance. Use a time gap for a pacing vehicle
    # and an independent stopping envelope for a stationary or braking one.
    headway = 1.4 if cruise <= 30*MPS_PER_MPH else 1.6
    # Track an opening queue more closely at city speeds. The full braking
    # envelope below still applies at every speed. Restore nominal headway
    # continuously as the range starts closing or the leader slows.
    opening = min(1., max(0., 1. - (ego-lead)/1.5))
    moving = min(1., max(0., (lead-1.5)/3.))
    headway -= .2 * opening * moving
    usable = max(0., gap - 2.7 - 0.2 * max(0., ego - lead))
    # The output is a target speed. At equilibrium the gap is standstill
    # clearance plus headway times the lead speed. A stopped vehicle 15 m
    # away calls for a slowing approach, not an immediate stationary queue.
    # The previous high-speed gain reversed the response to lead motion:
    # a faster leader actually commanded a lower speed at the same distance.
    surplus = usable - headway*lead
    follow = lead + .55*surplus
    # Close surplus space in a moving queue with an acceleration-limited
    # approach. As the desired gap is reached, the extra term vanishes.
    # A stationary leader, a shrinking gap or an undersized headway never
    # gets a higher speed request. Keep the stopping envelope independent.
    if surplus > 0 and lead >= ego and lead > 1.5:
        follow += min(1.75, .35*surplus, .45*(lead-1.5), 1.5*(lead-ego))
    # Anticipate an opening gap without reducing braking distance or the
    # equilibrium headway. A stationary or slowing lead cannot get a boost.
    if lead > ego and gap > 3.4:
        follow += min(1.65, .45 * (lead - ego), .75 * (gap - 3.4))
    return min(cruise, max(0., follow), stopping_speed(gap, lead))


def following_speed_after_step(speed, gap, lead, dt):
    """Speed reachable now with room remaining if both vehicles brake."""
    # A falling cruise setpoint alone cannot track a hard stop accurately.
    # Reserve half a second and the static separation, including the ego
    # distance covered by this pedal command. Assume the leader can brake
    # more strongly than our normal service brake.
    decel = 3.8
    available = max(0., gap-2.7 + lead**2 / 12 - .5*speed*dt)
    buffer = decel * (.45 + dt/2)
    return max(0., sqrt(buffer**2 + 2*decel*available) - buffer)


def mph_setting(value):
    mph = float(value)
    if not isfinite(mph) or mph <= 0:
        raise ValueError("Cruise speed must be positive and finite")
    return mph
