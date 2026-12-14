"""Check whether a slow return to the route lane can stop entirely upstream of an observed signal."""
import math


def available(speed,offset,line,intersection,light):
    if (not 0<=speed<=1.25 or line is None or light["aspect"]!="green" or light["observed"]!="green"
        or not light["associated"] or light["source"]!="visible housing" or light["committed"]):
        return False
    # The original spatial lane change finishes along this distance at the proposed walking pace.
    # Reserve the front bumper, a metre of localization margin and a complete response and stop at the speed cap.
    vmax=1.25;reach=max(7+vmax,4*abs(offset),vmax*math.sqrt(2*abs(offset)))
    bar=line if intersection is None else min(line,intersection["distanceM"])
    return reach+2.33+1.+.4*vmax+vmax*vmax/(2*3.4) < bar
