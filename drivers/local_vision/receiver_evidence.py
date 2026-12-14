"""Camera tracks registered to the receiving through lane during a low-speed return."""
import math
import numpy as np
def observe(h,packet):
    route=h.route;vis=packet["vision"];nav=packet["routeEstimate"];v=packet["vehicle"];sg=vis["signal"];theta=route.heading;co,si=math.cos(theta),math.sin(theta)
    zs=np.arange(-55.,37.,1.);ds=np.array([route.point(route.station+z)-[route.x,route.z]for z in zs]);forward=ds[:,0]*si+ds[:,1]*co;right=ds[:,0]*co-ds[:,1]*si
    if np.any(np.diff(forward)<=0):return
    rear=[];front=[];ambiguous=0
    for t in packet["surround"]["tracks"]:
        if t["kind"]not in ("car","truck","bus","pedestrian","bicycle","motorcycle")or t["ageS"]>.6:continue
        b=t.get("body") or {};x,z=b.get("center",[t["rightM"],t["forwardM"]]);axis=b.get("axisDeg")
        if not forward[0]<z<forward[-1]:continue
        cx=float(np.interp(z,forward,right));sl=float((np.interp(z+1,forward,right)-np.interp(z-1,forward,right))*.5)
        a=math.radians(axis or 0)-math.atan(sl);lat=.5*(abs(math.cos(a))*b.get("widthM",2)+abs(math.sin(a))*b.get("lengthM",4.7))
        lateral=abs(x-cx)/math.hypot(1,sl)
        if lateral>1.1+lat+.65:continue
        vel=t.get("relativeForwardMps");pace=max(0.,(vel or 0.)+v["wheelSpeedMps"]);length=.5*(abs(math.cos(a))*b.get("lengthM",4.7)+abs(math.sin(a))*b.get("widthM",2))
        gap=abs(z)-length-2.33
        if z<0:
            room=gap-2.7-.5*pace-pace*pace/7.6
            risk=gap+9-4*pace-2.7-.5*pace-max(0.,(pace**2-3.4**2)/7.6)
            rear.append((gap,pace,room,risk,len(t["views"]),t["ageS"],bool(b),lateral))
            ambiguous+=int(vel is None or axis is None or len(t["views"])<2)
        else:front.append(gap)
    rear.sort()
    a=rear[0] if rear else (55.,0.,50.,50.,0,1,False,0)
    return dict(signal=sg["aspect"],signalSource=sg["source"],line=sg.get("stopLineM",sg.get("mappedLineM")),laneCenter=float(np.interp(0.,forward,right)),speed=v["wheelSpeedMps"],rack=v["rackDeg"],gap=a[0],pace=a[1],rearRoom=min((t[2]for t in rear),default=50),fourSeconds=min((t[3]for t in rear),default=50),views=a[4],age=a[5],hasBody=bool(a[6]),lateral=a[7],rearCount=len(rear),uncertainCount=ambiguous,frontGap=min(front,default=36.),corner=bool(packet["surround"]["cornerHazard"]),occluded=bool(packet["surround"].get("occludedSides")),multiple=len(rear)>1)


FILE = "receiver-reserve.safetensors"
SCHEMA = "westward-receiver-rear-v1"


def load(path, parent):
    import hashlib
    from safetensors import safe_open
    if not path.exists():
        return
    with safe_open(path,framework="numpy") as f:
        if f.metadata() != dict(schema=SCHEMA,base=hashlib.sha256(parent.read_bytes()).hexdigest()):
            raise ValueError("Different parent for receiving lane estimate")
        cut=f.get_tensor("minimum")
    if cut.shape!=(1,) or not math.isfinite(cut[0]) or cut[0]<0:
        raise ValueError("Invalid receiving-lane threshold")
    return float(cut[0])


def reserve(history):
    # This model only judges the rear. It can neither certify the front
    # nor waive any of the trajectory planner's original entry checks.
    if len(history)!=6 or any(not r or r["rearCount"]<1 or r["age"]>.21 or abs(r["speed"])>.45
                              or not 2.5<abs(r["laneCenter"])<4.2 for r in history):
        return
    if sum(r["views"]>=2 and r["hasBody"] for r in history)<2:
        return
    return min(min(r["rearRoom"],r["fourSeconds"]) for r in history)


def terminal_limit(line, speed, dt, heading):
    """Maximum next speed with one metre beyond the rotated nose, latency and braking."""
    nose=abs(math.cos(heading))*2.33+abs(math.sin(heading))*.99
    room=line-nose-1.-.5*dt*max(0.,speed)
    margin=3.4*(.45+.5*dt)
    return max(0.,math.sqrt(max(0.,margin**2+2*3.4*room))-margin)
