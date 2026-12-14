"""Propagate candidate steering and speed through an identified vehicle response. No world inputs."""
import math
from .trajectory_tracking import requested_rack, RACK_RATE_DEG_S, STEERING_RATIO


def advance(pose,preview,start_speed,end_speed,seconds,coeff):
    x,z,h,rack,yaw,side=pose
    cf,cr,front_limit,rear_limit,lf,lr,moment,lower,width=coeff
    n=max(1,round(60*seconds));dt=seconds/n;request=requested_rack(preview,start_speed,x,z,h)
    for j in range(n):
        v=start_speed+(end_speed-start_speed)*(j+1)/n
        rack+=max(-RACK_RATE_DEG_S*dt,min(RACK_RATE_DEG_S*dt,request-rack))
        delta=math.radians(rack/STEERING_RATIO);rolling=v*math.tan(delta)/2.8
        blend=max(0.,min(1.,(v-lower)/width))
        if blend:
            vf=max(.7,v)
            f=front_limit*math.tanh(cf*(delta-math.atan2(side+lf*yaw,vf))/front_limit)*math.cos(delta)
            r=rear_limit*math.tanh(-cr*math.atan2(side-lr*yaw,vf)/rear_limit)
            delta_y=moment*(lf*f-lr*r)
            delta_u=f+r-v*yaw
            yaw=(1-blend)*rolling+blend*(yaw+dt*delta_y);side=(1-blend)*1.38*rolling+blend*(side+dt*delta_u)
        else:yaw,side=rolling,1.38*rolling
        a=h+yaw*dt/2
        x+=(math.sin(a)*v+math.cos(a)*side)*dt;z+=(math.cos(a)*v-math.sin(a)*side)*dt;h+=yaw*dt
    return x,z,h,rack,yaw,side
