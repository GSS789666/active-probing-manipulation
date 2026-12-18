"""Two finger contact, transport and fixture intervention."""
from pathlib import Path
import numpy as np,math,json,hashlib,sys,time
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
FR=ROOT/'frames'
SIZE=256
FOV=43.
def vec(v):return ' '.join(f'{x:.8f}' for x in v)
def pose(deg,z):
    t=np.deg2rad(deg)
    pos=np.array([.88*np.sin(t),-.88*np.cos(t),z])
    right=np.array([np.cos(t),np.sin(t),0])
    back=pos-[0,0,.053];back/=np.linalg.norm(back)
    return pos,np.vstack([right,np.cross(back,right),back]).T
def xml(g,k):
    lift=g['task']=='pick';x=g['x'];h=g['tops'][k];mu=g['mu']
    base='.080 .033 .016' if lift else '.030 .045 .036'
    half=.016 if lift else .036
    shape=g['kind'];rad=g['rad']
    fixed=lug=''
    if lift:
        lug=f'<geom name="lug" type="box" size="{vec([rad,.015,(h-.032)/2])}" pos="{vec([x,g["dy"],h/2])}" mass=".022" rgba=".045 .32 .82 1"/>'
    else:
        size=[rad,h/2] if shape=='cylinder' else [rad,rad,h/2]
        fixed=f'<geom name="fixture" type="{shape}" size="{vec(size)}" pos="{vec([x,g["dy"],h/2])}" rgba=".8 .36 .12 1"/>'
    screens=''
    for j in range(2):
        p=pose(*g['views'][j])[0]*.68+[0,0,.016]
        screens+=f'<body name="blind{j}" mocap="true" pos="{vec(p)}"><geom type="box" size="{vec([.32*g["half"][j],.0004,.054])}" rgba=".53 .58 .62 1" contype="0" conaffinity="0"/></body>'
    axis='0 1 0' if lift else '1 0 0'
    width='.018 .006 .035' if lift else '.006 .021 .035'
    fingers=''.join(f'<body name="f{j}"><joint name="finger{j}" type="slide" axis="{axis}" damping="1"/><geom name="pad{j}" type="box" size="{width}" mass=".075" rgba=".12 .36 .39 1"/></body>' for j in [0,1])
    actuators=''.join(f'<position joint="finger{j}" kp="1600" kv="16" forcerange="-12 12"/>' for j in [0,1])
    return f"""<mujoco model="dual inspection">
<option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10" iterations="40"/>
<visual><global offwidth="512" offheight="512"/><quality offsamples="2"/><map znear=".01" zfar="6"/><headlight ambient=".45 .45 .45" diffuse=".47 .47 .47" specular=".06 .06 .06"/></visual>
<default><geom friction="{mu} .003 .0001" solref=".006 1" solimp=".95 .99 .001" condim="4"/></default>
<worldbody><light pos="0 -.6 1.7" dir="0 .3 -1" diffuse=".35 .35 .35" castshadow="false"/>
<camera name="eye" pos="0 -1 .5" fovy="{FOV}"/>
<geom type="box" name="bench" size=".48 .32 .03" pos="0 0 -.03" rgba=".62 .69 .71 1"/>
<geom type="box" size="1 .02 .8" pos="0 .75 .1" rgba=".45 .54 .6 1"/>
{screens}{fixed}
<body name="part" pos="0 0 {half+.0001}"><freejoint/>
<geom type="box" name="base" size="{base}" mass="{g['mass']}" rgba=".045 .32 .82 1"/>{lug}</body>
<body name="carriage" pos="{x if lift else 0} 0 .081"><joint name="raise" type="slide" axis="0 0 1" damping="2"/>
<joint name="yaw" type="hinge" axis="0 0 1" damping=".12"/><geom name="bar" type="box" size=".10 .085 .009" pos="0 0 .045" mass=".25" rgba=".14 .24 .31 1" contype="0" conaffinity="0"/>
{fingers}</body></worldbody>
<actuator><position joint="raise" kp="4200" kv="75" forcerange="-60 60"/><position joint="yaw" kp="100" kv="1.25" forcerange="-6 6"/>{actuators}</actuator>
</mujoco>"""
def targets(task,t):
    def ease(z):
        u=min(1.,max(0.,z));return u*u*(3-2*u)
    # Descend, close with bounded forces, lift, hold.
    z=.105*(1-ease(t/.32))+.130*ease((t-.75)/.48)+.001
    w=.088-(.088-(.014 if task=='pick' else .029))*ease((t-.36)/.3)
    return [z,-w,w]
