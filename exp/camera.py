from base import *
from scipy.spatial.transform import Rotation
import mujoco as mj
from concurrent.futures import ProcessPoolExecutor
def calibrate(v):
    eye,R=pose(*v)
    return eye,R@np.diag([1,-1,-1])
def render(m,d,r,view):
    p,R=pose(*view)
    m.cam_pos[0]=p;m.cam_quat[0]=np.roll(Rotation.from_matrix(R).as_quat(),1)
    mj.mj_forward(m,d)
    assert np.allclose(p,d.cam_xpos[0]) and np.allclose(R,d.cam_xmat[0].reshape(3,3))
    r.update_scene(d,camera='eye')
    rgb=r.render().copy()
    r.enable_depth_rendering();depth=r.render().astype('float16');r.disable_depth_rendering()
    assert np.isfinite(depth).all() and depth.min()>0
    return rgb,depth
def saveframes(path,frames):
    rgb,z=zip(*frames)
    np.savez_compressed(path,rgb=np.array(rgb),z=np.array(z))
    return hashlib.sha256(path.read_bytes()).hexdigest()
