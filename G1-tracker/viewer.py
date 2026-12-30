"""Synchronized 3D comparison. Display geometry never enters the simulation."""
from functools import lru_cache
from pathlib import Path
import time
from xml.etree.ElementTree import SubElement, tostring
import zipfile

import glfw
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import demo

BLUE = "#6ad5f2"
WHITE = "#f3f6fb"
QUIET = "#a4b7cd"
GREEN = "#79e4b1"
ORANGE = "#ff957b"
INK = "#101824"


def add_visuals(x, bodies):
    world = x.find("worldbody")
    for geom in world.iter("geom"):
        geom.set("group", "3")
    floor = world.find("geom")
    floor.attrib.pop("rgba")
    floor.attrib.update(group="0", material="floor", size="0 0 .05")
    a = SubElement(x, "asset")
    fog = ".068 .094 .13"
    SubElement(a, "texture", type="skybox", builtin="flat", rgb1=fog, rgb2=fog, width="128", height="128")
    SubElement(a, "texture", type="2d", name="grid", builtin="checker", mark="edge",
               markrgb=".16 .21 .28", rgb1=".09 .13 .18", rgb2=".10 .14 .19", width="256", height="256")
    SubElement(a, "material", name="floor", texture="grid", texuniform="true", texrepeat="1.5 1.5",
               specular="0", reflectance="0")
    SubElement(a, "material", name="shell", rgba=".72 .77 .84 1", specular=".4", shininess=".26")
    SubElement(a, "material", name="trim", rgba=".085 .11 .15 1", specular=".48", shininess=".18")
    with zipfile.ZipFile(Path(__file__).resolve().parent / "assets" / "G1-meshes.zip") as archive:
        meshes = {file: archive.read(file) for _, file, _, _ in PARTS}
    for body, file, dark, offset in PARTS:
        name = Path(file).stem
        SubElement(a, "mesh", name=name, file=file)
        SubElement(bodies[body], "geom", type="mesh", mesh=name, pos=offset, group="2",
                   material="trim" if dark else "shell", density="0", contype="0", conaffinity="0")
    SubElement(x,"statistic",extent="3.5",center="0 0 .7")
    vis = SubElement(x, "visual")
    SubElement(vis, "global", fovy="34", offwidth="1600", offheight="1000")
    SubElement(vis, "quality", shadowsize="3072", offsamples="4")
    SubElement(vis, "headlight", ambient=".36 .38 .40", diffuse=".46 .48 .52", specular=".12 .13 .16")
    SubElement(vis, "map", fogstart=".9", fogend="3.4", zfar="80", znear=".01", shadowscale=".90", shadowclip="1.25")
    SubElement(vis, "rgba", fog=fog+" 1", haze=fog+" 1")
    for direction, color, shade in [(".55 .43 -1", ".54 .53 .51", "true"),
                                    ("-.64 -.55 -1", ".32 .39 .51", "false"),
                                    ("-1 -.6 -.25", ".18 .23 .30", "false")]:
        SubElement(world, "light", type="directional", pos="0 -3 6", mode="trackcom", dir=direction,
                   diffuse=color, specular=".24 .28 .31", castshadow=shade)
    m = mj.MjModel.from_xml_string(tostring(x, encoding="unicode"), assets=meshes)
    k = m.texture("grid").id
    start = int(m.tex_adr[k])
    pixels = m.tex_data[start:start+256*256*3].reshape(256,256,3)
    y, x = np.indices((256,256))
    pixels[:] = [24, 33, 46]
    pixels[(y%64==0)|(x%64==0)] = [35, 47, 62]
    pixels[(y==0)|(x==0)] = [51, 64, 83]
    return m


@lru_cache(None)
def font(size, strong=False):
    for path in (["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if strong else
                 ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"]):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def camera_track(m, d, ref, actual, angle):
    # Keep one camera for both views, including the same scale and XY origin.
    center = (ref[:,:2] + actual[:,:2]) / 2
    weights = np.exp(-.5*(np.arange(-24,25)/9)**2)
    pad = np.pad(center, ((24,24),(0,0)), mode="edge")
    center = np.stack([np.convolve(v, weights/weights.sum(), "valid") for v in pad.T], axis=1)
    rotation = demo.rotation(ref[0,3:7])
    az = np.degrees(np.arctan2(rotation[1,0], rotation[0,0])) + angle
    points = []
    for seq in (ref, actual):
        for i in range(0, len(seq), max(1, len(seq)//400)):
            d.qpos[:] = seq[i]
            mj.mj_kinematics(m,d)
            xyz = d.xpos[1:].copy()
            xyz[:,:2] -= center[i]
            head = xyz[15] + d.xmat[16].reshape(3,3)[:,2]*.445
            hands = xyz[[22,29]] + d.xmat[[23,30]].reshape(2,3,3)[:,:,0]*.165
            points.append(np.vstack([xyz, head, hands]))
    p = np.vstack(points)
    floor = max(-.15, min(.0, p[:,2].min()-.05))
    top = max(1.27, p[:,2].max()+.055)
    mid = (top+floor)*.5
    return np.column_stack([center, np.full(len(center),mid)]), az, p-[0,0,mid]


class Player:
    def __init__(self, window, ref, actual, title, total, reason, reward=None, angle=138):
        self.window = window
        self.ref, self.actual = ref, actual
        self.title, self.total, self.reason = title, int(total), int(reason)
        self.reward = reward
        self.last = len(actual)-1
        if not (len(ref) == len(actual) and 1 <= self.last <= self.total):
            raise ValueError("Invalid synchronized poses")
        self.m = demo.model(visual=True)
        self.d = mj.MjData(self.m)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.scene = mj.MjvScene(self.m, maxgeom=256)
        self.ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
        self.track, self.home, self.bounds = camera_track(self.m, self.d, ref, actual, angle)
        self.az, self.el, self.zoom = self.home, -10., 1.
        self.speed, self.frame, self.playing = 1., 0., True
        self.drag = None
        self.distance_key = None
        self.joint = np.sqrt(np.mean((ref[:,7:]-actual[:,7:])**2, axis=1))
        self.base = 100*np.linalg.norm(ref[:,:3]-actual[:,:3], axis=1)
        self.exit = False

    def distance(self, ratio):
        key = (ratio,self.az,self.el)
        if self.distance_key != key:
            self.distance_key = key
            a, e = np.radians([self.az,self.el])
            sa, ca, se, ce = np.sin(a), np.cos(a), np.sin(e), np.cos(e)
            x,y,z = np.array([[sa,-ca,0],[-ca*se,-sa*se,ce],[ca*ce,sa*ce,se]]) @ self.bounds.T
            size = np.maximum((np.abs(x)+.14)/ratio, np.abs(y)+.115)
            self.dist = max(2.4, np.max(size/np.tan(np.radians(17))-z))
        return self.dist*self.zoom

    def bar(self, width, height, y, i, header, film):
        im = Image.new("RGB", (width,height), INK)
        draw = ImageDraw.Draw(im)
        scale = width/1440
        def label(x,y,text,size=22,color=WHITE,strong=False,anchor="lm"):
            draw.text((round(x*scale),round(y*scale)), text, fill=color,
                      font=font(max(10,round(size*scale)), strong), anchor=anchor)
        if header:
            label(34,31,"G1",32,WHITE,True)
            label(99,33,"/   "+self.title,24,QUIET)
            if self.reward is not None:
                label(1125,32,f"Reward   {self.reward:.4f}",22,WHITE,True,"rm")
            outcome = ["Completed", "Height limit", "Tilt limit", "Height + tilt"][self.reason]
            label(1404,32,outcome,23,ORANGE if self.reason else GREEN,True,"rm")
            draw.line((0,int(62*scale),width,int(62*scale)), fill="#28384c", width=1)
            for x,key,details,color in [(35,"GT","Reference motion",BLUE),(755,"POLICY","Simulated G1",WHITE)]:
                label(x,91,key,24,color,True)
                label(x+(57 if key=="GT" else 112),91,details,22,QUIET)
            draw.line((width//2,int(62*scale),width//2,height),fill="#31435a",width=2)
        else:
            end = round((width-1)*i/self.total)
            draw.rectangle((0,0,width,round(4*scale)), fill="#3a475a")
            draw.rectangle((0,0,end,round(4*scale)), fill=ORANGE if self.reason and i==self.last else BLUE)
            label(34,40,f"{i*.02:05.2f} s",26,WHITE,True)
            label(164,41,f"Step  {i} / {self.total}",21,QUIET)
            label(620,41,f"Pelvis offset   {self.base[i]:.1f} cm",22,WHITE,False,"mm")
            label(1040,41,f"Joint RMS   {self.joint[i]:.3f} rad",22,WHITE,False,"mm")
            label(1404,40,"50 Hz" if film else f"{self.speed:g}x   {'Playing' if self.playing else 'Paused'}",21,QUIET,False,"rm")
            if not film:
                label(34,84,"Space  pause    /    Arrows  step    /    Drag  orbit    /    Scroll  zoom    /    S  speed    /    R  restart    /    Esc  quit",19,QUIET)
        pixels = np.ascontiguousarray(np.asarray(im)[::-1])
        mj.mjr_drawPixels(pixels.ravel(),None,mj.MjrRect(0,y,width,height),self.ctx)

    def draw(self, i, width, height, film=False):
        header, footer = round(width*117/1440), round(width*(77 if film else 116)/1440)
        h, w = height-header-footer, width//2
        if h < 50 or w < 50:
            return
        self.cam.lookat[:] = self.track[i]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = self.az, self.el, self.distance(w/h)
        for side, pose in enumerate((self.ref[i], self.actual[i])):
            m, d = self.m, self.d
            m.mat_rgba[m.material("shell").id,:3] = [.30,.63,.78] if side==0 else [.74,.77,.83]
            m.mat_rgba[m.material("trim").id,:3] = [.055,.18,.24] if side==0 else [.115,.135,.17]
            d.qpos[:] = pose
            mj.mj_forward(m,d)
            mj.mjv_updateScene(m,d,self.opt,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
            self.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            mj.mjr_render(mj.MjrRect(side*w,footer,w+(width%2)*side,h),self.scene,self.ctx)
        mj.mjr_rectangle(mj.MjrRect(w-1,footer,2,h),.19,.26,.35,1.)
        self.bar(width,header,height-header,i,True,film)
        self.bar(width,footer,0,i,False,film)

    def key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key == glfw.KEY_ESCAPE:
            self.exit = True
        elif key in (glfw.KEY_LEFT,glfw.KEY_RIGHT):
            self.playing = False
            self.frame = float(np.clip(int(self.frame)+(1 if key==glfw.KEY_RIGHT else -1),0,self.last))
        elif action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                self.playing = not self.playing
            elif key == glfw.KEY_R:
                self.frame, self.playing = 0., True
            elif key == glfw.KEY_S:
                self.speed = {1.:.5, .5:.25, .25:2., 2.:1.}[self.speed]
            elif key == glfw.KEY_HOME:
                self.az, self.el, self.zoom = self.home, -10., 1.

    def mouse(self, window, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.RELEASE:
            self.drag = None
            return
        x,y = glfw.get_cursor_pos(window)
        w,h = glfw.get_window_size(window)
        mode = "seek" if y > h-w*123/1440 else "orbit"
        self.drag = (x,y,mode)
        self.move(window,x,y)

    def move(self, window, x, y):
        if self.drag is None:
            return
        a,b,mode = self.drag
        if mode=="seek":
            self.frame = float(np.clip(round(x/max(1,glfw.get_window_size(window)[0])*self.total),0,self.last))
            self.playing = False
        else:
            self.az -= (x-a)*.35
            self.el = float(np.clip(self.el+(y-b)*.25,-82,30))
        self.drag = (x,y,mode)

    def scroll(self, window, x, y):
        self.zoom = float(np.clip(self.zoom*np.exp(-.09*y),.4,3))

    def play(self):
        w = self.window
        glfw.set_key_callback(w,self.key)
        glfw.set_mouse_button_callback(w,self.mouse)
        glfw.set_cursor_pos_callback(w,self.move)
        glfw.set_scroll_callback(w,self.scroll)
        glfw.swap_interval(1)
        last_time = time.perf_counter()
        while not self.exit and not glfw.window_should_close(w):
            now = time.perf_counter()
            if self.playing:
                self.frame += min(.12,now-last_time)*50*self.speed
                if self.frame >= self.last+36:
                    self.frame = 0.
            last_time = now
            self.draw(min(self.last,int(self.frame)),*glfw.get_framebuffer_size(w))
            glfw.swap_buffers(w)
            if self.playing:
                glfw.poll_events()
            else:
                glfw.wait_events_timeout(.1)
            self.frame = min(self.frame, self.last) if not self.playing else self.frame

    def frames(self, width=1440, height=960):
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        if self.ctx.currentBuffer != mj.mjtFramebuffer.mjFB_OFFSCREEN:
            raise RuntimeError("Could not create the offscreen framebuffer")
        buffer = np.empty((height,width,3),dtype=np.uint8)
        try:
            for i in range(1,self.last+1):
                self.draw(i,width,height,True)
                mj.mjr_readPixels(buffer,None,mj.MjrRect(0,0,width,height),self.ctx)
                yield np.ascontiguousarray(buffer[::-1])
        finally:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW,self.ctx)

    def close(self):
        self.ctx.free()


def show(ref, actual, title, total, reason, reward=None, video=None, view=True, angle=138):
    if not glfw.init():
        raise RuntimeError("This viewer needs an OpenGL desktop")
    glfw.window_hint(glfw.VISIBLE, int(view))
    glfw.window_hint(glfw.SAMPLES, 4)
    w = glfw.create_window(1200,830,"G1   /   Reference and policy",None,None)
    if not w:
        glfw.terminate()
        raise RuntimeError("Could not open the G1 viewer")
    player = None
    try:
        glfw.make_context_current(w)
        glfw.set_window_size_limits(w,840,600,glfw.DONT_CARE,glfw.DONT_CARE)
        player = Player(w,ref,actual,title,total,reason,reward,angle)
        if video:
            import imageio_ffmpeg as ff
            if Path(video).suffix.lower()!=".mp4" or Path(video).exists():
                raise ValueError("Choose a new .mp4 file name")
            writer = ff.write_frames(str(video),(1440,960),fps=50,codec="libx264",
                                     quality=9,output_params=["-movflags","+faststart","-threads","3"])
            writer.send(None)
            try:
                for frame in player.frames():
                    writer.send(frame)
            finally:
                writer.close()
            if ff.count_frames_and_secs(str(video))[0] != player.last:
                raise RuntimeError("Incomplete video export")
            print("Wrote", video)
        if view:
            player.play()
    finally:
        if player:
            player.close()
        glfw.destroy_window(w)
        glfw.terminate()




PARTS = (
    (1, 'pelvis.STL', 1, '0 0 0'),
    (1, 'pelvis_contour_link.STL', 0, '0 0 0'),
    (2, 'left_hip_pitch_link.STL', 1, '0 0 0'),
    (3, 'left_hip_roll_link.STL', 0, '0 0 0'),
    (4, 'left_hip_yaw_link.STL', 0, '0 0 0'),
    (5, 'left_knee_link.STL', 0, '0 0 0'),
    (6, 'left_ankle_pitch_link.STL', 0, '0 0 0'),
    (7, 'left_ankle_roll_link.STL', 1, '0 0 0'),
    (8, 'right_hip_pitch_link.STL', 1, '0 0 0'),
    (9, 'right_hip_roll_link.STL', 0, '0 0 0'),
    (10, 'right_hip_yaw_link.STL', 0, '0 0 0'),
    (11, 'right_knee_link.STL', 0, '0 0 0'),
    (12, 'right_ankle_pitch_link.STL', 0, '0 0 0'),
    (13, 'right_ankle_roll_link.STL', 1, '0 0 0'),
    (14, 'waist_yaw_link_rev_1_0.STL', 0, '0 0 0'),
    (15, 'waist_roll_link_rev_1_0.STL', 0, '0 0 0'),
    (16, 'torso_link_rev_1_0.STL', 0, '0 0 0'),
    (16, 'logo_link.STL', 1, '0.0039635 0 -0.044'),
    (16, 'head_link.STL', 1, '0.0039635 0 -0.044'),
    (17, 'left_shoulder_pitch_link.STL', 0, '0 0 0'),
    (18, 'left_shoulder_roll_link.STL', 0, '0 0 0'),
    (19, 'left_shoulder_yaw_link.STL', 0, '0 0 0'),
    (20, 'left_elbow_link.STL', 0, '0 0 0'),
    (21, 'left_wrist_roll_link.STL', 0, '0 0 0'),
    (22, 'left_wrist_pitch_link.STL', 0, '0 0 0'),
    (23, 'left_wrist_yaw_link.STL', 0, '0 0 0'),
    (23, 'left_rubber_hand.STL', 1, '0.0415 0.003 0'),
    (24, 'right_shoulder_pitch_link.STL', 0, '0 0 0'),
    (25, 'right_shoulder_roll_link.STL', 0, '0 0 0'),
    (26, 'right_shoulder_yaw_link.STL', 0, '0 0 0'),
    (27, 'right_elbow_link.STL', 0, '0 0 0'),
    (28, 'right_wrist_roll_link.STL', 0, '0 0 0'),
    (29, 'right_wrist_pitch_link.STL', 0, '0 0 0'),
    (30, 'right_wrist_yaw_link.STL', 0, '0 0 0'),
    (30, 'right_rubber_hand.STL', 1, '0.0415 -0.003 0'),
)
