import argparse
import math
import time
import numpy as np

# 1. Configuration and cues ---------------------------------------------------
COLS, ROWS = 92, 82                 # nominal, for a cell twice as tall as wide
W, H, SS = 240., 426., 2
FPS, DURATION = 30, 447 / 30
OFFER, BOW, CLASP, LOW, RISE = .63, 1.32, 1.97, 2.32, 3.22
ROCK, STEP1, STEP2, ARCH = 3.80, 4.52, 6.36, 7.20
TURN1, PEAK, LAND1 = 7.32, 8.10, 8.66
TURN2, DIP, LAND2, HOLD = 9.08, 9.27, 10.47, 10.78
LIFT, RIGHT, RETURN, LAST, END = 11.57, 12.58, 13.55, 14.42, DURATION
FOCUS_BLUR = 1.48  # standard deviation in the shot's 240 x 426 coordinates
FADE_IN, FADE_OUT = .16, END - .21
SEED = 251224
np.random.seed(SEED)
RAMP = " .,:i!;+ox%*#MW@"
EXTRA = "'|/\\^"
TAU = math.tau
F = np.float32


# Fireworks. Times mark the opening of each flower above the skyline.
# Positions use the same world coordinates in both camera framings.
GOLD = (1.,.57,.115)
ROSE = (1.,.105,.30)
ICE = (.21,.70,1.)
MINT = (.12,1.,.67)
VIOLET = (.66,.27,1.)
# time, x, y, spread, outer and inner colors, style
SKY_SHOW = (
    (.44,  175,112,46,GOLD,ROSE,"bloom"),
    (1.22,-114, 85,66,ROSE,GOLD,"willow"),
    (2.11, 345, 94,54,ICE,GOLD,"ring"),
    (2.83, 161,129,38,VIOLET,ICE,"ring"),
    (3.68, -48,105,54,GOLD,MINT,"bloom"),
    (4.13, 409, 78,59,ROSE,GOLD,"bloom"),
    (4.94, 194,118,48,MINT,GOLD,"willow"),
    (5.82,-170, 90,62,ICE,VIOLET,"ring"),
    (6.56, 298, 94,53,GOLD,ROSE,"willow"),
    (TURN1+.12,172,113,49,ROSE,GOLD,"bloom"),
    (7.79, -83, 83,69,GOLD,ROSE,"willow"),
    (8.23, 407, 80,56,VIOLET,ICE,"ring"),
    (TURN2+.14,160,140,40,ICE,MINT,"ring"),
    (9.67,-182, 99,47,MINT,GOLD,"bloom"),
    (10.53,335, 81,66,ROSE,GOLD,"willow"),
    (11.12,188,114,47,GOLD,ICE,"willow"),
    (11.81,-72,105,56,VIOLET,ROSE,"ring"),
    (12.58,430, 86,51,ICE,ROSE,"bloom"),
    (13.05,-169,78,59,GOLD,ROSE,"willow"),
    (13.38,291, 87,57,MINT,GOLD,"bloom"),
    (13.72,171,117,47,ROSE,GOLD,"willow"),
    (14.02,-43, 82,43,ICE,GOLD,"bloom"),
)

# 2. Coordinates -------------------------------------------------------------
class Grid:
    """World distances are cell widths. Landmarks use the shot's ruler."""
    def __init__(self, cw, ch, extra=0):
        self.aspect = ch / cw
        self.pad = extra
        self.cols = COLS+2*extra
        self.rows = round(COLS * H / W / self.aspect)
        self.scale = COLS / W
        u = (np.arange(self.cols * SS, dtype=F) + .5) / SS - extra
        v = (np.arange(self.rows * SS, dtype=F) + .5) * self.aspect / SS
        self.wx, self.wy = np.meshgrid(u, v)
        # Same uniform conversion on both axes, including radii and velocities.
        self.x, self.y = self.wx / self.scale, self.wy / self.scale
        self.sx, self.sy = self.scale * SS, self.scale * SS / self.aspect
        self.shape = (*self.x.shape, 3)
        self.dither = 2*noise(self.wx[::SS,::SS]*7,self.wy[::SS,::SS]*5)-1

    def rect(self, x0, y0, x1, y1):
        return (slice(max(0, int(y0*self.sy)), max(0, int(y1*self.sy)+1)),
                slice(max(0, int(x0*self.sx)+self.pad*SS), max(0, int(x1*self.sx)+self.pad*SS+1)))


# 3. Procedural geometry, lighting and textures -------------------------------
def sat(x):
    return np.clip(x, 0., 1.)


def mix(a, b, k):
    a, b = np.asarray(a, dtype=F), np.asarray(b, dtype=F)
    return a + (b-a) * np.asarray(k, dtype=F)[..., None]


def noise(x, y):
    """Smooth value noise with a deterministic lattice hash."""
    i, j = np.floor(x), np.floor(y)
    u, v = x-i, y-j
    u, v = u*u*(3-2*u), v*v*(3-2*v)

    def corner(a, b):
        h = np.sin(a*12.9898 + b*78.233)*4375.35
        return h-np.floor(h)

    return ((1-v)*((1-u)*corner(i,j) + u*corner(i+1,j)) +
            v*((1-u)*corner(i,j+1) + u*corner(i+1,j+1)))


def light(nx, ny):
    nz = np.sqrt(np.maximum(0, 1 - nx*nx - ny*ny))
    return sat(.37*nx - .77*ny + .52*nz)


class Paint:
    """Draw directly into local views of a floating-point RGB buffer."""
    def __init__(self, g, rgb):
        self.g, self.rgb = g, rgb

    def local(self, x0, y0, x1, y1):
        s = self.g.rect(x0, y0, x1, y1)
        return self.rgb[s], self.g.x[s], self.g.y[s]

    def oval(self, x, y, rx, ry, color, alpha=1., tilt=0., shade=False):
        w = rx+abs(tilt)*ry
        im, xx, yy = self.local(x-w, y-ry, x+w, y+ry)
        nx, ny = (xx-x-tilt*(yy-y))/rx, (yy-y)/ry
        m = nx*nx + ny*ny <= 1
        if shade:
            color = mix(np.array(color)*.36, color, light(nx[m], ny[m]))
        im[m] = color if alpha == 1 else mix(im[m], color, alpha)

    def line(self, a, b, r, color, end=None):
        """Tapered capsule between a and b."""
        x,y = a
        dx,dy = b[0]-x, b[1]-y
        w = r if end is None else max(r,end)
        im,xx,yy = self.local(min(x,b[0])-w, min(y,b[1])-w,
                               max(x,b[0])+w, max(y,b[1])+w)
        u,v = xx-x, yy-y
        p = sat((u*dx+v*dy)/max(.001, dx*dx+dy*dy))
        d = r if end is None else r+(end-r)*p
        im[(u-p*dx)**2 + (v-p*dy)**2 <= d*d] = color

    def poly(self, pts, color):
        xs, ys = zip(*pts)
        im, x, y = self.local(min(xs),min(ys),max(xs),max(ys))
        m = np.zeros(x.shape, bool)
        a,b = pts[-1]
        for c,d in pts:
            if d != b:
                m ^= ((y>b) != (y>d)) & (x < a+(y-b)*(c-a)/(d-b))
            a,b = c,d
        im[m] = color

    def glow(self, x, y, rx, ry, color):
        im, xx, yy = self.local(x-2*rx, y-2*ry, x+2*rx, y+2*ry)
        k = np.exp(-((xx-x)/rx)**2-((yy-y)/ry)**2)
        im += k[...,None]*np.asarray(color,F)

    def star(self, x, y, r, color, n=5):
        im, xx, yy = self.local(x-r,y-r,x+r,y+r)
        a = np.arctan2(xx-x, y-yy)
        d = np.hypot(xx-x,yy-y)
        angle = abs((a+math.pi/n) % (TAU/n) - math.pi/n)
        edge = r/(np.cos(angle)+(2.8 if n==5 else 5)*np.sin(angle))
        im[d < edge] = color


def skyline(p):
    """Two rows of buildings in perspective, all the way across the street."""
    rng = np.random.default_rng(SEED+32)
    # The farther skyline is mostly in shadow, with a few illuminated floors.
    for a in range(-620,850,22):
        roof = rng.uniform(209,259) - min(55,abs(a-120)*.12)
        w = rng.uniform(17,34)
        p.poly([(a,roof),(a+w,roof),(a+w,300),(a,300)],(11,19,39))
        p.line((a,roof),(a+w,roof),.9,(34,54,85))
        if rng.random()<.26:
            p.line((a+8,roof),(a+8,roof-19),.9,(39,52,75))
            p.oval(a+8,roof-19,1.7,1.7,(156,38,29))
        for yy in np.arange(roof+6,260,9):
            for xx in np.arange(a+4,a+w-2,6):
                if rng.random()<.31:
                    p.line((xx,yy),(xx,yy+2),1.2,(76,86,112))
    for sign in (-1,1):
        # The projection uses the same vanishing point as the parked cars.
        rng = np.random.default_rng(SEED+sign*18)
        d = 0
        while d<735:
            z = min(1,d/310)
            w = round(rng.uniform(14,20)+z*rng.uniform(26,60))
            height = int(rng.integers(2,6))
            floors = height if d>90 else 2
            if 178<d<232 and sign>0:
                floors = max(6,floors)
            step = 9+z*14
            bottom = 298+z*9
            top = bottom-(floors+1)*step-6
            x0,x1 = 120+sign*d,120+sign*(d+w)
            pitch = min(13,w*.21)
            gable = d>105 and rng.random()<.48
            hue = rng.uniform(.68,1.24)

            def pt(u,v):
                return x0+sign*w*u, top+v-(1-u)*(-pitch*.52)

            def band(u0,v0,u1,v1,color):
                p.poly([pt(u0,v0),pt(u1,v0),pt(u1,v1),pt(u0,v1)],color)

            # Cool brick face, receding cornice, chimneys and snow on the roof.
            band(0,0,1,bottom-top+5,np.array([14,24,46])*hue)
            band(.02,0,.12,bottom-top,(7,11,25))
            band(.94,0,1,bottom-top,(26,39,66))
            if d>95:
                band(.73,-step*.70,.85,0,(23,32,54))
                p.line(pt(.72,-step*.7),pt(.86,-step*.7),1.2,(94,128,162))
            if gable:
                peak = pt(.5,-w*.39)
                p.poly([pt(0,0),peak,pt(1,0)],(24,33,55))
                p.line(pt(-.03,1),peak,1.8,(85,110,145))
                p.line(peak,pt(1.03,1),1.5,(52,78,121))
                p.oval(*pt(.5,-w*.13),2.2,2.8,(184,107,49),shade=True)
            else:
                band(.02,-3,.98,1,(38,55,87))
                p.line(pt(0,-3),pt(1,-3),1.5,(94,125,167))
            p.line(pt(.01,2),pt(.99,2),1,(41,57,85))
            cols = max(2,int(w/(6+8*z)))
            for row in range(floors):
                for col in range(cols):
                    u = .12+.80*(col+.5)/cols
                    half = .205/cols
                    v = 6+row*step
                    band(u-half-.02,v-1,u+half+.02,v+.61*step,(3,7,17))
                    if rng.random()<.46:
                        glow = rng.choice([.38,.59,.83,1.12])
                        color = np.array((215,127,51) if rng.random()>.18
                                         else (74,127,180))*glow
                        band(u-half,v,u+half,v+.48*step,color)
                        if z>.48:
                            p.line(pt(u,v),pt(u,v+.53*step),.6,(29,23,35))
                            p.glow(*pt(u,v+.2*step),6,8,color*.11)
                    else:
                        band(u-half,v,u+half,v+.48*step,(24,35,59))
                    if z>.33:
                        p.line(pt(u-half-.02,v+.6*step),pt(u+half+.02,v+.6*step),
                               .8,(49,67,91))
            base = floors*step+5
            band(.08,base,.94,base+step,(7,12,25))
            if d>90:
                for col in range(cols):
                    u = .08+col*.86/cols
                    band(u+.018,base+.12*step,u+.76/cols,base+.87*step,
                         np.array([205,109,42])*rng.uniform(.32,.82))
                band(.03,base-4,1,base+1,(55,25,37) if gable else (13,45,60))
                p.line(pt(.03,base-4),pt(1,base-4),1.5,(142,172,204))
            d += w


def street_details(p):
    """Light pools, curbside lamps and low banks of fresh snow."""
    x,y = p.g.x,p.g.y
    dist = abs(x-120)
    # Long blue shadows and snow gathered at the foot of the shop fronts.
    bank = 315+5*np.sin(x/33)+noise(x/12,y/13)*5
    edge = sat((dist-132)/35)
    shadow = sat((y-300)/14)*sat((bank+16-y)/18)*edge
    p.rgb *= (1-.40*shadow)[...,None]
    rim = np.exp(-((bank-y)/3)**2)*edge
    p.rgb += rim[...,None]*[26.,37.,56.]
    for sign in (-1,1):
        for i,d in enumerate([165,291,457,655]):
            a = 120+sign*(d+(12 if sign<0 else -4))
            b = 309+min(d*.12,84)
            size = 1+min(i,2)*.28
            h = b-size*(102+4*i)
            steel = (19,28,48)
            p.oval(a,b+3,31*size,4*size,(3,6,17),.76,tilt=3*sign)
            p.glow(a,b+7,45*size,12*size,(21,17,13))
            p.glow(a+sign*13,b+22,15,28,(14,10,6))
            p.line((a,b),(a,h),2.4*size,steel,1.6*size)
            p.line((a-1.5*size,b),(a-1.5*size,h),.84*size,(67,85,115))
            p.line((a,b),(a,b-12*size),4.2*size,steel)
            p.oval(a,b,9*size,2.2*size,(84,104,143))
            for q in (-1,1):
                p.line((a,h+2*size),(a+q*6*size,h-12*size),1.4*size,steel)
            p.poly([(a-9*size,h-12*size),(a,h-20*size),(a+9*size,h-12*size)],steel)
            p.line((a-8*size,h-13*size),(a,h-20*size),1.1*size,(124,149,175))
            p.line((a,h-10*size),(a,h-3*size),3.5*size,(401,256,111))
            p.glow(a,h-7*size,10*size,13*size,(128,67,18))
            p.glow(a,h-7*size,28*size,30*size,(35,21,8))


def city(p, rng):
    x,y = p.g.x,p.g.y
    cloud = .55*noise(x/65,y/26) + .3*noise(x/22,y/10) + .15*noise(x/8,y/5)
    haze = sat(y/299)**1.8
    sky = mix((1,2,7),(6,16,40),haze)
    sky = mix(sky,(34,50,87),sat((y-178)/116)**2)
    sky += ((cloud-.38)*(4+12*haze) + 2*np.sin(y/17+x/34))[...,None]*[.75,.88,1.]
    p.rgb[:] = sky
    # Moon, limb shading and lunar maria.
    mx,my,r = 57,59,25
    p.glow(mx,my,58,61,(6,16,36))
    p.glow(mx,my,31,31,(29,47,69))
    u,v = (x-mx)/r,(y-my)/r
    maria = sat((noise(x/9,y/8)*.6+noise(x/4,y/5)*.4-.47)*3)
    m = u*u+v*v < 1
    p.rgb[m] = mix((90,135,198),(270,303,331),
                   (.58+.41*light(u,v)-.80*maria)[m])
    for cx,cy,cr in [(47,49,6),(55,55,3),(65,70,4),(42,65,4),(61,43,2)]:
        p.oval(cx,cy,cr,cr,(129,188,229),.32)
    stars = np.random.default_rng(SEED+89)
    for _ in range(360):
        a,b = stars.uniform(-600,840),stars.uniform(4,215)
        if math.hypot(a-mx,b-my)>30:
            p.oval(a,b,1,1.3,(125,182,239))
    for a,b in [(19,94),(94,33),(156,106),(216,77),(35,17),(135,155)]:
        p.star(a,b,6,(223,248,300),4)
        p.glow(a,b,5,5,(46,68,100))
    open_sky = p.rgb.copy()
    for level in (0,1):
        h = 253 + level*12 + 8*np.sin(x/29+level) + 10*noise(x/25,level*1.)
        p.rgb[y>h] = ((18,29,58),(13,20,43))[level]
    skyline(p)
    for a,b in [(10,232),(106,228),(139,248),(181,241),(210,224),(237,218)]:
        p.line((a,b),(a,303),1,(70,82,117))
        p.glow(a,b,15,16,(56,37,24))
        p.oval(a,b,2.8,3,(350,230,120))
    # Tire tracks and broken warm reflections towards the lens.
    z = sat((y-298)/128)
    grain = noise(x/4,y/2)-.5
    refl = np.exp(-((x-126+grain*22)/(14+z*48))**2)
    path = mix((35,57,90),(8,18,38),np.sqrt(z))
    path += (refl*(1-.5*z))[...,None]*[46.,39.,39.]
    path += (grain*(10+z*18))[...,None]
    for a in (-1,1):
        dx = abs(x-120-a*(11+112*z))
        path[dx<2+z*3] *= .80
        path[abs(dx-10*z)<1+z] *= .86
    p.rgb[y>298] = path[y>298]
    for _ in range(280):
        a,b = rng.uniform(-480,720),rng.uniform(369,427)
        p.oval(a,b,rng.uniform(2,7),rng.uniform(.8,2.5),(9,19,43),.42,tilt=-1)
    return np.all(open_sky==p.rgb,axis=2)


def car(p, edge, base, scale, facing, dark=False):
    """The nose faces into the lane. Cars shrink to the vanishing point."""
    def pt(u,v):
        return edge+facing*u*scale, base+v*scale

    def poly(points,c):
        p.poly([pt(*q) for q in points],c)

    def stripe(a,b,r,c):
        p.line(pt(*a),pt(*b),r*scale,c)

    ice, glass, ink = (210,236,255),(24,42,74),(9,16,37)
    paint = (34,53,87) if dark else (145,173,215)
    p.oval(*pt(-34,0),41*scale,6*scale,(39,53,92),.72)
    for u in (-57,-16):
        p.oval(*pt(u,-11),9*scale,14*scale,ink)
        p.oval(*pt(u,-10),5*scale,8*scale,(70,90,126))
        p.oval(*pt(u,-10),3*scale,5*scale,glass)
    poly([(-76,-11),(-76,-56),(-68,-71),(-30,-71),(-15,-48),
          (-2,-43),(0,-17),(-8,-11)],paint)
    poly([(-70,-49),(-66,-67),(-53,-67),(-53,-48)],glass)
    poly([(-49,-48),(-49,-67),(-32,-67),(-20,-49)],glass)
    stripe((-75,-72),(-31,-72),3.3,ice)
    stripe((-29,-70),(-16,-48),2.1,ice)
    stripe((-17,-46),(-2,-44),3.2,ice)
    stripe((-46,-63),(-35,-64),1.1,(110,147,191))
    stripe((-38,-44),(-39,-16),.9,glass)
    stripe((-73,-17),(-28,-16),2.1,(79,109,169))
    stripe((-29,-17),(-25,-27),2.5,ice)
    stripe((-25,-27),(-14,-29),2.2,ice)
    stripe((-12,-38),(-5,-37),2.8,(360,255,151))
    stripe((-3,-32),(-3,-24),2.2,ink)
    stripe((-12,-19),(-2,-19),2,glass)
    p.glow(*pt(-8,-38),8*scale,6*scale,(150,79,29))
    stripe((-72,-39),(-68,-38),2.8,(255,48,46))


def christmas(p, rng):
    """Scalloped tiers of spruce with snow shelves and strings of lights."""
    x,y = p.g.x,p.g.y
    cx, top = 54,124
    p.line((cx,270),(cx,309),6,(57,38,46))
    p.glow(cx,230,62,100,(18,24,42))
    bulbs = []
    palette = [(540,68,38),(525,324,60),(33,390,338),(511,108,165),(475,346,134)]
    q = noise(x/4,(y-x*.33)/8)
    for j in reversed(range(7)):
        width = 16+j*6.1
        apex = top+j*18
        height = 40+j*2.4
        u = (x-cx)/width
        v = (y-apex)/height
        tips = .08*np.sin(x*.83+j)+.042*np.sin(x*2.17-y*.3)
        hem = .97-.21*u*u + tips
        mask = (abs(u)<v*1.3+.09*tips) & (v<hem)
        b = sat(.18+.39*q+.23*u+.20*np.cos(x*.67-y*.16)-v*.24)
        p.rgb[mask] = mix((4,26,46),(11,138,102),b[mask])
        cap = mask & (v>hem-.10-.04*q) & (q>.27)
        p.rgb[cap] = mix((17,53,79),(124,185,212),q[cap])
        for k in range(5+j):
            f = (k/(4+j)-.5)*1.55
            bx = cx+width*f
            by = apex+height*(.81-.22*f*f)+rng.uniform(-2,2)
            bulbs.append((bx,by,palette[(k+2*j)%len(palette)],rng.uniform(0,TAU)))
        for f in [-.46,.32]:
            bx = cx+width*f+rng.uniform(-3,3)
            by = apex+height*.6
            p.oval(bx,by,3.5,3.9,(255,47,60) if f<0 else (255,185,41),shade=True)
    p.glow(cx,top-6,20,21,(52,32,9))
    p.star(cx,top-6,18,(356,241,44))
    p.star(cx,top-6,6,(455,389,152))
    for bx,by,c,_ in bulbs:
        p.glow(bx,by,5,5,np.array(c)*.21)
    return np.array([(a,b,*c,k) for a,b,c,k in bulbs],dtype=F).T


def streetlamp(p):
    steel,white = (32,51,82),(95,131,182)
    p.line((118,355),(123,-8),3.4,steel,2.3)
    p.line((120,353),(125,-8),1.2,(57,81,117))
    p.line((118,350),(119,257),6.6,(30,26,39))
    p.line((122,350),(123,256),1.9,(102,73,48))
    p.line((113,255),(124,255),2.7,white)
    p.line((112,355),(125,355),3,white)
    p.line((123,41),(168,21),2.5,steel)
    p.line((168,21),(195,21),2.5,steel)
    p.line((124,39),(168,19),1.1,white)
    p.line((168,19),(195,19),1,white)
    p.line((125,56),(160,25),1.1,(93,125,176))
    p.oval(193,24,14,5,steel)
    p.oval(193,28,10,3,(615,492,259))
    x,y = p.g.x,p.g.y
    beam = sat(1-abs(x-193)/(9+.45*abs(y-27))) * (y>28) * sat(1-(y-28)/250)
    p.rgb += beam[...,None]*[40.,31.,17.]
    p.glow(193,29,44,53,(29,24,19))
    p.glow(193,29,19,19,(115,82,39))
    p.star(193,29,20,(476,432,238),4)


# 4. Time-only choreography ---------------------------------------------------
def smooth(u):
    u = max(0., min(1., u))
    return u*u*(3-2*u)


def ease(a,b,t):
    return smooth((t-a)/(b-a))


def back(u):
    x = max(0., min(1., u))-1
    return 1+2.70158*x**3+1.70158*x*x


def bounce(t, start):
    u = max(0., t-start)
    return 4*math.exp(-8*u)*math.sin(23*u)


# Hand-set landmarks. Each row gives time, then for each dancer the center
# of the head, hips and two soles (x,y), followed by the common hand point.
# Interpolating the soles independently keeps planted feet fixed.
KEYS = np.array([
# t       boy                                 girl                            hands
(0,      101,258, 91,331, 82,417, 98,410,   174,248,184,322,191,417,180,410, 145,326),
(OFFER,   94,258, 85,331, 81,417, 93,410,   174,248,184,322,191,417,180,410, 146,318),
(1.08,    94,258, 84,331, 81,417, 93,410,   165,250,187,322,191,417,180,410, 139,276),
(BOW,     94,258, 84,331, 81,417, 93,410,   159,254,192,322,191,417,180,410, 130,281),
(1.62,    98,260, 80,331, 81,417, 93,410,   156,258,194,323,191,417,180,410, 126,294),
(CLASP,  103,269, 76,333, 81,417, 93,410,   156,260,194,323,191,417,180,410, 128,303),
(LOW,    105,275, 72,336, 81,417, 93,410,   157,259,194,323,191,417,180,410, 129,315),
(2.70,   102,266, 76,333, 81,417, 93,410,   160,254,190,322,191,417,180,410, 129,301),
(RISE,    88,257, 85,331, 81,417, 93,410,   172,248,182,322,191,417,180,410, 130,265),
(3.62,    89,257, 85,331, 81,417, 93,410,   172,248,182,322,191,417,180,410, 130,267),
(ROCK,    94,259, 86,332, 81,417, 93,410,   170,250,181,324,191,417,180,410, 133,275),
(4.02,    99,263, 86,337, 81,417, 94,410,   166,255,177,328,191,417,180,410, 134,297),
(4.24,   104,260, 98,332, 81,417,124,406,   158,250,166,322,161,414,191,410, 136,285),
(STEP1,  111,255,108,326, 81,417,125,410,   153,245,156,317,147,421,180,405, 132,252),
(4.74,   111,256,108,327, 81,417,125,410,   153,246,156,318,147,421,169,402, 132,254),
(5.02,   102,260, 99,333, 81,417,125,410,   159,251,165,324,147,421,195,411, 132,285),
(5.31,    96,260, 87,334, 81,417, 99,402,   169,250,178,324,165,416,195,411, 133,273),
(5.49,    91,257, 85,331, 81,417, 93,410,   173,246,182,322,183,419,195,411, 133,250),
(5.83,   100,263, 87,337, 81,417, 99,410,   166,256,178,330,183,419,195,411, 134,296),
(6.05,   104,260, 98,332, 81,417,125,409,   158,251,166,323,149,421,195,411, 132,287),
(STEP2,  110,255,107,326, 81,417,126,410,   155,246,156,318,149,421,164,409, 131,245),
(6.61,   108,257,105,329, 81,417,126,410,   155,247,156,319,149,421,177,404, 133,261),
(6.94,    98,260, 91,334, 81,417,102,404,   167,250,174,324,161,417,197,411, 134,286),
(ARCH,    93,258, 86,331, 81,417, 94,410,   173,247,181,322,181,420,197,411, 135,250),
# He steps in, raises the handhold above her head and stays facing her.
# She crosses onto the inside foot, pivots, then sets the free foot down.
(TURN1,   97,258, 90,331, 81,417,103,407,   169,248,177,323,181,420,188,407, 139,241),
(7.51,   104,258, 98,331, 81,417,120,413,   163,252,169,327,181,420,156,411, 151,235),
(7.69,   109,256,105,329, 88,413,120,413,   160,251,162,326,174,416,156,411, 157,229),
(7.88,   113,255,109,328, 97,418,120,413,   161,248,158,324,144,407,156,411, 160,225),
(PEAK,   113,255,110,328, 97,418,120,413,   160,247,159,322,148,419,156,411, 157,224),
(8.28,   111,256,108,329, 97,418,120,413,   157,248,158,323,148,419,171,404, 151,227),
(8.47,   105,258,101,331, 89,412,120,413,   156,250,159,325,159,414,171,414, 142,237),
(LAND1,   98,258, 94,331, 81,421,114,412,   158,248,161,323,163,420,171,414, 132,248),
# Transfer the arch to the boy. She holds her facing as he ducks and turns.
(8.90,    94,257, 89,331, 81,421, 97,414,   156,247,162,321,165,420,174,414, 125,259),
(TURN2,   95,260, 89,334, 81,421, 97,414,   153,247,158,322,165,420,155,406, 121,248),
(DIP,    100,267, 92,341, 81,421,108,414,   149,248,154,323,165,420,141,415, 112,237),
(9.48,   103,263,100,337, 89,407,108,414,   146,247,151,321,165,420,141,415, 105,229),
(9.67,   103,258,104,333,116,407,108,414,   144,246,148,321,159,414,141,415, 102,224),
(9.85,   102,257,105,332,116,420,108,414,   144,246,148,321,159,414,141,415, 104,223),
(10.05,   99,257,101,332,116,420, 87,404,   144,246,148,321,159,414,141,415, 107,227),
(10.28,   94,259, 91,334, 99,413, 87,414,   142,247,148,322,159,414,141,415, 113,243),
(LAND2,   92,258, 86,332, 81,421, 97,414,   140,248,151,323,162,416,144,422, 121,267),
(HOLD,    95,259, 89,333, 81,421, 97,414,   139,249,150,324,158,417,144,425, 110,292),
(11.06,   96,258, 89,332, 81,421, 97,414,   135,249,141,324,157,421,139,425, 111,282),
(11.34,   97,257, 87,332, 64,425, 97,414,   131,247,140,323,146,423,132,426, 102,246),
(LIFT,    99,256, 83,330, 61,428, 79,424,   134,245,139,322,147,428,135,424, 102,222),
(11.88,  104,261, 86,336, 61,428,100,414,   142,249,147,326,174,417,135,424, 123,263),
(12.10,  114,260,101,335, 61,428,133,425,   152,247,164,324,207,425,135,424, 148,273),
(12.34,  127,254,123,329, 89,427,142,425,   163,244,187,321,214,425,173,415, 171,247),
(RIGHT,  136,249,134,323,125,425,145,425,   170,241,191,317,214,425,201,420, 162,233),
(12.85,  137,254,136,328,115,410,145,425,   172,245,190,322,214,425,163,415, 171,260),
(13.07,  129,257,123,331,101,417,145,425,   168,247,182,323,214,425,151,417, 161,279),
(13.37,  121,257,116,331,101,417,120,412,   159,247,166,323,183,418,151,417, 141,257),
(RETURN, 116,256,110,330,101,417,116,408,   157,247,162,322,170,419,151,417, 134,244),
(13.81,  114,261,106,335, 80,417,114,408,   151,251,155,326,166,418,134,414, 133,278),
(14.06,  106,258, 96,332, 64,425,114,408,   141,248,144,323,166,418,116,426, 119,282),
(LAST,    93,255, 81,329, 61,425, 78,414,   132,246,134,322,141,421,116,426,  92,230),
(14.65,   94,258, 83,333, 61,425, 84,410,   133,247,135,324,149,413,116,426,  86,259),
(END,    101,261, 87,335, 61,425,113,413,   136,251,141,327,184,425,116,426,  85,301),
])


def pose(t):
    i = max(1,min(len(KEYS)-1,int(np.searchsorted(KEYS[:,0],t))))
    a,b = KEYS[i-1],KEYS[i]
    u = (t-a[0])/(b[0]-a[0])
    k = .46*u+.54*smooth(u)
    q = (a[1:]+k*(b[1:]-a[1:])).reshape(9,2)
    q[8,1] += bounce(t,STEP1)+bounce(t,STEP2)+bounce(t,LIFT)
    return q[:4].tolist(), q[4:8].tolist(), q[8].tolist()


def turning(t, boy):
    start, finish = (TURN2, LAND2) if boy else (TURN1, LAND1)
    u = ease(start,finish,t)
    angle = TAU*(.65*u+.35*max(0,min(1,(t-start)/(finish-start))))
    return (1 if boy else -1)*math.cos(angle), math.sin(angle)


# 5a. Subject layers ----------------------------------------------------------
INK = (4,6,13)
SILVER = (176,190,207)
WARM = (198,158,123)


def leg(p,hip,foot,side,boy,face,front):
    """Loose sand-colored trousers on the left, black trousers on the right."""
    x,y = hip
    x += side*(6+3*(1-abs(face)))
    a,b = foot
    knee = (x+a)/2 + face*(3+max(0,(76 if boy else 86)-(b-y))*.9)
    ky = (y+b-8)/2
    if boy:
        c = (152,135,112) if front else (89,78,63)
        edge,crease = (215,197,168),(99,83,67)
        thigh,mid,ankle = 12.2,11.2,10.2
    else:
        c = (34,38,49) if front else (14,17,25)
        edge,crease = (87,99,120),(7,11,19)
        thigh,mid,ankle = 9,7.4,7.9
    for u,v,r,s in [((x,y-4),(knee,ky),thigh,mid),
                    ((knee,ky),(a,b-12),mid,ankle)]:
        p.line(u,v,r+1.3,INK,s+1.3)
        p.line(u,v,r,c,s)
        if front:
            p.line((u[0]+(r-2)*side,u[1]),(v[0]+(s-2)*side,v[1]),1.65,edge)
            p.line((u[0]-side*3,u[1]),(v[0]-side*6,v[1]),1,crease,1.8)
    p.line((knee-6,ky+4),(knee+6,ky-2),1.2,crease)
    p.line((a-7,b-15),(a+6,b-19),1.6,crease)
    if not boy:
        p.line((a,b-20),(a,b-6),8.8,(14,17,26))
        p.line((a-7,b-20),(a+7,b-21),1.25,(86,93,114))
    p.oval(a+face*3,b-5,(10 if boy else 8.5)+abs(face)*4,6,INK)
    p.line((a,b-9),(a+face*11,b-6),3.2,(32,34,41))
    p.line((a+face*5,b-10),(a+face*12,b-8),1.1,(103,113,129))
    p.line((a-9,b),(a+9+face*4,b),1.4,(115,121,138))


def jacket(p,shoulder,hip,face,turn,boy,t,stride):
    """Short leather blouson or long black coat, both lit by the same lamps."""
    a,b = shoulder
    c,d = hip
    long = not boy
    # Let the coat swing behind the hips during the turn and traveling steps.
    sweep = 12*turn + 2.4*math.sin(t*4.7) + 5*math.sin(5*t)*stride
    hem = d+(43-6*abs(turn)-3*stride if long else 3)
    im,x,y = p.local(min(a,c)-57,b-14,max(a,c)+57,hem+12)
    q = (y-b)/(d-b)
    tail = sat((y-d)/max(1,hem-d))
    axis = a+(c-a)*np.minimum(q,1)+sweep*tail*tail
    u = x-axis
    if boy:
        width = 21+7*abs(turn)+1.5*np.cos(sat(q)*math.pi)-2*sat((q-.86)*7)
        bottom = hem+2.5*np.cos(u/10)-face*u*.14
    else:
        width = (16+5*abs(turn) - 2.4*np.exp(-((q-.53)/.23)**2)
                 + 5*sat((q-.60)/.57)+tail*(10+7*abs(turn)+stride*3))
        bottom = hem+u*face*.15+3*np.cos(u*.27+t*3)-4*stride*abs(u)/28
    width -= 10*sat(-q*5)**2
    side = u/np.maximum(1,width)
    mask = (y>b-10) & (y<bottom) & (abs(side)<=1)
    # Hard tapered specular folds on leather, broad soft folds on wool.
    if boy:
        folds = np.sin(18*q + side*3 + 1.8*np.sin(side*4))
        gloss = sat(folds)**6*(.20+.80*side**2)
        fabric = mix((6,8,14),(125,133,142),.12+.61*gloss+.23*side**2)
        fabric[bottom-y<7] = (10,12,18)
        p.line((c-15,d+3),(c+15,d+3),3.4,(187,177,154))
    else:
        folds = .5+.5*np.cos(13*side+q+tail*turn*3)
        fabric = mix(INK,(63,68,84),.18+.48*folds+.20*side**2)
        # Center opening splits as the legs move apart.
        mask &= ~((tail>.38)&(abs(u-face*6)<(tail-.38)*(2+stride*10)))
    fabric += sat((-side-.79)*5)[...,None]*[72.,86.,107.]
    fabric += sat((side-.82)*5)[...,None]*[109.,82.,57.]
    if long:
        fabric[bottom-y<2.8] = (92,97,114)
    im[mask] = fabric[mask]
    if turn>-.2:
        p.line((a+face*11,b),(c+face*14,d-5),1.15,
               (129,129,134) if boy else (57,58,69))
        if long:
            p.line((a-face*8,b-4),(a+face*8,b+22),2.2,(58,60,73))
            p.line((a+face*8,b+22),(a+face*13,b-4),1.8,(41,44,53))
    if boy:
        p.line((c-14,d-4),(c+13,d-4),.95,(137,143,151))
        p.line((a-18,b-5),(a-4,b-8),2.15,SILVER)
        p.line((a-14,b-2),(a-9,b+6),1.7,(96,106,117))
    else:
        # Belt, side knot and lapels remain attached as the coat swings.
        belt_x, belt_y = a+(c-a)*.62,b+(d-b)*.62
        belt_w = 14+5*abs(turn)
        p.line((belt_x-belt_w,belt_y),(belt_x+belt_w,belt_y-1),2.6,INK)
        p.line((belt_x-belt_w,belt_y-2),(belt_x+belt_w,belt_y-3),1.1,(90,91,105))
        if turn>-.2:
            knot = belt_x+face*6
            p.line((knot,belt_y),(knot+5*face+2*math.sin(t*4),belt_y+15),
                   2.1,(61,66,83),1.7)
            p.oval(knot,belt_y,2.3,1.9,(160,147,128))
        p.line((a+6,b-7),(a+15,b-2),1.8,(136,124,115))


def head(p,center,face,turn,boy,t):
    """Profile, three-quarter and back views of the two dancers."""
    x,y = center
    # Tangential motion peaks as the girl goes under the raised hands.
    swing = 1.6*math.sin(t*4.8) + 5.5*turn + 2*math.sin(t*8)*abs(turn)
    back = x-face*9
    p.line((x,y+5),(x,y+17),6,(145,85,52))
    if boy:
        p.oval(x-2*face,y-3,12.1,12.8,(30,24,23))
        p.line((back,y-6),(back,y+5),3.2,(42,32,27),2.3)
    else:
        # Rounded black bob. The ends move separately from the crown.
        p.oval(x-2*face,y-1,14,16,(9,10,19))
        p.poly([(x-13,y-6),(x+12,y-6),(x+15+swing,y+14),
                (x+4+swing,y+17),(x-14+swing,y+13)],(14,14,24))
        p.oval(back,y+16,10,7,(24,26,38))
        # Soft locks sweep out from the collar and settle as the turn ends.
        tip = back - 7*face + swing*1.35
        p.line((back,y+1),(tip,y+18),6,(15,14,24),4.7)
        p.line((tip,y+17),(tip-4*face+swing*.52,y+22),4.1,(22,20,30),1.3)
        p.line((back-4*face,y+4),(tip-2*face,y+18),1.55,(89,79,84))
    if turn>-.64:
        cx = x+face*(4 if boy else 5)
        w = (10.6 if boy else 9.6)-abs(face)*2.25
        p.oval(cx,y+1,w,10.2,(229,155,105) if boy else (243,174,134))
        p.line((cx-4*face,y+7),(cx+3*face,y+9),2.6,(203,126,85),1.9)
        if abs(face)>.56:
            p.oval(cx+face*w,y+2.3,2.3,1.9,(252,180,126))
        for sign in (-1,1):
            off = face*.57+.48*sign
            if abs(off)<.93:
                p.line((cx+w*off-1.3,y),(cx+w*off+1.2,y-.3),1.18,INK)
        p.line((cx+face*3-1.6,y+6),(cx+face*3+2,y+5.5),.95,(120,48,38))
    if boy:
        # Short nape with a side part and a swept fringe.
        p.oval(x-face,y-9,13,7.5,(52,37,29))
        p.line((x-8*face,y-10),(x+9*face,y-13),5.8,(66,45,30),4.3)
        p.line((x+5*face,y-13),(x+15*face,y-5),4.8,(46,31,24),1.3)
        p.line((x-10*face,y-11),(x+4*face,y-16),1.65,(160,127,89))
        p.line((x+3*face,y-16),(x+12*face,y-11),1.35,WARM)
        if turn>-.6:
            p.oval(x-5.3*face,y+1.2,2.5,3.5,(204,130,86))
        p.line((x-10,y+15),(x+10,y+15),4.7,(12,16,25))
        p.line((x-11,y+12),(x-4,y+10),1.65,(137,146,158))
    else:
        p.oval(x,y-9,13.6,8.2,(13,13,23))
        p.line((x-7*face,y-10),(x+12*face,y-5),5,(17,16,26),2.8)
        p.line((back,y-6),(back+swing,y+13),5.2,(14,14,24),5.8)
        p.line((back-face*3,y-8),(back-face*5+swing,y+11),1.6,(71,70,87))
        p.line((back+face*4,y-6),(back+face*5+swing,y+12),1.25,(59,54,67))
        p.line((x-9,y-13),(x+2,y-16),1.5,(109,113,136))
        p.line((x+5,y-15),(x+11,y-10),1.55,(130,107,89))
        # Small silver hair clip stays on the same side during the spin.
        if face<.15:
            p.line((back-3,y-5),(back+3.5,y-2),1.65,(235,230,219))
            p.star(back+2,y-2,4.6,(331,310,271),4)
        p.line((x-10,y+16),(x+11,y+15),4.3,(9,11,18))
        p.line((x-7,y+14),(x+6,y+15),1.15,(75,81,96))


def arm(p, shoulder, hand, boy, near, lifted):
    """Bend the elbow off the shoulder-to-wrist chord."""
    x,y = shoulder
    a,b = hand
    dx,dy = a-x,b-y
    length = math.hypot(dx,dy)
    bend = min(20, math.sqrt(max(0, 30**2-(length*.5)**2)))
    side = -1 if boy else 1
    elbow = ((x+a)/2+side*bend*(.3+.7*abs(dy)/max(1,length)),
             (y+b)/2 + bend*(.8 if not lifted else .20))
    col = (41,44,53) if boy else (30,33,43)
    rim = (162,165,179) if boy else (134,122,110)
    sleeve = 9.8 if boy else 7.6
    for start,end,r,s in [(shoulder,elbow,sleeve,sleeve-1),
                          (elbow,hand,sleeve-1,5)]:
        p.line(start,end,r+1.5,INK,s+1.5)
        p.line(start,end,r,col if near else (13,16,25),s)
        if near:
            p.line((start[0]+side*3,start[1]-r*.6),
                   (end[0]+side*3,end[1]-s*.6),1.65,rim,1.1)
    if boy:
        # Two ivory rings on a ribbed black cuff, perpendicular to the wrist.
        ux,uy = elbow[0]-a,elbow[1]-b
        size = max(1,math.hypot(ux,uy))
        ux,uy = ux/size,uy/size
        for offset in (6,10):
            px,py = a+ux*offset,b+uy*offset
            p.line((px-uy*5,py+ux*5),(px+uy*5,py-ux*5),1.05,(227,221,205))
        p.line((elbow[0]-4,elbow[1]-5),(elbow[0]+1,elbow[1]+1),1.6,(100,102,110))
    p.oval(a,b,5.1,5.8,INK)
    p.oval(a,b-1,4.1,4.8,(221,141,90) if boy else (185,120,82),shade=True)


def dancer(p, body, join, t, boy):
    center,hip,f1,f2 = body
    x,y = center
    h,k = hip
    face,turn = turning(t,boy)
    side = -1 if boy else 1
    sx,sy = x*.70+h*.30,y+23
    front = (turn<0) if boy else (turn>0)
    # Extend, bow, then lock to the common anchor. The free arm trails the turn.
    a,b = join
    if t<CLASP:
        if boy:
            u = back((t-BOW)/.34)
            v = ease(1.62,CLASP,t)
            a = (1-v)*(h+14+u*26)+v*a
            b = (1-v)*(k-4-u*58)+v*b
        else:
            u = ease(OFFER,1.03,t)
            a,b = (1-u)*(h-15)+u*a,(1-u)*(k+4)+u*b
    hold = ease(10.35,HOLD,t)
    free = (h+side*(18+23*abs(turn)+12*ease(BOW,LOW,t)*(1-ease(LOW,RISE,t))),
            k-1-18*abs(turn)+3*math.sin(t*4))
    free = (free[0]*(1-hold)+(h-side*39)*hold,
            free[1]*(1-hold)+(sy+5)*hold)
    active = (a+side*2.4,b)
    # Reach from the inside shoulder of the partner holding the arch.
    lead = (ease(ARCH,7.64,t)*(1-ease(8.32,LAND1,t)) if boy else
            ease(8.90,DIP,t)*(1-ease(10.13,LAND2,t)))
    start = (sx+turn*14-side*lead*8,sy-4*lead)
    other = (sx-turn*14+side*6,sy+1)
    raised = b<sy-24
    # Change overlap as each body turns to show its back.
    if not front:
        arm(p,other,free,boy,False,False)
    leg(p,hip,f2,-side,boy,face,False)
    leg(p,hip,f1,side,boy,face,True)
    jacket(p,(sx,sy),hip,face,turn,boy,t,min(1,abs(f1[0]-f2[0])/48))
    # Place the far sleeve behind the head while passing under the arch.
    behind = raised and ((boy and TURN2<t<LAND2) or (not boy and TURN1<t<LAND1)) and turn>0
    if behind:
        arm(p,start,active,boy,True,raised)
    head(p,center,face,turn,boy,t)
    if front:
        arm(p,other,free,boy,True,False)
    if not behind:
        arm(p,start,active,boy,True,raised)


# 5b. Compositing, additive particles and post-processing ---------------------
def splat(im, g, x,y, rgb):
    """Bilinear point lights. Index accumulation also handles overlapping flakes."""
    a,b = x*g.sx+g.pad*SS-.5, y*g.sy-.5
    i,j = np.floor(a).astype(np.int32),np.floor(b).astype(np.int32)
    u,v = a-i,b-j
    for dx, wx in [(0,1-u),(1,u)]:
        for dy,wy in [(0,1-v),(1,v)]:
            valid = (i+dx>=0)&(j+dy>=0)&(i+dx<im.shape[1])&(j+dy<im.shape[0])
            np.add.at(im,(j[valid]+dy,i[valid]+dx),rgb[valid]*(wx*wy)[valid,None])


def defocus(layer, grid, sigma):
    """Separable Gaussian in world space on premultiplied color and coverage."""
    for axis, scale in ((0,grid.sy),(1,grid.sx)):
        sd = sigma*scale
        n = math.ceil(2.75*sd)
        weights = np.exp(-.5*(np.arange(-n,n+1,dtype=F)/sd)**2)
        weights /= weights.sum()
        pad = [(0,0)]*3
        pad[axis] = (n,n)
        padded = np.pad(layer,pad,mode="edge").swapaxes(axis,0)
        target = layer.swapaxes(axis,0)
        target.fill(0)
        for k,w in enumerate(weights):
            target += w*padded[k:k+len(target)]
    return layer


class SkyShow:
    """Time-sampled bursts on an independent sky layer, behind the street."""
    def __init__(self,g,visible):
        self.g = g
        self.visible = visible
        self.flowers = []
        for i,(when,x,y,r,outer,inner,style) in enumerate(SKY_SHOW):
            if x+1.6*r<g.x[0,0] or x-1.6*r>g.x[0,-1]:
                continue
            rng = np.random.default_rng(SEED+311+i)
            count = {"willow":22,"ring":35,"bloom":25}[style]
            n = count+count//2
            # Offset the smaller inner crown so its rays alternate with the rim.
            theta = TAU*np.r_[np.arange(count)/count,
                              (np.arange(count//2)+.33)/(count//2)]
            theta += rng.uniform(-.035,.035,n)+rng.random()
            radius = rng.uniform(.75,1.15,n) if style!="ring" else rng.uniform(.97,1.03,n)
            radius[count:] *= .54
            dirs = np.column_stack((np.cos(theta),np.sin(theta)))*radius[:,None]
            hues = np.tile(outer,(n,1))
            hues[count:] = inner
            hues = mix(hues,(1.,.89,.65),rng.uniform(0,.18,n))
            duration = {"willow":2.15,"ring":1.56,"bloom":1.79}[style]
            life = rng.uniform(.72,1.02,n)*duration
            phase = rng.random(n)*TAU
            self.flowers.append((when,x,y,r,style,dirs.astype(F),hues,
                                 life.astype(F),phase.astype(F),rng.uniform(-23,23)))

    def render(self,im,t):
        g = self.g
        sky = np.zeros_like(im)
        p = Paint(g,sky)
        for when,x,y,r,style,dirs,hues,life,phase,shift in self.flowers:
            age = t-when
            if age<-.87 or age>2.25:
                continue
            # A thin amber trail rises from behind the buildings.
            if age<.30:
                lag = np.linspace(0,.29,34,dtype=F)
                u = sat((age-lag+.87)/.87)
                xx = x+shift*(1-u)+1.25*np.sin(13*u)*(1-u)
                yy = y+(264-y)*(1-u)*(.99-.61*u)
                k = np.exp(-lag*11)*sat((lag-age)*22)*(u>0)
                k[:2] *= 2.2
                splat(sky,g,xx,yy,k[:,None]*np.array([400,230,72],F))
                if age<0:
                    p.glow(xx[0],yy[0],5,7,(54,29,8))
                    continue
            # The same analytic curve at earlier times forms each curved tail.
            # No particle simulation state is carried from one frame to the next.
            willow = style=="willow"
            ring = style=="ring"
            lag = np.linspace(0,.23 if ring else (.96 if willow else .72),
                              11 if ring else 27,dtype=F)[None,:]
            a = np.maximum(0.,age-lag)
            spread = r*(1-np.exp(-2.75*a))
            drop = (17 if willow else 10)*a*a
            xx = x+dirs[:,0:1]*spread-3.6*a*a
            yy = y+dirs[:,1:2]*spread+drop
            alive = sat((life[:,None]-age)/.65)
            decay = np.exp(-lag*(2.75 if willow else 4.15))
            sparkle = .69+.31*np.cos(phase[:,None]+a*17+lag*23)
            strength = (alive*decay*sparkle*sat(a*5.5)*sat((age+.045)*5))
            strength[:,0] *= 2.6 if ring else 2.0
            strength[:,1] *= 1.25
            # Trails cool toward gold, with small twinkling white tips.
            color = hues[:,None,:]+lag[...,None]*(np.array(GOLD,F)-hues[:,None,:])*.45
            color[:,0] += .14
            rgb = color*(strength[...,None]*(590 if ring else 536))
            splat(sky,g,xx.ravel(),yy.ravel(),rgb.reshape(-1,3))
            # Long glittering spokes, with fine embers hanging in the air
            # between the earlier center flash and the expanding crown.
            if not ring and .08<age<1.65:
                u = np.linspace(.16,.99,29,dtype=F)[None,:]
                rays = dirs[:len(dirs)*2//3:2]
                radius = u*r*(1-math.exp(-2.75*age))
                px = x+radius*rays[:,0:1]-3.6*age**2
                py = y+radius*rays[:,1:2]+float(drop[0,0])*(.87+.13*u)
                flicker = .65+.35*np.sin(phase[:len(rays),None]+u*23-age*14)
                power = (ease(.08,.50,age)*(1-ease(.73,1.65,age))*
                         flicker*(.40+.60*u)*360)
                tint = mix(hues[0],(1.,.78,.37),.44)
                splat(sky,g,px.ravel(),py.ravel(),power.reshape(-1,1)*tint)
            tint = hues[0]
            p.glow(x,y+.35*float(drop[0,0]),.85*r,.78*r,
                   tint*(46*math.exp(-1.23*age)))
            if age<.44:
                k = (1-ease(.04,.44,age))
                p.glow(x,y,8+age*15,8+age*15,k*np.array([178,117,54]))
                p.star(x,y,10+age*10,k*np.array([510,386,203]),4)
        # Soft compression keeps intersecting trails saturated without a whiteout.
        strip = slice(0,int(g.sy*265))
        light = sky[strip]
        light /= 1+light*.00064
        im[strip] += light*self.visible[strip,:,None]


class Scene:
    def __init__(self, grid):
        self.g = g = grid
        rng = np.random.default_rng(SEED)
        self.back = np.zeros(g.shape,F)
        p = Paint(g,self.back)
        visible = city(p,rng)
        self.lights = christmas(p,np.random.default_rng(SEED+6))
        for side in [-1,1]:
            for d in [.18,.3,.46,.67,.93,1.24]:
                car(p,120+side*(10+49*d),296+53*d,d,-side,d>1 or d==.46)
        # Dim the cars gradually away from the middle of the road.
        distance = abs(g.x-120)
        shade = sat((distance-8-.78*(g.y-296))/18)*sat((g.y-264)/22)
        shade *= 1-.62*sat((distance-138)/35)
        self.back *= (1-shade*(.64-.34*sat((self.back[...,0]-194)/142)))[...,None]
        street_details(p)
        streetlamp(p)
        # Preserve the silhouettes of the moon, spruce, lamp arm and pole.
        visible &= ((g.x-57)**2+(g.y-59)**2>26**2)
        visible &= (abs(g.x-54)>np.maximum(0,(g.y-113)*.36)) | (g.y<112)
        visible &= (abs(g.x-122+g.y*.018)>3.2)
        visible &= (g.y>44) | (g.x<119) | (g.x>204)
        self.show = SkyShow(g,visible)
        # Expose the street separately so the dancers retain their coat colors.
        # Let the moon, lamps and brightest windowpanes keep their highlights.
        peaks = self.back.max(axis=2)
        night = .70 + .26*sat((peaks-55)/145)
        self.back *= night[...,None]
        # A single field in street coordinates. Widening the camera reveals
        # more flakes without changing the ones in front of the dancers.
        self.period = 1440
        self.flakes = [rng.random((5,n*6),dtype=F) for n in (425,157,48)]
        self.vignette = 1-.32*sat(abs(g.x-120)/450)**1.5-.14*((g.y-213)/213)**2
        self.vignette *= .885

    def snow(self, im, t, depth):
        u,v,w,s,k = self.flakes[depth]
        speed = (26,54,100)[depth]*(1+w*.84)
        drift = (6+depth*7)*t+4*np.sin(t*1.4+s*TAU)+2*np.sin(2.4*t+v*14)
        x = (u*self.period-drift)%self.period+120-self.period/2
        y = (v*(H+18)+speed*t)%(H+18)-9
        shine = np.exp(-((x-193)/43)**2-((y-52)/84)**2)
        a = (119,363,692)[depth]*(.53+k*.62)*(1+.7*shine)
        tint = mix((.73,.89,1.),(1.,.90,.69),shine)
        rgb = a[:,None]*tint
        splat(im,self.g,x,y,rgb)
        if depth:
            splat(im,self.g,x+.45,y-2.1,rgb*.55)
        if depth==2:
            splat(im,self.g,x+1,y-4.6,rgb*.36)
            splat(im,self.g,x-1.1,y-.5,rgb*.24)

    def render(self,t,with_focus=False):
        t = min(END,max(0.,t))
        im = self.back.copy()
        self.show.render(im,t)
        p = Paint(self.g,im)
        self.snow(im,t,0)
        x,y,r,g,b,phase = self.lights
        pulse = (.69+.27*np.sin(3.7*t+phase)+.14*np.sin(6*t+y))**2
        splat(im,self.g,x,y,np.stack([r,g,b],1)*pulse[:,None]*3.15)
        p.glow(54,118,10,10,(1+.25*math.cos(3*t)+ease(ARCH,PEAK,t)*
                            (1-ease(PEAK,LAND1,t)))*np.array([64,39,9]))
        self.snow(im,t,1)
        # A soft pool of reflected light separates the black coats from the lane.
        p.glow(128,318,89,68,(13,18,26))
        # The boy wears the short leather jacket and beige trousers.
        # The girl wears the long black coat. Feet and handholds keep their
        # original marks while head heights follow the outfit reference.
        left,right,join = pose(t)
        left[0][1] -= 8 - 5*ease(TURN2,DIP,t)*(1-ease(9.70,LAND2,t))
        left[1][1] -= 3
        right[0][1] += 6
        right[1][1] += 3
        for body in (left,right):
            for a,b in body[2:]:
                p.oval(a-9,b,25,4.5,(6,12,29),.72,tilt=-2.6)
                p.oval(a-17,b+5,28,6,(4,8,19),.46,tilt=-2.5)
        # Keep the pair on an isolated layer so only they fall out of focus.
        people = np.zeros_like(im)
        p = Paint(self.g,people)
        dancer(p,left,join,t,True)
        dancer(p,right,join,t,False)
        if t>=CLASP:
            p.oval(*join,5,4.2,(254,150,77),shade=True)
        lower = self.g.rect(0,192,W,H)
        colors = people[lower]
        mask = np.zeros(im.shape[:2],F)
        mask[lower] = colors[...,0]>0
        # Rim light from the moon and streetlight sketches the dark silhouettes.
        # Compare each covered point with its neighbours a few units away.
        solid = mask[lower]
        west,east = np.roll(solid,2,1),np.roll(solid,-2,1)
        top = np.roll(solid,1,0)
        top[0] = 0
        lip = solid*(1-top)
        cool = solid*(1-west)
        warm = solid*(1-east)
        colors *= np.array([1.03,1.04,1.06],F)
        colors += cool[...,None]*[70.,92.,124.]
        colors += warm[...,None]*[115.,84.,58.]
        colors += lip[...,None]*[60.,65.,74.]
        rgba = np.concatenate((colors,mask[lower][...,None]),axis=-1)
        soft = defocus(rgba,self.g,FOCUS_BLUR)
        mask[lower] = soft[...,3]
        im[lower] *= 1-soft[...,3:]
        im[lower] += soft[...,:3]
        before_snow = im[:,:,2].copy()
        self.snow(im,t,2)
        mask *= 1-sat((im[:,:,2]-before_snow)/95)
        # Cross-shaped blur on just the overbright samples.
        hot = np.maximum(im-180,0)
        tmp = hot*.5
        tmp[1:] += hot[:-1]*.25
        tmp[:-1] += hot[1:]*.25
        im += .165*tmp
        im[:,1:] += .0825*tmp[:,:-1]
        im[:,:-1] += .0825*tmp[:,1:]
        # Brief dips preserve the source's visible opening and final poses.
        fade = .72+.28*ease(0,FADE_IN,t)*(1-ease(FADE_OUT,END,t))
        im *= (fade*self.vignette)[...,None]
        np.maximum(im,0,out=im)
        return (im,mask) if with_focus else im


# 6. ASCII mapper and a tiny fixed-width ASCII typeface -----------------------
# Seven rows of five strokes per character, from least to most ink. Having
# our own glyphs lets Tk and Pillow show the same art, even at 4 px per cell.
STROKES = {
    " ": (0,0,0,0,0,0,0),       ".": (0,0,0,0,0,4,4),
    ",": (0,0,0,0,0,6,4),       ":": (0,4,4,0,0,4,4),
    "i": (4,0,12,4,4,4,14),     "!": (4,4,4,4,4,0,4),
    ";": (0,4,4,0,6,4,8),     "+": (0,4,4,31,4,4,0),
    "o": (0,0,14,17,17,17,14),  "x": (0,17,10,4,10,17,0),
    "*": (4,21,14,31,14,21,4),  "%": (25,26,2,4,8,11,19),
    "#": (10,10,31,10,31,10,10),"M": (17,27,31,31,21,17,17),
    "W": (17,17,21,31,31,27,17),"@": (14,17,23,21,23,16,15),
    "'": (4,4,8,0,0,0,0),       "|": (4,4,4,4,4,4,4),
    "/": (1,1,2,4,8,16,16),     "\\": (16,16,8,4,2,1,1),
    "^": (4,10,17,0,0,0,0)
}
ALPHABET = RAMP+EXTRA


def atlas(cw,ch):
    # Integrate the area of each stroke against output pixels.
    def coverage(n, units, border):
        start = np.arange(n)[:,None]*(units+2*border)/n-border
        end = start+(units+2*border)/n
        p = np.arange(units)
        return (sat(end-p)-sat(start-p))*n/(units+2*border)

    rows = np.array([STROKES[c] for c in ALPHABET])
    bits = (rows[:,:,None] >> np.arange(4,-1,-1)) & 1
    alpha = coverage(ch,7,.93) @ bits @ coverage(cw,5,.56).T
    return np.minimum(1,alpha*1.57).astype(F)


def ascii_cells(im, grid):
    cells = im.reshape(grid.rows,SS,grid.cols,SS,3).mean(axis=(1,3))
    peak = cells.max(axis=2)
    lum = cells @ np.array([.2126,.7152,.0722],F)
    value = peak*.46+lum*.54
    idx = np.searchsorted([19,29,38,49,54,60,72,85,96,111,126,145,168,192,224],
                          value+grid.dither*(9+.055*value))
    # Snow catches pinpoints of light against the darker sky.
    highs = cells.min(axis=2)
    isolated = (highs>110) & (value-np.roll(value,1,axis=1)>66)
    idx[isolated] = ALPHABET.index("*")
    # Glints, the tree top and a few individual needle and pole strokes.
    def stamp(x,y,c):
        idx[int(y*grid.sy/SS),int(x*grid.sx/SS)+grid.pad] = ALPHABET.index(c)

    for x,y in [(19,94),(94,33),(156,106),(216,77),(35,17),(135,155),
                (54,118),(193,29)]:
        stamp(x,y,"*")
    for i in range(13,43,2):
        stamp(122,i*4.75,"|")
    for j in range(6):
        stamp(54-13-j*4.4,149+19*j,"/")
        stamp(54+13+j*4.4,149+19*j,"\\")
    # Maintain local hue up to clipping. A dim wash behind the ink preserves
    # the separation of coats and sky even on a very small display.
    ink = cells*np.minimum(1.85,255/np.maximum(1,peak))[...,None]
    paper = cells*np.array([.42,.45,.51],F) + [.6,.8,2.8]
    return idx, ink, np.minimum(paper,149).astype(F)


class Player:
    def __init__(self,cw,ch,extra=0):
        self.cw,self.ch = cw,ch
        self.grid = Grid(cw,ch,extra)
        self.scene = Scene(self.grid)
        self.font = atlas(cw,ch)
        # Smooth the glyph strokes as well as the contours of the dancers.
        ink_mean = self.font.mean(axis=(1,2),keepdims=True)
        self.soft_font = .18*self.font + .82*ink_mean
        self.x_blend = self.interpolation(self.grid.cols,cw)
        self.y_blend = self.interpolation(self.grid.rows,ch)
        self.density = self.soft_font.mean((1,2))
        self.width,self.height = self.grid.cols*cw, self.grid.rows*ch

    @staticmethod
    def interpolation(count, pixels):
        pos = (np.arange(count*pixels,dtype=F)+.5)/pixels-.5
        pos = pos.clip(0,count-1)
        lo = pos.astype(np.int32)
        return lo,np.minimum(lo+1,count-1),(pos-lo).astype(F)

    def pixels(self,t):
        im,mask = self.scene.render(t,with_focus=True)
        idx,ink,paper = ascii_cells(im, self.grid)
        amount = mask.reshape(self.grid.rows,SS,self.grid.cols,SS).mean(axis=(1,3))
        np.minimum(amount*.82,.52,out=amount)
        out = np.empty((self.height,self.width,3),np.uint8)
        view = out.reshape(self.grid.rows,self.ch,self.grid.cols,self.cw,3)
        # Only soften glyphs within the dancers’ bounding rectangle.
        delta = ink-paper
        for channel in range(3):
            plane = self.font[idx]
            plane *= delta[:,:,channel,None,None]
            plane += paper[:,:,channel,None,None]
            view[...,channel] = plane.transpose(0,2,1,3)
        rows,cols = np.nonzero(amount)
        if len(rows)==0:
            return out
        i,j = rows.min(),rows.max()+1
        a,b = cols.min(),cols.max()+1
        box = np.s_[i:j,a:b]
        region = np.s_[i*self.ch:j*self.ch,a*self.cw:b*self.cw]
        weight = amount[box].repeat(self.ch,0).repeat(self.cw,1)
        y0,y1,fy = (v[region[0]] for v in self.y_blend)
        x0,x1,fx = (v[region[1]] for v in self.x_blend)
        w = fy[:,None]
        density = self.density[idx]
        for channel in range(3):
            base = paper[:,:,channel]+delta[:,:,channel]*density
            vertical = (1-w)*base[y0] + w*base[y1]
            fill = (1-fx)*vertical[:,x0]+fx*vertical[:,x1]
            bottom = out[region][:,:,channel]
            soft = base[box].repeat(self.ch,0).repeat(self.cw,1)
            bottom[:] = bottom + weight*(.66*fill+.34*soft-bottom)
        return out


class FullFrame:
    """Frame the same continuous street at any screen aspect, keeping its center fixed."""
    def __init__(self, player, width, height):
        self.width,self.height = width,height
        scale = min(width/float(COLS),height/(player.grid.rows*player.grid.aspect))
        extra = max(0,math.ceil((width/scale-COLS)/2))
        self.player = Player(player.cw,player.ch,extra) if extra else player
        self.x = self.indices(width,self.player.width,scale/player.cw)
        self.y = self.indices(height,self.player.height,scale/player.cw)

    @staticmethod
    def indices(target,source,zoom):
        pos = (np.arange(target)+.5-target/2)/zoom+source/2
        return np.clip(pos.astype(np.intp),0,source-1)

    def pixels(self,t):
        image = self.player.pixels(t)
        return np.take(np.take(image,self.x,axis=1),self.y,axis=0)


# 7. Playback and optional headless output -----------------------------------
def run(start,loop,fullscreen=True):
    import tkinter as tk
    import tkinter.font as tkfont
    root = tk.Tk()
    root.withdraw()
    root.configure(bg="#040817")
    screen = root.winfo_screenwidth(),root.winfo_screenheight()
    families = set(tkfont.families(root))
    family = next((x for x in ("Consolas","Menlo","DejaVu Sans Mono","Courier New")
                   if x in families),tkfont.nametofont("TkFixedFont").actual("family"))
    # The runtime Tk font supplies the actual world-to-cell aspect. Fit the
    # portrait to the display without changing the proportions of the shot.
    limit = min(screen[0],screen[1]*9/16)
    # Allow half a cell of rounding. The compositor fills the final pixels.
    limit = min(800,limit+COLS*.5)
    choices = []
    smallest = None
    for size in range(5,42):
        font = tkfont.Font(root=root,family=family,size=-size,weight="bold")
        cw,ch = font.measure("M"),font.metrics("linespace")
        if smallest is None:
            smallest = (cw,0,ch)
        if 0<cw*COLS<=limit:
            choices.append((cw,-abs(ch/cw-2),ch))
    cw,_,ch = max(choices,default=smallest)
    player = Player(cw,ch)
    window_h = min(screen[1]-92,round(screen[0]*.80*9/16))
    window_size = (round(window_h*16/9),window_h)
    root.geometry(f"{window_size[0]}x{window_h}")
    view = tk.Label(root,bg="#010208",borderwidth=0,highlightthickness=0)
    view.pack(fill="both",expand=True)
    frame = header = canvas = None

    def set_display():
        nonlocal frame,header,canvas,last
        width,height = screen if fullscreen else window_size
        root.resizable(True,True)
        root.attributes("-fullscreen",fullscreen)
        if not fullscreen:
            root.geometry(f"{width}x{height}")
            root.resizable(False,False)
        canvas = FullFrame(player,width,height)
        frame = tk.PhotoImage(width=width,height=height)
        view.configure(image=frame)
        header = f"P6\n{width} {height}\n255\n".encode()
        last = None
    origin = time.perf_counter()-start
    paused = False
    current = start
    last = None

    def title():
        state = "Paused" if paused else "Snowfall"
        root.title(f"{state}   |   Space   R   {'Loop' if loop else 'Once'}")

    def show(t):
        nonlocal last
        index = min(round(END*FPS)-1,int(t*FPS+1e-6))
        if index!=last:
            frame.configure(data=header+canvas.pixels(index/FPS).tobytes(),format="PPM")
            last = index

    def tick():
        nonlocal current,paused,origin
        if not paused:
            now = time.perf_counter()
            current = now-origin
            if current>=END:
                if loop:
                    current %= END
                    origin = now-current
                else:
                    current = END
                    paused = True
                    title()
            show(current)
        delay = 40 if paused else max(1,int(1000*(origin+(last+1)/FPS-time.perf_counter())))
        root.after(delay,tick)

    def key(event):
        nonlocal current,origin,paused,loop,fullscreen
        k = event.keysym.lower()
        if k in ("escape","q"):
            root.destroy()
            return
        if k in ("f11","f"):
            fullscreen = not fullscreen
            set_display()
        elif k=="space":
            paused = not paused
            if not paused and current>=END:
                current = 0
        elif k in ("r","home"):
            current,paused = 0.,False
        elif k=="l":
            loop = not loop
        elif k in ("left","right"):
            current = max(0.,min(END,current+(-.25 if k=="left" else .25)))
        else:
            return
        origin = time.perf_counter()-current
        show(current)
        title()

    root.bind("<KeyPress>",key)
    set_display()
    title()
    show(current)
    root.deiconify()
    origin = time.perf_counter()-current
    root.after(1,tick)
    root.mainloop()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--windowed",action="store_true",help="open in a window (F11 toggles full screen, Esc quits)")
    cli.add_argument("--preview",metavar="FILE.png",help="save one still without Tk")
    cli.add_argument("--time",type=float,default=None,help="start or still time in seconds")
    cli.add_argument("--once",action="store_true",help="pause at the end")
    args = cli.parse_args()
    t = args.time if args.time is not None else (PEAK if args.preview else 0.)
    if not 0<=t<=END:
        cli.error(f"time must be between 0 and {END}")
    if args.preview:
        from PIL import Image
        Image.fromarray(FullFrame(Player(12,24),1080,1920).pixels(t)).save(args.preview)
    else:
        run(t,not args.once,not args.windowed)


if __name__ == "__main__":
    main()

