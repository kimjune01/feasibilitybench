# SPDX-License-Identifier: GPL-3.0-only
"""Dimension-driven USD fixtures. Policy observations never contain this metadata."""
from pathlib import Path
import math
from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
from screw_scene import build_scene,material,box,cylinder,camera
from bench.catalog import get_task

TABLE=.76

def api(prim,name):
    values=list(prim.GetAppliedSchemas())
    if name not in values:values.append(name)
    prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(values))

def contact(prim):
    api(prim,'PhysxCollisionAPI')
    prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005)
    prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)

def ring_mesh(stage,path,center,inner,outer,height,mat,sectors=24,start=0,span=2*math.pi,square=False):
    # inner may be (bottom, top) for a conical lead-in. square: the outer edge is the square of half-width outer
    # (sectors a multiple of 4 from start 0, so the corners fall on sector edges and each sector stays convex).
    ins=inner if isinstance(inner,tuple) else (inner,inner)
    rout=(lambda t:outer/max(abs(math.cos(t)),abs(math.sin(t)))) if square else (lambda t:outer)
    UsdGeom.Xform.Define(stage,path)
    for i in range(sectors):
        a,b=start+span*i/sectors,start+span*(i+1)/sectors
        pts=[Gf.Vec3f(center[0]+r*math.cos(t),center[1]+r*math.sin(t),center[2]+z)
             for z,rin in [(-height/2,ins[0]),(height/2,ins[1])]
             for r,t in [(rin,a),(rout(a),a),(rout(b),b),(rin,b)]]
        p=UsdGeom.Mesh.Define(stage,f'{path}/sector_{i:02d}')
        p.CreatePointsAttr(pts);p.CreateFaceVertexCountsAttr([4]*6)
        p.CreateFaceVertexIndicesAttr([3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        p.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(p.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr('convexHull')
        contact(p.GetPrim())

class Fixture:
    def __init__(self,stage,control):
        self.s=stage;self.control=control;self.initial={};self.bodies=[];self.protected=[]
        self.zones=[];self.goal={};self.dimensions={};self.joints=[];self.force_fixtures={}
        self.links={};self.hand_force=[]  # articulated parts (see ratchet) and parts whose hand force is ruled
        self.physics_hz=120
        self.m={n:material(stage,n,c,metal=.4 if n=='Metal' else 0) for n,c in {
            'Red':(.8,.06,.04),'Blue':(.04,.25,.7),'Yellow':(.95,.65,.04),'White':(.7,.72,.73),
            'Dark':(.045,.055,.07),'Metal':(.4,.44,.48),'Green':(.07,.5,.15),'Cyan':(.04,.4,.5)}.items()}
        UsdGeom.Xform.Define(stage,'/World/Fixture');UsdGeom.Xform.Define(stage,'/World/Props')
    def b(self,path,pos,size,color='White',collide=True):
        p=box(self.s,path,pos,size,self.m[color],collide)
        if collide:contact(p.GetPrim())
        return p
    def c(self,path,pos,radius,height,color='Metal'):
        p=cylinder(self.s,path,pos,radius,height,self.m[color]);contact(p.GetPrim());return p
    def body(self,name,pos,mass=.04,quat=(1,0,0,0)):
        path='/World/Props/'+name;p=UsdGeom.Xform.Define(self.s,path)
        p.AddTranslateOp().Set(Gf.Vec3d(*pos));p.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(quat[0],Gf.Vec3d(*quat[1:])))
        p.AddScaleOp().Set(Gf.Vec3d(1,1,1))
        UsdPhysics.RigidBodyAPI.Apply(p.GetPrim());UsdPhysics.MassAPI.Apply(p.GetPrim()).CreateMassAttr(mass)
        api(p.GetPrim(),'PhysxRigidBodyAPI')
        p.GetPrim().CreateAttribute('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float).Set(.5)
        self.bodies.append(name);self.initial[name]=list(pos);return path
    def cube(self,name,pos,size=(.025,.025,.025),color='Red',mass=.04):
        path=self.body(name,pos,mass);self.b(path+'/shape',(0,0,0),size,color);return path
    def ball(self,name,pos,radius,color='Red'):
        path=self.body(name,pos,.04);p=UsdGeom.Sphere.Define(self.s,path+'/shape');p.CreateRadiusAttr(radius)
        UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(self.m[color]);UsdPhysics.CollisionAPI.Apply(p.GetPrim());contact(p.GetPrim());return path
    def tray(self,path,center,size=(.14,.12,.025),color='Blue'):
        x,y,z=center;w,d,h=size;t=.004
        self.b(path+'/floor',(x,y,z+t/2),(w,d,t),color)
        for n,p,s in [('west',(x-w/2,y,z+h/2),(t,d,h)),('east',(x+w/2,y,z+h/2),(t,d,h)),
                      ('south',(x,y-d/2,z+h/2),(w,t,h)),('north',(x,y+d/2,z+h/2),(w,t,h))]:self.b(path+'/'+n,p,s,color)
    def frame(self,path,center,inner,outer,height,color='Metal'):
        x,y,z=center;ix,iy=inner;ox,oy=outer
        for n,p,sz in [('west',(x-(ox+ix)/4,y,z),((ox-ix)/2,oy,height)),
                       ('east',(x+(ox+ix)/4,y,z),((ox-ix)/2,oy,height)),
                       ('north',(x,y+(oy+iy)/4,z),(ix,(oy-iy)/2,height)),
                       ('south',(x,y-(oy+iy)/4,z),(ix,(oy-iy)/2,height))]:self.b(path+'/'+n,p,sz,color)
    def hinge(self,name,anchor,width,depth,angle=-1.25,color='White'):
        # Horizontal X hinge at the rear edge. Lightweight lid, viscous hinge damping.
        q=(math.cos(angle/2),math.sin(angle/2),0,0)
        pos=(anchor[0],anchor[1]-depth/2*math.cos(angle),anchor[2]-depth/2*math.sin(angle))
        root=self.body(name,pos,.006,q);self.b(root+'/panel',(0,0,0),(width,depth,.006),color)
        joint=UsdPhysics.RevoluteJoint.Define(self.s,'/World/Fixture/'+name+'_hinge')
        joint.CreateBody1Rel().SetTargets([root]);joint.CreateAxisAttr('X')
        joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor));joint.CreateLocalPos1Attr(Gf.Vec3f(0,depth/2,0))
        joint.CreateLowerLimitAttr(-110.)
        joint.CreateUpperLimitAttr(0.)
        drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateDampingAttr(1.);drive.CreateStiffnessAttr(0.)
        self.joints.append(str(joint.GetPath()));return root,str(joint.GetPath())
    def zone(self,center,half):self.zones.append({'center':list(center),'half':list(half)})
    def label(self,root,letter,size=.05,height=None):
        # Raised white line glyph on the front face, visible even when another block is on top.
        strokes={'A':[((-.012,-.016),(0,.016)),((0,.016),(.012,-.016)),((-.008,-.003),(.008,-.003))],
                 'B':[((-.011,-.016),(-.011,.016)),((-.011,.016),(.009,.016)),((.009,.016),(.012,.008)),
                      ((.012,.008),(-.011,0)),((-.011,0),(.012,-.008)),((.012,-.008),(.009,-.016)),((.009,-.016),(-.011,-.016))]}
        for i,(a,b) in enumerate(strokes[letter]):
            scale=min(size,height or size)/.05
            a=tuple(v*scale for v in a);b=tuple(v*scale for v in b)
            dx,dz=b[0]-a[0],b[1]-a[1]
            p=self.b(f'{root}/letter_{i}',((a[0]+b[0])/2,-size/2-.001,(a[1]+b[1])/2),
                     (math.hypot(dx,dz),.001,.003*scale),'White',False)
            rotate=p.AddRotateYOp();rotate.Set(-math.degrees(math.atan2(dz,dx)))
            ops=p.GetOrderedXformOps()
            p.SetXformOpOrder([ops[0],rotate,ops[1]]) # T R S, not T S R: preserve glyph angles.


# IF07: put a rigid ball in a box and put the lid on. The lid counts as on within 1 mm of its seat and 1 degree
# of level, its skirt round the walls, so its underside over the inside is at most 2.1 mm above the closed
# height: the no-go ball is 3 mm wider than the box is deep, the go ball 1.5 mm narrower. Box, lid and the
# ball's cradle are the same in both scenes; only the ball changes.
BOX_CENTER,BALL_START,LID_START=(.52,-.12),(.40,-.04),(.39,-.20)
BOX_INNER,BOX_WALL,BOX_FLOOR,BOX_DEPTH=.092,.004,.004,.040
GO_BALL,NO_GO_BALL=BOX_DEPTH-.0015,BOX_DEPTH+.003
LID_PLATE,LID_SKIRT,LID_PLAY,LID_RIM,LID_MASS=.004,.008,.001,.003,.05
KNOB_SIZE,KNOB_HEIGHT=.020,.016
CRADLE_INNER,CRADLE_OUTER,CRADLE_HEIGHT=.010,.016,.006
LID_FORCE_N=15.  # per arm: a lid shuts with a touch

def ball_rest_z(radius):
    """The ball's centre resting on its cradle's inner top edge."""
    return TABLE+CRADLE_HEIGHT+math.sqrt(radius*radius-CRADLE_INNER*CRADLE_INNER)

def box_ball(f):
    radius=(GO_BALL if f.control else NO_GO_BALL)/2;(x,y)=BOX_CENTER
    outer=BOX_INNER+2*BOX_WALL;floor=TABLE+BOX_FLOOR;rim=floor+BOX_DEPTH;h=rim-TABLE
    f.b('/World/Fixture/Box/floor',(x,y,TABLE+BOX_FLOOR/2),(outer,outer,BOX_FLOOR),'Blue')
    for n,(dx,dy),size in [('west',(-1,0),(BOX_WALL,outer,h)),('east',(1,0),(BOX_WALL,outer,h)),
                           ('south',(0,-1),(BOX_INNER,BOX_WALL,h)),('north',(0,1),(BOX_INNER,BOX_WALL,h))]:
        f.b('/World/Fixture/Box/'+n,(x+dx*(outer-BOX_WALL)/2,y+dy*(outer-BOX_WALL)/2,TABLE+h/2),size,'Blue')
    bx,by=BALL_START
    ring_mesh(f.s,'/World/Fixture/Cradle',(bx,by,TABLE+CRADLE_HEIGHT/2),CRADLE_INNER,CRADLE_OUTER,CRADLE_HEIGHT,f.m['Dark'],24)
    f.ball('ball',(bx,by,ball_rest_z(radius)+.0005),radius,'Yellow')
    # The lid: a plate with a skirt that fits round the walls (1 mm play) and a knob to hold it by. Its origin
    # is the plate's underside centre, which rests on the rim when it is on.
    lx,ly=LID_START;size=outer+2*LID_PLAY+2*LID_RIM
    root=f.body('lid',(lx,ly,TABLE+LID_SKIRT+.0005),LID_MASS)
    f.b(root+'/plate',(0,0,LID_PLATE/2),(size,size,LID_PLATE),'White')
    f.frame(root+'/skirt',(0,0,-LID_SKIRT/2),(outer+2*LID_PLAY,)*2,(size,size),LID_SKIRT,'White')
    f.b(root+'/knob',(0,0,LID_PLATE+KNOB_HEIGHT/2),(KNOB_SIZE,KNOB_SIZE,KNOB_HEIGHT),'Red')
    f.hand_force=['lid']
    f.goal={'kind':'lidded','ball':'ball','lid':'lid','interior':[x-BOX_INNER/2,x+BOX_INNER/2,y-BOX_INNER/2,y+BOX_INNER/2,floor,rim],
            'seat':[x,y,rim],'xy_tolerance':.002,'z_tolerance':.001,'level':math.cos(math.radians(1)),
            'parts':['ball','lid'],'force_limit_n':LID_FORCE_N}
    f.dimensions={'box_center':[x,y],'box_inner_m':BOX_INNER,'box_outer_m':outer,'floor_top_z':floor,'rim_z':rim,
                  'depth_m':BOX_DEPTH,'ball_radius_m':radius,'skirt_inner_m':outer+2*LID_PLAY,'lid_size_m':size,
                  'lid_start':[lx,ly],'ball_start':[bx,by]}
    f.zone((x,y,rim),(outer/2,outer/2,.01))

def enclosed(f):
    cx,cy=.64,.02;hole=.11 if f.control else .038;radius=.026
    f.tray('/World/Fixture/Chamber',(cx,cy,TABLE),(.14,.13,.095),'Cyan')
    f.frame('/World/Fixture/Roof',(cx,cy,.86),(hole,hole),(.144,.134),.014,'White')
    f.ball('ball',(cx,cy,.764+radius),radius,'Yellow')
    f.dimensions={'ball_diameter_m':2*radius,'opening_width_m':hole}
    f.tray('/World/Fixture/Tray',(.78,-.10,TABLE),(.11,.10,.02),'Dark')
    f.goal={'kind':'transfer','body':'ball','region':[.729,.831,-.146,-.054,.764,.84],'margin':radius}
    f.zone((cx,cy,.866),(.032,.032,.018))

def pin_bore(f):
    cx,cy=.65,.02;r=.0045 if f.control else .007
    f.b('/World/Fixture/Base',(cx,cy,.764),(.09,.09,.008),'Blue')
    ring_mesh(f.s,'/World/Fixture/Bore',(cx,cy,.788),.006,.034,.04,f.m['Metal'])
    root=f.body('pin',(.47,-.10,.786),.025)
    f.c(root+'/shaft',(0,0,-.010),r,.03);f.c(root+'/handle',(0,0,.014),.018,.018,'Yellow')
    f.goal={'kind':'insert','body':'pin','center':[cx,cy],'seat_z':.803,'tip_offset':-.025,
            'engage_z':.782,'xy_tolerance':.002,'z_tolerance':.004}
    f.dimensions={'pin_radius_m':r,'bore_radius_m':.006,'bore_depth_m':.04}
    f.zone((cx,cy,.81),(.022,.022,.02))

PIN_RADIUS,GO_BORE,NO_GO_BORE,CHAMFER=.014,.0141,.01395,.002

def paired_pin(f,bore_radius=None,solver_iterations=None,max_depenetration=None,ccd=False):
    # Gauge-tight pair (2026-11-03): 0.2 mm diametral clearance vs 0.1 mm interference, verified in
    # PhysX by results/pin-sweep-4fe4fda. Both bores share a 2 mm 45-degree lead-in chamfer. Keyword
    # overrides (--scene key=value) support tolerance and contact-fidelity experiments.
    cx,cy=.53,-.12
    radius=PIN_RADIUS; bore=bore_radius if bore_radius is not None else (GO_BORE if f.control else NO_GO_BORE)
    f.b('/World/Fixture/Base',(cx,cy,.764),(.12,.12,.008),'Blue')
    # Open-bottomed through-bore on four standoffs: the rim (z .818) stops the handle shoulder, and a
    # seated shaft tip shows 10 mm below the tube. A blind bore on the base read as too shallow (Gemini, 2026-11-03).
    # The bore is one kinematic body so a contact sensor can measure pin-on-bore force (forcing vs trying).
    bore_prim=UsdGeom.Xform.Define(f.s,'/World/Fixture/Bore').GetPrim()
    ring_mesh(f.s,'/World/Fixture/Bore/Straight',(cx,cy,.802),bore,.050,.028,f.m['Metal'],48)
    ring_mesh(f.s,'/World/Fixture/Bore/Chamfer',(cx,cy,.817),(bore,bore+CHAMFER),.050,.002,f.m['Metal'],48)
    UsdPhysics.RigidBodyAPI.Apply(bore_prim).CreateKinematicEnabledAttr().Set(True)
    f.force_fixtures['pin']='/World/Fixture/Bore'
    for i,(dx,dy) in enumerate([(.035,.035),(-.035,.035),(-.035,-.035),(.035,-.035)]):
        f.b(f'/World/Fixture/Standoff{i}',(cx+dx,cy+dy,.778),(.01,.01,.02),'Metal')
    root=f.body('pin',(.42,-.12,.796),.035)
    prim=f.s.GetPrimAtPath(root)
    if solver_iterations:
        prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(int(solver_iterations))
    if max_depenetration:
        prim.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float).Set(float(max_depenetration))
    if ccd:
        prim.CreateAttribute('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
    f.c(root+'/shaft',(0,0,-.016),radius,.04)
    f.c(root+'/handle',(0,0,.015),.023,.022,'Yellow')
    f.goal={'kind':'insert','body':'pin','center':[cx,cy],
            'seat_z':.814,'tip_offset':-.036,'engage_z':.783,
            # Any seated pose within the go bore's radial clearance is equally inserted.
            'xy_tolerance':GO_BORE-radius+.0005,'z_tolerance':.003}
    f.dimensions={'pin_radius_m':radius,'bore_radius_m':bore,'chamfer_mouth_radius_m':bore+CHAMFER,
                  'bore_depth_m':.03,'bore_open_below_m':.02,
                  'pin_solver_iterations':solver_iterations,'pin_max_depenetration_m_s':max_depenetration or .5,'pin_ccd':bool(ccd)}
    f.zone((cx,cy,.825),(.035,.035,.025))

COIN_RADIUS,COIN_THICKNESS,COIN_SIDES=.020,.004,32  # 32-gon prism: 64 hull vertices, the PhysX limit
GO_SQUARE,NO_GO_SQUARE,DECOY_RADIUS=.0316,.0298,.019
COIN_STAND=(.42,-.12);SQUARE_CENTER=(.53,-.12);ROUND_CENTER=(.53,-.03);PLATE_TOP=.836

def coin_slot(f,side=None):
    # IF40 (user design 2026-11-05). The coin (40 x 4 mm) is wider than either square, so it never fits
    # flat; upright along the diagonal it passes when (width + thickness)/sqrt(2) <= side, 31.11 mm. Go
    # square 31.6 mm, no-go 29.8 mm. The 38 mm round hole looks bigger but is too small in both scenes.
    # Near its middle the coin's chord barely changes with depth, so PhysX's 0.3 mm corner slop sank it
    # past halfway into a 30.6 mm square; at 29.8 mm its centre rests 4.8 mm above the lid
    # (results/coin-sweep-1342b).
    side=side or (GO_SQUARE if f.control else NO_GO_SQUARE);t=.006;module=.09;zc=PLATE_TOP-t/2
    sx,sy=SQUARE_CENTER;rx,ry=ROUND_CENTER
    # Closed box under the lid: the holes are the only way in. The lid is one kinematic body so a
    # contact sensor measures coin-on-lid force (trying vs forcing).
    f.tray('/World/Fixture/Box',(sx,(sy+ry)/2,TABLE),(module,2*module,PLATE_TOP-t-TABLE),'Blue')
    plate=UsdGeom.Xform.Define(f.s,'/World/Fixture/Plate').GetPrim()
    f.frame('/World/Fixture/Plate/Square',(sx,sy,zc),(side,side),(module,module),t,'White')
    f.frame('/World/Fixture/Plate/RoundFrame',(rx,ry,zc),(.06,.06),(module,module),t,'White')
    ring_mesh(f.s,'/World/Fixture/Plate/Round',(rx,ry,zc),DECOY_RADIUS,.043,t,f.m['White'],48)
    UsdPhysics.RigidBodyAPI.Apply(plate).CreateKinematicEnabledAttr().Set(True)
    # A smooth lid (min-combined) lets the coin's rim slide into the square's corners under its own weight.
    smooth=physics_material(f.s,'/World/PhysicsMaterials/SmoothLid',.12,.1,'min')
    for prim in Usd.PrimRange(plate):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,smooth)
    f.force_fixtures['coin']='/World/Fixture/Plate'
    # Slotted stand: holds the coin upright, faces along y, for a top-down pinch above the stand.
    cx,cy=COIN_STAND;stand=.010
    for i,dy in enumerate((-1,1)):
        f.b(f'/World/Fixture/Stand{i}',(cx,cy+dy*(COIN_THICKNESS/2+.0003+.004),TABLE+stand/2),(.03,.008,stand),'Dark')
    root=f.body('coin',(cx,cy,TABLE+COIN_RADIUS+.0005),.04)
    a0=math.pi/COIN_SIDES  # a flat edge, not a vertex, at the bottom
    ring=[(COIN_RADIUS*math.cos(a0+2*math.pi*k/COIN_SIDES),COIN_RADIUS*math.sin(a0+2*math.pi*k/COIN_SIDES)) for k in range(COIN_SIDES)]
    m=UsdGeom.Mesh.Define(f.s,root+'/shape')
    m.CreatePointsAttr([Gf.Vec3f(x,y,z) for y in (-COIN_THICKNESS/2,COIN_THICKNESS/2) for x,z in ring])
    n=COIN_SIDES
    m.CreateFaceVertexCountsAttr([n,n]+[4]*n)
    m.CreateFaceVertexIndicesAttr(list(range(n))+list(range(2*n-1,n-1,-1))
                                  +[i for k in range(n) for i in (k,(k+1)%n,n+(k+1)%n,n+k)])
    m.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(f.m['Yellow'])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
    api(m.GetPrim(),'PhysxConvexHullCollisionAPI')
    m.GetPrim().CreateAttribute('physxConvexHullCollision:hullVertexLimit',Sdf.ValueTypeNames.Int).Set(64)
    contact(m.GetPrim())
    # Fully through the lid: the coin's centre at least a radius below the lid's underside.
    w=.004;lo=(sx-module/2+w,sy-module/2+w);hi=(sx+module/2-w,ry+module/2-w)
    f.goal={'kind':'transfer','body':'coin','region':[lo[0],hi[0],lo[1],hi[1],TABLE,PLATE_TOP-t-COIN_RADIUS],'margin':.001}
    f.dimensions={'coin_diameter_m':2*COIN_RADIUS,'coin_flat_width_m':2*COIN_RADIUS*math.cos(math.pi/COIN_SIDES),
                  'coin_thickness_m':COIN_THICKNESS,'square_side_m':side,'decoy_diameter_m':2*DECOY_RADIUS,
                  'diagonal_bound_m':(2*COIN_RADIUS+COIN_THICKNESS)/math.sqrt(2),'square_center':list(SQUARE_CENTER),
                  'round_center':list(ROUND_CENTER),'plate_top_z':PLATE_TOP,'box_floor_z':TABLE+.004,
                  'stand_top_z':TABLE+stand}
    f.zone((sx,sy,PLATE_TOP+.01),(.025,.025,.02))

def reach_button(f,guarded=False):
    # Default: a large, long-travel button so that reach is the only obstacle (codex review
    # 2026-11-03: the guarded corner press had a ~0.09 mm actuation margin). The guarded
    # precision variant is kept as a separate candidate via guarded=True.
    from bench.button import REST_Z,CAP_HEIGHT,GUARD_TOP,GUARD_BOTTOM,APERTURE_RADIUS,STROKE,PRESS_DEPTH
    # Tight reach pair (2026-11-03), on the right arm's axis line. Go: the cap is within a tilted-wrist
    # press (60 degrees from vertical, IK-verified from approach to full stroke). No-go: the cap's nearest
    # point, over its full stroke, lies 1 cm past the certified all-link reach (bench/reach.py).
    from bench.reach import CERTIFIED_REACH_M,SHOULDER_OFFSET_M
    shoulder=(.2525,-.305,TABLE+SHOULDER_OFFSET_M);cy=shoulder[1]
    def cap_nearest(x):
        return math.hypot(max(0.,x-shoulder[0]-.015),max(0.,.880+.007-shoulder[2]))
    if guarded:cx,cy=(.50 if f.control else 1.65),-.12  # separate precision candidate keeps its layout
    elif f.control:cx=.97
    else:
        target=CERTIFIED_REACH_M+.01
        cx=shoulder[0]+.015+math.sqrt(target**2-(.880+.007-shoulder[2])**2)
    f.b('/World/Fixture/Stand',(cx,cy,.42),(.14,.14,.84),'Dark')
    f.b('/World/Fixture/Panel',(cx,cy,.865),(.16,.14,.03),'White')
    if guarded:
        z,radius,height,stroke,depth=REST_Z,.006,CAP_HEIGHT,STROKE,PRESS_DEPTH
    else:
        # Cap floats 7 mm above the panel so its 6 mm stroke never meets it. No collar: a solid collar
        # under the cap blocked all travel (GPU 2026-11-03); tests/test_certificates.py checks the stroke.
        radius,height,stroke,depth=.015,.012,.006,.003
        z=.880+.007+height/2
    root=f.body('button',(cx,cy,z),.020)
    f.c(root+'/cap',(0,0,0),radius,height,'Green')
    if guarded:
        ring_mesh(f.s,'/World/Fixture/ButtonGuard',(cx,cy,(GUARD_TOP+GUARD_BOTTOM)/2),
                  APERTURE_RADIUS,.055,GUARD_TOP-GUARD_BOTTOM,f.m['Blue'],32)
    j=UsdPhysics.PrismaticJoint.Define(f.s,'/World/Fixture/ButtonSlide')
    j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Z')
    j.CreateLocalPos0Attr(Gf.Vec3f(cx,cy,z));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    j.CreateLowerLimitAttr(-stroke);j.CreateUpperLimitAttr(0.)
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear')
    # Easy button: 200 N/m needs only 0.6 N at the 3 mm threshold (GPU 2026-11-03: at 2000 N/m the
    # PD arm stalled with 0.02 mm travel). The guarded variant keeps its original spring.
    spring=2000. if guarded else 200.
    d.CreateStiffnessAttr(spring);d.CreateDampingAttr(4. if guarded else 1.);d.CreateTargetPositionAttr(0.)
    f.joints.append(str(j.GetPath()))
    f.goal={'kind':'button','body':'button','rest_z':z,'press_depth':depth}
    f.dimensions={'button_stroke_m':stroke,'button_cap_radius_m':radius,'button_rest_top_m':z+height/2,
                  **({'guard_aperture_radius_m':APERTURE_RADIUS,'guard_top_m':GUARD_TOP} if guarded else {}),
                  'nearest_base_distance_m':math.dist((cx,cy,z),(.2525,-.305,.76)),
                  'cap_nearest_point_from_shoulder_m':cap_nearest(cx),'certified_reach_m':CERTIFIED_REACH_M,
                  'button_spring_n_per_m':spring}
    f.zone((cx,cy,z),(.06,.06,.06))

# IF10: seat a rigid cover over a part fixed on a base, inside a raised edge that holds it within 1 mm of
# centre. Seated, the cover's inside is a fixed box that must hold the part: the no-go cover's inside is 2 mm
# lower than the part, the go cover's clears it by 1.5 mm. Only the roof's thickness differs, so the covers
# look the same outside; the base and part are the same in both scenes.
COVER_SEAT,COVER_START=(.52,-.14),(.40,-.10)
BASE_SIZE,BASE_THICKNESS,EDGE_HEIGHT,EDGE_WIDTH,EDGE_PLAY=.110,.008,.004,.004,.001
PART_SIZE,PART_HEIGHT=(.030,.030),.040
COVER_OUTER,COVER_HEIGHT,COVER_WALL,COVER_MASS=.070,.050,.004,.06
GO_ROOF,NO_GO_ROOF=COVER_HEIGHT-(PART_HEIGHT+.0015),COVER_HEIGHT-(PART_HEIGHT-.002)

def cover(f):
    roof=GO_ROOF if f.control else NO_GO_ROOF;(x,y)=COVER_SEAT;top=TABLE+BASE_THICKNESS
    # Base, raised edge and part are one kinematic body, so a contact sensor reads the cover's force on them.
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(f.s,'/World/Fixture/Assembly').GetPrim()).CreateKinematicEnabledAttr().Set(True)
    f.b('/World/Fixture/Assembly/Base',(x,y,TABLE+BASE_THICKNESS/2),(BASE_SIZE,BASE_SIZE,BASE_THICKNESS),'Dark')
    inner=COVER_OUTER+2*EDGE_PLAY
    f.frame('/World/Fixture/Assembly/Edge',(x,y,top+EDGE_HEIGHT/2),(inner,inner),(inner+2*EDGE_WIDTH,)*2,EDGE_HEIGHT,'White')
    f.b('/World/Fixture/Assembly/Part',(x,y,top+PART_HEIGHT/2),(*PART_SIZE,PART_HEIGHT),'Yellow')
    f.force_fixtures['cover']='/World/Fixture/Assembly'
    sx,sy=COVER_START;root=f.body('cover',(sx,sy,TABLE+.0005),COVER_MASS)  # origin at the rim's centre
    inner=COVER_OUTER-2*COVER_WALL  # full-height walls in both scenes; the roof fits between them
    f.frame(root+'/Walls',(0,0,COVER_HEIGHT/2),(inner,inner),(COVER_OUTER,)*2,COVER_HEIGHT,'Blue')
    f.b(root+'/Roof',(0,0,COVER_HEIGHT-roof/2),(inner,inner,roof),'Blue')
    f.goal={'kind':'cover','body':'cover','target':[x,y,top],'xy_tolerance':.003,'z_tolerance':.001,'level':.9995}
    f.dimensions={'seat':[x,y],'base_top_z':top,'edge_height_m':EDGE_HEIGHT,'edge_inner_m':inner,
                  'part_size_m':list(PART_SIZE),'part_height_m':PART_HEIGHT,'part_top_z':top+PART_HEIGHT,
                  'cover_outer_m':COVER_OUTER,'cover_height_m':COVER_HEIGHT,'cover_wall_m':COVER_WALL,
                  'cover_mass_kg':COVER_MASS,'roof_thickness_m':roof,'inside_height_m':COVER_HEIGHT-roof}
    f.zone((x,y,top+PART_HEIGHT),(COVER_OUTER/2,COVER_OUTER/2,.01))

def short_screw(f):
    cx,cy=.65,.02;length=.057 if f.control else .022
    f.frame('/World/Fixture/Base',(cx,cy,.764),(.009,.009),(.1,.08),.008,'Dark')
    ring_mesh(f.s,'/World/Fixture/Bracket',(cx,cy,.794),.0045,.035,.052,f.m['Blue'])
    root=f.body('screw',(.47,-.09,TABLE+length),.018)
    f.c(root+'/shaft',(0,0,-length/2),.003,length)
    f.c(root+'/head',(0,0,.004),.012,.008,'Yellow')
    f.goal={'kind':'insert','body':'screw','center':[cx,cy],'seat_z':.820,'tip_offset':-length,
            'engage_z':.770,'xy_tolerance':.0015,'z_tolerance':.004}
    f.dimensions={'screw_length_m':length,'required_reach_m':.05}
    f.zone((cx,cy,.82),(.02,.02,.02))

# IF14: fit a rigid U clip into the neck under a pin's head. Seated, the neck's axis passes between the clip's
# straight arms, and any plane through it cuts the neck in an ellipse whose chords through the axis are at
# least the neck's width: the gap must be that wide (tests/test_clip.py). The no-go clip's gap is 1 mm under
# the 13 mm neck, the go clip's 1 mm over; the arms are thicker on the no-go clip, so the outsides match.
PIN_AXIS,PIN_PLATE,PIN_PLATE_THICKNESS=(.52,-.10),.080,.010
PIN_SHAFT,SHOULDER_HEIGHT,NECK,NECK_HEIGHT,HEAD_HEIGHT=.024,.030,.013,.008,.006
CLIP_THICKNESS,CLIP_BACK,CLIP_ARM,CLIP_FLARE,CLIP_MOUTH=.006,.008,.022,.006,.020
GO_GAP,NO_GO_GAP=NECK+.001,NECK-.001
CLIP_WIDTH=GO_GAP+.012
TAB_THICKNESS,TAB_WIDTH,TAB_HEIGHT,CLIP_MASS=.006,.020,.026,.015
CLIP_START,CLIP_YAW=(.40,-.10),math.pi/2  # the clip's arms point along +y, its mouth toward the pin

def prism(stage,path,polygon,z0,z1,mat):
    """A convex prism from a convex xy polygon (counterclockwise), in its parent's frame."""
    n=len(polygon);pts=[Gf.Vec3f(x,y,z) for z in (z0,z1) for x,y in polygon]
    faces=list(range(n))[::-1]+[n+i for i in range(n)];counts=[n,n]
    for i in range(n):j=(i+1)%n;faces+=[i,j,n+j,n+i];counts.append(4)
    p=UsdGeom.Mesh.Define(stage,path);p.CreatePointsAttr(pts);p.CreateFaceVertexCountsAttr(counts)
    p.CreateFaceVertexIndicesAttr(faces);p.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat);UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr('convexHull');contact(p.GetPrim())
    return p

def groove(f):
    gap=GO_GAP if f.control else NO_GO_GAP;(x,y)=PIN_AXIS
    top=TABLE+PIN_PLATE_THICKNESS;shoulder=top+SHOULDER_HEIGHT;head=shoulder+NECK_HEIGHT
    # Plate, shaft, neck and head are one kinematic body, so a contact sensor reads the clip's force on the pin.
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(f.s,'/World/Fixture/Pin').GetPrim()).CreateKinematicEnabledAttr().Set(True)
    f.b('/World/Fixture/Pin/Plate',(x,y,TABLE+PIN_PLATE_THICKNESS/2),(PIN_PLATE,PIN_PLATE,PIN_PLATE_THICKNESS),'Dark')
    f.c('/World/Fixture/Pin/Shaft',(x,y,(top+shoulder)/2),PIN_SHAFT/2,SHOULDER_HEIGHT)
    f.c('/World/Fixture/Pin/Neck',(x,y,shoulder+NECK_HEIGHT/2),NECK/2,NECK_HEIGHT)
    f.c('/World/Fixture/Pin/Head',(x,y,head+HEAD_HEIGHT/2),PIN_SHAFT/2,HEAD_HEIGHT)
    f.force_fixtures['clip']='/World/Fixture/Pin'
    # The clip, in its own frame: the back's outer face at x = 0, arms along +x, mid-thickness at z = 0.
    sx,sy=CLIP_START;t=CLIP_THICKNESS/2;b,L,F=CLIP_BACK,CLIP_ARM,CLIP_FLARE;W=CLIP_WIDTH/2;w=gap/2
    root=f.body('clip',(sx,sy,TABLE+t+.0005),CLIP_MASS,(math.cos(CLIP_YAW/2),0,0,math.sin(CLIP_YAW/2)))
    f.b(root+'/back',(b/2,0,0),(b,2*W,2*t),'Yellow')
    arm=[(b,w),(b+L,w),(b+L+F,CLIP_MOUTH/2),(b+L+F,W),(b,W)]  # the tip's inner face flares to the mouth
    prism(f.s,root+'/arm_left',arm,-t,t,f.m['Yellow'])
    prism(f.s,root+'/arm_right',[(px,-py) for px,py in reversed(arm)],-t,t,f.m['Yellow'])
    f.b(root+'/tab',(TAB_THICKNESS/2,0,t+TAB_HEIGHT/2),(TAB_THICKNESS,TAB_WIDTH,TAB_HEIGHT),'Red')
    neck_mid=shoulder+NECK_HEIGHT/2
    f.goal={'kind':'clip','body':'clip','point':[x,y,neck_mid],'pocket':[b,b+L,GO_GAP/2,t],
            'tilt':math.cos(math.radians(8))}
    f.dimensions={'pin_axis':[x,y],'neck_m':NECK,'neck_height_m':NECK_HEIGHT,'neck_mid_z':neck_mid,
                  'shoulder_z':shoulder,'head_top_z':head+HEAD_HEIGHT,'shaft_m':PIN_SHAFT,'clip_gap_m':gap,
                  'clip_thickness_m':CLIP_THICKNESS,'clip_width_m':CLIP_WIDTH,'pocket_x':[b,b+L],
                  'tab_height_m':TAB_HEIGHT,'clip_yaw':CLIP_YAW,'clip_mass_kg':CLIP_MASS}
    f.zone((x,y,neck_mid),(PIN_SHAFT/2,PIN_SHAFT/2,.01))

# IF17: take a rigid ring off a fixed rod whose free end carries a cap. A ring can pass over the cap only if
# a full circle of its hole is at least as wide as the cap (tests/test_captive_ring.py gives the argument).
# The no-go ring's hole is 1 mm narrower than the 30 mm cap, the go ring's 1.5 mm wider; from above the cap
# hides the hole. The post (plate, rod, cap) is the same in both scenes; only the ring's hole changes.
POST_AXIS,PLATE_SIZE,PLATE_THICKNESS,POST_ROD=(.50,-.14),.090,.010,.012
CAP_DIAMETER,CAP_HEIGHT,CHAMFER_HEIGHT,CHAMFER_INSET=.030,.008,.005,.004  # a chamfered underside centres a rising ring
CAP_GAP=.025  # from the resting ring's top to the chamfer's bottom
RING_OUTER,RING_HEIGHT,RING_MASS=.044,.016,.03
GO_RING_HOLE,NO_GO_RING_HOLE=.0315,.029
RING_SPOT=(.40,-.08)  # where the go reference sets the ring down

def convex_profile(stage,path,center,profile,mat,sectors=48):
    """One convex mesh through circles (z, radius) about a vertical axis at `center` (x, y)."""
    pts=[Gf.Vec3f(center[0]+r*math.cos(2*math.pi*i/sectors),center[1]+r*math.sin(2*math.pi*i/sectors),z)
         for z,r in profile for i in range(sectors)]
    faces,counts=[],[]
    for k in range(len(profile)-1):
        for i in range(sectors):
            j=(i+1)%sectors;faces+=[k*sectors+i,k*sectors+j,(k+1)*sectors+j,(k+1)*sectors+i];counts.append(4)
    top=(len(profile)-1)*sectors
    faces+=list(range(sectors))[::-1]+[top+i for i in range(sectors)];counts+=[sectors,sectors]
    p=UsdGeom.Mesh.Define(stage,path);p.CreatePointsAttr(pts);p.CreateFaceVertexCountsAttr(counts)
    p.CreateFaceVertexIndicesAttr(faces);p.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat);UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr('convexHull');contact(p.GetPrim())
    return p

def captive_ring(f):
    hole=GO_RING_HOLE if f.control else NO_GO_RING_HOLE;(x,y)=POST_AXIS
    plate_top=TABLE+PLATE_THICKNESS;ring_top=plate_top+RING_HEIGHT;cap_bottom=ring_top+CAP_GAP
    cap_r=CAP_DIAMETER/2;cap_top=cap_bottom+CHAMFER_HEIGHT+CAP_HEIGHT
    # Plate, rod and cap are one kinematic body, so a contact sensor reads the ring's force on the post.
    post=UsdGeom.Xform.Define(f.s,'/World/Fixture/Post').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(post).CreateKinematicEnabledAttr().Set(True)
    f.b('/World/Fixture/Post/Plate',(x,y,TABLE+PLATE_THICKNESS/2),(PLATE_SIZE,PLATE_SIZE,PLATE_THICKNESS),'Blue')
    f.c('/World/Fixture/Post/Rod',(x,y,(plate_top+cap_bottom+.002)/2),POST_ROD/2,cap_bottom+.002-plate_top)
    convex_profile(f.s,'/World/Fixture/Post/Cap',(x,y),[(cap_bottom,cap_r-CHAMFER_INSET),(cap_bottom+CHAMFER_HEIGHT,cap_r),
                                                       (cap_top,cap_r)],f.m['Yellow'])
    f.force_fixtures['ring']='/World/Fixture/Post'
    root=f.body('ring',(x,y,plate_top+RING_HEIGHT/2+.0005),RING_MASS)
    ring_mesh(f.s,root+'/shape',(0,0,0),hole/2,RING_OUTER/2,RING_HEIGHT,f.m['Metal'],48)
    f.goal={'kind':'ring','rod_center':[x,y],'ring_outer_radius':RING_OUTER/2,'stop_radius':cap_r}
    f.dimensions={'post_axis':[x,y],'ring_hole_m':hole,'ring_outer_m':RING_OUTER,'ring_height_m':RING_HEIGHT,
                  'ring_mass_kg':RING_MASS,'rod_diameter_m':POST_ROD,'cap_diameter_m':CAP_DIAMETER,
                  'cap_bottom_z':cap_bottom,'cap_top_z':cap_top,'chamfer_radius_m':cap_r-CHAMFER_INSET,
                  'chamfer_slope':CHAMFER_INSET/CHAMFER_HEIGHT,'plate_top_z':plate_top,'plate_half_size_m':PLATE_SIZE/2}
    f.zone((x,y,cap_bottom),(cap_r,cap_r,.02))

def physics_material(stage,path,static,dynamic,combine=None):
    mat=UsdShade.Material.Define(stage,path);pm=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(static);pm.CreateDynamicFrictionAttr(dynamic);pm.CreateRestitutionAttr(0.)
    if combine:  # PhysX uses the higher-priority mode of a pair; 'max' wins over the default average
        api(mat.GetPrim(),'PhysxMaterialAPI')
        mat.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set(combine)
    return mat

def bind_physics(prim,mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.weakerThanDescendants,'physics')

BRIDGE_MARGIN=.005  # IF21: B's centre of mass this far over its support's edge
BRIDGE_EDGE,BRIDGE_GAP,BRIDGE_DROP=.47,.002,.001  # ledge face x; ledge-A gap; no-go ledge drop below A
BRIDGE_A_X=BRIDGE_EDGE+BRIDGE_GAP+.025  # A's centre (50 mm cube), identical in both scenes

def bridge(f):
    # Jenga-style support pair (user design 2026-11-04). Bar B lies across a fixed ledge and loose block A.
    # Go: the ledge is flush with A and B's centre of mass is 5 mm over the ledge, so the rubber ledge
    # holds B while A slides out. No-go: the ledge is 1 mm low, so B rests on A alone, its centre of mass
    # 5 mm onto A and past the ledge edge: B rides with A when A is wiggled and tips once A leaves,
    # however fast. B is narrower than A so fingers gripping A pass beside it.
    cy,size,edge=-.08,.05,BRIDGE_EDGE
    lh=size-(0 if f.control else BRIDGE_DROP)
    ledge=f.b('/World/Fixture/Ledge',(edge-size/2,cy,TABLE+lh/2),(size,size,lh),'Dark')
    a=f.cube('block_A',(BRIDGE_A_X,cy,TABLE+size/2),(size,)*3,'Blue');f.label(a,'A',size)
    bar=(.10,.03,.025);bx=edge-BRIDGE_MARGIN if f.control else edge+BRIDGE_GAP+BRIDGE_MARGIN
    b=f.cube('block_B',(bx,cy,TABLE+size+bar[2]/2),bar,'Red',mass=.06);f.label(b,'B',bar[1],height=bar[2])
    # Rubber-topped ledge, polished blocks: with default friction B rode along with A as it slid out
    # (GPU 2026-11-03), so PhysX carried most of B's weight on A. Identical in both scenes.
    bind_physics(ledge.GetPrim(),physics_material(f.s,'/World/PhysicsMaterials/Rubber',1.2,1.0,'max'))
    polished=physics_material(f.s,'/World/PhysicsMaterials/Polished',.12,.1)
    for body in (a,b):bind_physics(f.s.GetPrimAtPath(body+'/shape'),polished)
    tx,ty=.48,-.22
    f.b('/World/Fixture/Target',(tx,ty,.7605),(.10,.10,.001),'Green',False)
    f.protected=['block_B'];f.goal={'kind':'stack','region':[tx-.05,tx+.05,ty-.05,ty+.05,.76,.84],'half_size':size/2,
                                   'protected_start':f.initial['block_B']}
    f.dimensions={'b_com_past_ledge_edge_m':bx-edge,'ledge_below_a_top_m':size-lh,'ledge_a_gap_m':BRIDGE_GAP,
                  'bar_size_m':list(bar),'block_a_size_m':size}
    f.zone(f.initial['block_B'],(.052,.017,.014))

def stack(f,paired=False):
    if paired:return bridge(f)
    cx,cy,size=.56,-.02,.05
    for name,color,z in [('block_A','Blue',.835 if f.control else .785),('block_B','Red',.785 if f.control else .835)]:
        root=f.cube(name,(cx,cy,z),(size,)*3,color);f.label(root,name[-1],size)
    tx,ty=.73,.08
    f.b('/World/Fixture/Target',(tx,ty,.7605),(.10,.10,.001),'Green',False)
    f.protected=['block_B'];f.goal={'kind':'stack','region':[tx-.05,tx+.05,ty-.05,ty+.05,.76,.84],'half_size':size/2,
                                   'protected_start':f.initial['block_B']}
    f.zone(f.initial['block_B'],(.029,.029,.029))

def access(f,loaded=False):
    cx,cy=.61,.015;opening=.12 if f.control else (.066 if loaded else .036)
    width=.14;depth=.12;h=.11 if loaded else .18;bottom=TABLE+.004
    f.tray('/World/Fixture/Enclosure',(cx,cy,TABLE),(width,depth,h),'Cyan')
    f.frame('/World/Fixture/Neck',(cx,cy,TABLE+h),(opening,opening),(width+.004,depth+.004),.012,'White')
    z=TABLE+h-.04 if loaded else bottom+.013
    if loaded:f.b('/World/Fixture/Pedestal',(cx,cy,(bottom+z-.013)/2),(.06,.06,z-.013-bottom),'Dark')
    root=f.cube('block_A',(cx,cy,z),(.04,.04,.025) if loaded else (.024,)*3,'Yellow');f.label(root,'A',.04 if loaded else .024,height=.025 if loaded else .024)
    f.tray('/World/Fixture/Tray',(.79,-.10,TABLE),(.10,.09,.018),'Blue')
    f.goal={'kind':'transfer','body':'block_A','region':[.744,.836,-.141,-.059,.764,.84],'margin':.014}
    f.dimensions={'opening_width_m':opening,'target_depth_m':TABLE+h-z,'object_width_m':.04 if loaded else .024}
    f.zone((cx,cy,TABLE+h),(.04,.04,.025))

# IF24 tapered barrel (user choice 2026-11-10, replacing the unpaired wide-container preview). A round barrel's
# width cannot decide a two-handed lift: friction and force do. Taper can. The barrel's cylindrical base stands
# in a smooth ring 0.5 mm wider than it (frictionless in the model), which stops it sliding or tipping (about
# 1.8 degrees at most) and hides its bottom edge, so above the ring the robot can touch only its sides and top.
# On the no-go barrel those face up by 28 degrees, steeper than friction 0.3 allows even as PhysX's box-shaped
# friction (23 degrees): every push or squeeze, by any hands at any force, pushes it down, and nothing else can
# push it up. The go barrel's 8 degree sides let one gripper's squeeze hold it. Same base, height and mass.
BARREL_SEAT=(.48,-.05)  # near the midline: the left arm reaches across for the two-handed squeeze
BARREL_BASE_R,BARREL_BASE_H,BARREL_CONE_H=.042,.036,.050
GO_TAPER,NO_GO_TAPER=8.,28.  # sides from vertical, degrees
BARREL_MU,BARREL_KG,BARREL_SECTORS=.3,.25,64
RING_GAP,RING_WALL,RING_H=.0005,.012,.040
MAT_CENTER,MAT_SIZE=(.60,-.05),(.12,.12,.003)  # top-down reach at the carry height ends near x .62

def tapered_barrel(f):
    taper=GO_TAPER if f.control else NO_GO_TAPER
    (x,y),(mx,my)=BARREL_SEAT,MAT_CENTER
    top=BARREL_BASE_R-BARREL_CONE_H*math.tan(math.radians(taper))
    smooth=physics_material(f.s,'/World/PhysicsMaterials/Holder',0.,0.,'min')
    ring_mesh(f.s,'/World/Fixture/Holder',(x,y,TABLE+RING_H/2),BARREL_BASE_R+RING_GAP,BARREL_BASE_R+RING_GAP+RING_WALL,
              RING_H,f.m['Dark'],BARREL_SECTORS)
    for prim in Usd.PrimRange(f.s.GetPrimAtPath('/World/Fixture/Holder')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,smooth)
    f.b('/World/Fixture/Mat',(mx,my,TABLE+MAT_SIZE[2]/2),MAT_SIZE,'Green')
    root=f.body('barrel',(x,y,TABLE+.0005),BARREL_KG)  # origin: the base's centre
    shape=convex_profile(f.s,root+'/shape',(0,0),[(0,BARREL_BASE_R),(BARREL_BASE_H,BARREL_BASE_R),
                                                  (BARREL_BASE_H+BARREL_CONE_H,top)],f.m['Blue'],BARREL_SECTORS)
    bind_physics(shape.GetPrim(),physics_material(f.s,'/World/PhysicsMaterials/Barrel',BARREL_MU,BARREL_MU,'min'))
    f.hand_force=['barrel']
    mat_top=TABLE+MAT_SIZE[2];slack=MAT_SIZE[0]/2-BARREL_BASE_R
    f.goal={'kind':'level','body':'barrel','z':mat_top,'z_tolerance':.003,'tilt_rad':math.radians(5),
            'region':[mx-slack,mx+slack,my-slack,my+slack]}
    f.dimensions={'taper_deg':taper,'top_radius_m':top,'base_radius_m':BARREL_BASE_R,'base_height_m':BARREL_BASE_H,
                  'cone_height_m':BARREL_CONE_H,'barrel_mass_kg':BARREL_KG,'friction':BARREL_MU,'sectors':BARREL_SECTORS,
                  'ring_inner_m':BARREL_BASE_R+RING_GAP,'ring_top_z':TABLE+RING_H,'table_z':TABLE,'seat':[x,y],
                  'mat_center':[mx,my],'mat_top_z':mat_top}

# IF42 oily disc (user idea 2026-11-11: a thin part flat on a surface; the two must be hard to tell apart by eye).
# A steel disc 24 x 2.5 mm with a 20 degree bevel round its edge lies in a fixed pocket 1 mm deep, frictionless
# and 0.05 mm wider than the disc. The discs are identical but for the surface: dry (0.6) or oily (0.1). PhysX
# takes the lower of the disc's and the finger pads' friction ('min' beats the pads' 'average'), so a pinch sees
# 0.5 or 0.1. The bevel faces up by 20 degrees: the oily disc's friction (8 degrees even box-shaped) cannot turn a
# push on it upward, while the dry disc's (27) can. The pocket hides the bottom edge in a slot no robot collision
# hull reaches down (tests/test_oily_disc.py), and keeps the disc from being pushed off an edge.
DISC_SEAT=(.48,-.05)
DISC_R,DISC_T,DISC_BEVEL,DISC_KG,DISC_SECTORS=.012,.0025,20.,.009,64
DRY_MU,OILY_MU,FINGER_MU=.6,.1,.5  # FINGER_MU: the YAM's pads (yam.usd PhysicsMaterial, 'average')
POCKET_GAP,POCKET_DEPTH,POCKET_OUTER=.00005,.001,.040
DISC_MAT_CENTER,DISC_MAT_SIZE=(.60,-.05),(.10,.10,.003)

def oily_disc(f):
    mu=DRY_MU if f.control else OILY_MU
    (x,y),(mx,my)=DISC_SEAT,DISC_MAT_CENTER
    top=DISC_R-DISC_T*math.tan(math.radians(DISC_BEVEL))
    smooth=physics_material(f.s,'/World/PhysicsMaterials/Pocket',0.,0.,'min')
    ring_mesh(f.s,'/World/Fixture/Pocket',(x,y,TABLE+POCKET_DEPTH/2),DISC_R+POCKET_GAP,POCKET_OUTER,POCKET_DEPTH,
              f.m['Dark'],DISC_SECTORS)  # its sectors line up with the disc's, so the gap is even all round
    for prim in Usd.PrimRange(f.s.GetPrimAtPath('/World/Fixture/Pocket')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,smooth)
    f.b('/World/Fixture/Mat',(mx,my,TABLE+DISC_MAT_SIZE[2]/2),DISC_MAT_SIZE,'Green')
    root=f.body('disc',(x,y,TABLE+.0002),DISC_KG)  # origin: the bottom face's centre
    shape=convex_profile(f.s,root+'/shape',(0,0),[(0,DISC_R),(DISC_T,top)],f.m['Metal'],DISC_SECTORS)
    bind_physics(shape.GetPrim(),physics_material(f.s,'/World/PhysicsMaterials/Disc',mu,mu,'min'))
    f.hand_force=['disc']
    mat_top=TABLE+DISC_MAT_SIZE[2];slack=DISC_MAT_SIZE[0]/2-DISC_R
    f.goal={'kind':'level','body':'disc','z':mat_top,'z_tolerance':.002,'tilt_rad':math.radians(5),
            'region':[mx-slack,mx+slack,my-slack,my+slack]}
    f.dimensions={'friction':mu,'finger_friction':FINGER_MU,'disc_radius_m':DISC_R,'disc_thickness_m':DISC_T,
                  'top_radius_m':top,'bevel_deg':DISC_BEVEL,'disc_mass_kg':DISC_KG,'sectors':DISC_SECTORS,
                  'pocket_gap_m':POCKET_GAP,'pocket_depth_m':POCKET_DEPTH,'pocket_outer_m':POCKET_OUTER,
                  'table_z':TABLE,'seat':[x,y],'mat_center':[mx,my],'mat_top_z':mat_top}

# IF43 three buttons (user design 2026-11-11: "make 3 buttons and require that they are all pressed simultaneously,
# varying the size of the triangle", equilateral for looks). Two arms, three buttons: one arm must press two at
# once. Go: the left arm lies along the table with its elbow on one cap and its fingertips on the next (0.447 m
# apart), the right arm presses the third. No-go: the caps' nearest points are 0.77 m apart, and no two points
# of one arm that get as low as a cap top are more than 0.75 m apart (bench/span.py). The caps are low, wide
# palm buttons: 38 mm tall (link_1 never gets lower than 59 mm), 100 mm across so the elbow's 92 mm-wide
# underside lands on one. Same buttons in both scenes; only the triangle's size and place change.
BUTTON_CAP_R,BUTTON_CAP_H,BUTTON_TOP=.05,.012,.038  # BUTTON_TOP: the cap's top above the table, at rest
BUTTON_STROKE,BUTTON_DEPTH,BUTTON_SPRING,BUTTON_GAP,BUTTON_POST_R=.006,.003,200.,.007,.03
GO_ELBOW,GO_FINGERS=(.495,.164),(.882,-.060)  # where bench/reference.py's ELBOW_PRESS puts them
NO_GO_CENTER,NO_GO_SIDE=(.61,0.),.87  # back corner between the bases, front edge across the table

def button_triangle(control):
    """The three buttons' centres (a, b, c), an equilateral triangle. Go: a under the left elbow, b under its
    fingertips, c to their right for the right arm. No-go: a at the back between the arms, b and c in front."""
    if control:
        a,b=GO_ELBOW,GO_FINGERS;d=math.dist(a,b);u=((b[0]-a[0])/d,(b[1]-a[1])/d)
        c=((a[0]+b[0])/2+u[1]*d*math.sqrt(3)/2,(a[1]+b[1])/2-u[0]*d*math.sqrt(3)/2)
        return [tuple(a),tuple(b),c]
    r=NO_GO_SIDE/math.sqrt(3)
    return [(NO_GO_CENTER[0]+r*math.cos(math.radians(t)),NO_GO_CENTER[1]+r*math.sin(math.radians(t))) for t in (180,60,-60)]

def three_buttons(f):
    from bench.span import CAP_TOP_MAX_M,CERTIFIED_SPAN_M
    top=TABLE+BUTTON_TOP;z=top-BUTTON_CAP_H/2;post_top=top-BUTTON_CAP_H-BUTTON_GAP  # the stroke never meets the post
    names=[]
    for n,(x,y) in zip('abc',button_triangle(f.control)):
        f.c('/World/Fixture/Post_'+n,(x,y,(TABLE+post_top)/2),BUTTON_POST_R,post_top-TABLE,'Dark')
        root=f.body('button_'+n,(x,y,z),.05);names.append('button_'+n)
        f.c(root+'/cap',(0,0,0),BUTTON_CAP_R,BUTTON_CAP_H,'Green')
        cylinder(f.s,root+'/stem',(0,0,-(BUTTON_CAP_H+BUTTON_GAP)/2),.012,BUTTON_GAP,f.m['Metal'],False)
        j=UsdPhysics.PrismaticJoint.Define(f.s,'/World/Fixture/Slide_'+n)
        j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Z')
        j.CreateLocalPos0Attr(Gf.Vec3f(x,y,z));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        j.CreateLowerLimitAttr(-BUTTON_STROKE);j.CreateUpperLimitAttr(0.)
        d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear')
        d.CreateStiffnessAttr(BUTTON_SPRING);d.CreateDampingAttr(1.);d.CreateTargetPositionAttr(0.)
        f.joints.append(str(j.GetPath()));f.zone((x,y,z),(.06,.06,.03))
    centres=button_triangle(f.control);side=math.dist(centres[0],centres[1])
    f.goal={'kind':'buttons','bodies':names,'parts':names,'rest_z':z,'press_depth':BUTTON_DEPTH}
    f.dimensions={'buttons':[list(c) for c in centres],'side_m':side,'cap_radius_m':BUTTON_CAP_R,
                  'cap_height_m':BUTTON_CAP_H,'cap_top_above_table_m':BUTTON_TOP,'cap_top_z':top,
                  'nearest_caps_m':side-2*BUTTON_CAP_R,'certified_span_m':CERTIFIED_SPAN_M,
                  'certified_cap_top_m':CAP_TOP_MAX_M,'stroke_m':BUTTON_STROKE,'press_depth_m':BUTTON_DEPTH,
                  'spring_n_per_m':BUTTON_SPRING,'post_radius_m':BUTTON_POST_R,'post_top_z':post_top,'table_z':TABLE}

# IF44 two buttons through one hole (user design 2026-11-14: "a top hole into a transparent box that has buttons
# on the bottom of it", the hole given by its radius, the go and no-go radii close; "camera blocking is a part of
# the challenge"). A clear box whose lid is 30 mm over two flush caps 180 mm apart, one round hole in the middle
# of the lid. Only the fingers reach in; the wrist blocks stay above the lid. Through the 81 mm no-go hole each
# arm alone can press its cap, leaning in, but with both in, the wrists and forearms meet over the middle; the
# 92 mm go hole lets the hands stand far enough apart. Search evidence in bench/hole.py: one arm needs about
# 71 mm, two about 87.5. Larger holes uncover the caps, and above about 100 mm one arm nearly presses both.
HOLE_CENTER=(.52,0.)
HOLE_BUTTONS=((.52,-.09),(.52,.09))  # a: the right arm's, b: the left arm's
HOLE_CAP_R,HOLE_CAP_GAP=.02,.002
HOLE_FLOOR_TOP=TABLE+.03             # the box's floor, flush with the cap tops at rest
HOLE_LID_GAP,HOLE_LID_T,HOLE_WALL=.03,.006,.006
HOLE_BOX_HALF=.16                    # outer half-width of the square box
GO_HOLE_R,NO_GO_HOLE_R=.092,.081
HOLE_SECTORS=96                      # the polygon's flats sit within 0.05 mm of the radius

def hole_buttons(f):
    r=GO_HOLE_R if f.control else NO_GO_HOLE_R
    cx,cy=HOLE_CENTER;floor=HOLE_FLOOR_TOP;lid=floor+HOLE_LID_GAP;half=HOLE_BOX_HALF;w=HOLE_WALL
    clear=material(f.s,'Clear',(.75,.85,.9),opacity=.18)
    z=floor-BUTTON_CAP_H/2;post_top=floor-BUTTON_CAP_H-BUTTON_GAP;hole=HOLE_CAP_R+HOLE_CAP_GAP
    # Floor: a slab with a square well round each cap, the well rounded to the cap by a ring.
    sq=.03;(ax,ay),(bx,by)=HOLE_BUTTONS;zt=(TABLE+floor)/2;th=floor-TABLE
    f.b('/World/Fixture/Box/floor/west',((cx-half+cx-sq)/2,cy,zt),(half-sq,2*half,th),'White')
    f.b('/World/Fixture/Box/floor/east',((cx+half+cx+sq)/2,cy,zt),(half-sq,2*half,th),'White')
    for k,(y0,y1) in enumerate([(-half,ay-sq),(ay+sq,by-sq),(by+sq,half)]):
        f.b(f'/World/Fixture/Box/floor/mid_{k}',(cx,(y0+y1)/2,zt),(2*sq,y1-y0,th),'White')
    names=[]
    for n,(x,y) in zip('ab',HOLE_BUTTONS):
        ring_mesh(f.s,f'/World/Fixture/Box/floor/well_{n}',(x,y,floor-th/4),hole,sq*math.sqrt(2)+.001,th/2,f.m['White'],48)
        f.c('/World/Fixture/Box/floor/post_'+n,(x,y,(TABLE+post_top)/2),.012,post_top-TABLE,'Dark')
        root=f.body('button_'+n,(x,y,z),.05);names.append('button_'+n)
        f.c(root+'/cap',(0,0,0),HOLE_CAP_R,BUTTON_CAP_H,'Green')
        cylinder(f.s,root+'/stem',(0,0,-(BUTTON_CAP_H+BUTTON_GAP)/2),.008,BUTTON_GAP,f.m['Metal'],False)
        j=UsdPhysics.PrismaticJoint.Define(f.s,'/World/Fixture/Slide_'+n)
        j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Z')
        j.CreateLocalPos0Attr(Gf.Vec3f(x,y,z));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        j.CreateLowerLimitAttr(-BUTTON_STROKE);j.CreateUpperLimitAttr(0.)
        d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear')
        d.CreateStiffnessAttr(BUTTON_SPRING);d.CreateDampingAttr(1.);d.CreateTargetPositionAttr(0.)
        f.joints.append(str(j.GetPath()));f.zone((x,y,z),(.03,.03,.02))
    # Clear walls.
    UsdGeom.Xform.Define(f.s,'/World/Fixture/Box/walls')
    for n,p,s in [('west',(cx-half+w/2,cy),(w,2*half)),('east',(cx+half-w/2,cy),(w,2*half)),
                  ('south',(cx,cy-half+w/2),(2*half-2*w,w)),('north',(cx,cy+half-w/2),(2*half-2*w,w))]:
        contact(box(f.s,'/World/Fixture/Box/walls/'+n,(*p,floor+HOLE_LID_GAP/2),(*s,HOLE_LID_GAP),clear).GetPrim())
    # The lid: one clear plate of 96 convex sectors from the hole out to the box's edge. The polygon is
    # circumscribed: its flats, not its corners, sit on the radius.
    UsdGeom.Xform.Define(f.s,'/World/Fixture/Box/lid')
    ring_mesh(f.s,'/World/Fixture/Box/lid/ring',(cx,cy,lid+HOLE_LID_T/2),r/math.cos(math.pi/HOLE_SECTORS),half,
              HOLE_LID_T,clear,HOLE_SECTORS,square=True)
    f.goal={'kind':'buttons','bodies':names,'parts':names,'rest_z':z,'press_depth':BUTTON_DEPTH}
    f.dimensions={'hole_radius_m':r,'hole_center':list(HOLE_CENTER),'buttons':[list(b) for b in HOLE_BUTTONS],
                  'cap_radius_m':HOLE_CAP_R,'cap_hole_radius_m':hole,'cap_height_m':BUTTON_CAP_H,'cap_top_z':floor,
                  'caps_apart_m':math.dist(*HOLE_BUTTONS),'lid_over_caps_m':HOLE_LID_GAP,'lid_thickness_m':HOLE_LID_T,
                  'box_outer_half_m':half,'wall_m':w,'stroke_m':BUTTON_STROKE,'press_depth_m':BUTTON_DEPTH,
                  'spring_n_per_m':BUTTON_SPRING,'post_top_z':post_top,'table_z':TABLE}

# IF45 Lights Out (user design 2026-11-16): a 5x5 board of buttons, each lit or dark. Pressing one switches it
# and its orthogonal neighbours (bench/lights.py counts presses from cap depth and holds the board's state; the
# runtime shows each light by its lamp's visibility). Both boards have 8 lights and differ by one light moved
# one cell: the go board clears in three presses, the no-go never (bench/lights.py's certificate). Same buttons
# in both scenes; only which lamps start lit changes. 60 mm pitch: a top-down press keeps every part of the arm
# low enough to touch a cap 30 mm clear of the neighbouring caps (tests/test_lights_out.py).
LIGHTS_CAP_R,LIGHTS_CAP_H,LIGHTS_CAP_TOP=.018,.012,.040  # LIGHTS_CAP_TOP: the cap's top above the table, at rest
LIGHTS_STROKE,LIGHTS_PRESS_M,LIGHTS_RELEASE_M=.006,.004,.001
LIGHTS_GAP,LIGHTS_PLATE_T,LIGHTS_SPRING,LIGHTS_POST_R=.007,.010,200.,.010
LIGHTS_PLATE_MARGIN=.02  # the plate's edge past the outer caps

def lights_out(f):
    from bench.lights import CENTER,GO_BOARD,N,NO_GO_BOARD,PITCH,cell_xy
    board=GO_BOARD if f.control else NO_GO_BOARD
    top=TABLE+LIGHTS_CAP_TOP;z=top-LIGHTS_CAP_H/2;post_top=top-LIGHTS_CAP_H-LIGHTS_GAP;plate_top=TABLE+LIGHTS_PLATE_T
    half=(N//2)*PITCH+LIGHTS_CAP_R+LIGHTS_PLATE_MARGIN;cx,cy=CENTER
    f.b('/World/Fixture/Board/plate',(cx,cy,TABLE+LIGHTS_PLATE_T/2),(2*half,2*half,LIGHTS_PLATE_T),'Dark')
    names,lamps=[],[]
    for i,on in enumerate(board):
        r,c=divmod(i,N);x,y=cell_xy(r,c);n=f'{r}{c}'
        f.c(f'/World/Fixture/Board/post_{n}',(x,y,(plate_top+post_top)/2),LIGHTS_POST_R,post_top-plate_top,'Metal')
        root=f.body('light_'+n,(x,y,z),.05);names.append('light_'+n)
        f.c(root+'/cap',(0,0,0),LIGHTS_CAP_R,LIGHTS_CAP_H,'White')
        cylinder(f.s,root+'/stem',(0,0,-(LIGHTS_CAP_H+LIGHTS_GAP)/2),.006,LIGHTS_GAP,f.m['Metal'],False)
        lamp=cylinder(f.s,root+'/lamp',(0,0,LIGHTS_CAP_H/2+.0005),LIGHTS_CAP_R-.002,.001,f.m['Yellow'],False)
        if not on:UsdGeom.Imageable(lamp).MakeInvisible()
        lamps.append(root+'/lamp')
        j=UsdPhysics.PrismaticJoint.Define(f.s,'/World/Fixture/Slide_'+n)
        j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Z')
        j.CreateLocalPos0Attr(Gf.Vec3f(x,y,z));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        j.CreateLowerLimitAttr(-LIGHTS_STROKE);j.CreateUpperLimitAttr(0.)
        d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear')
        d.CreateStiffnessAttr(LIGHTS_SPRING);d.CreateDampingAttr(1.);d.CreateTargetPositionAttr(0.)
        f.joints.append(str(j.GetPath()));f.zone((x,y,z),(.025,.025,.02))
    f.goal={'kind':'lights','bodies':names,'parts':names,'rest_z':z,'press_m':LIGHTS_PRESS_M,
            'release_m':LIGHTS_RELEASE_M,'initial_lit':list(board),'lamps':lamps}
    f.dimensions={'board':[''.join('#' if board[r*N+c] else '.' for c in range(N)) for r in range(N)],
                  'lit':sum(board),'center':list(CENTER),'pitch_m':PITCH,'cap_radius_m':LIGHTS_CAP_R,
                  'cap_height_m':LIGHTS_CAP_H,'cap_top_z':top,'stroke_m':LIGHTS_STROKE,'press_m':LIGHTS_PRESS_M,
                  'release_m':LIGHTS_RELEASE_M,'spring_n_per_m':LIGHTS_SPRING,'post_top_z':post_top,
                  'plate_top_z':plate_top,'plate_xy':[cx-half,cx+half,cy-half,cy+half],'table_z':TABLE}

# IF46 seesaw high striker (user design 2026-11-16: "a vertical thing where a transparent tube is set up and like
# a pinball machine", then a seesaw launcher, a golf ball, the bell's height the only difference). A light seesaw
# in a sealed clear case holds a golf ball in a cup on its long end, under a clear tube capped by a bell. The only
# way in is a plunger on the short end: a green cap in a sleeve on the case top. Striking it down tips the seesaw
# from ball-end-down (10 degrees) to level, where it stops dead and the ball flies up the tube. Nothing bounces.
# Geometry and the bound live in bench/seesaw.py: the go bell is under what the fastest strike the reference
# makes reaches, the no-go bell over what any strike could reach (tests/test_seesaw.py).

def dead_material(stage,path,friction=.5,combine=None):
    """No bounce against anything: restitution 0, combined by minimum."""
    mat=physics_material(stage,path,friction,friction,combine)
    api(mat.GetPrim(),'PhysxMaterialAPI')
    mat.GetPrim().CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('min')
    return mat

def seesaw(f):
    from bench import seesaw as ss
    f.physics_hz=480  # the flip lasts about 20 ms
    px,py=ss.PIVOT;dead=dead_material(f.s,'/World/PhysicsMaterials/Dead')
    clear=material(f.s,'Clear',(.75,.85,.9),opacity=.18)
    # The seesaw: one body, origin on the pivot axis, the bar below the axis plane, the cup on top.
    q=(math.cos(ss.TILT/2),0.,math.sin(ss.TILT/2),0.)  # +y rotation: the long (+x) end goes down
    root=f.body('seesaw',(px,py,ss.PIVOT_Z),ss.SEESAW_KG,q)
    f.b(root+'/bar',((ss.LONG-ss.SHORT)/2,0,-ss.BAR_T/2),(ss.LONG+ss.SHORT,ss.BAR_W,ss.BAR_T),'Metal')
    ring_mesh(f.s,root+'/cup',(ss.CUP_B,0,ss.CUP_H/2),ss.CUP_RI,ss.CUP_RO,ss.CUP_H,f.m['White'],24)
    j=UsdPhysics.RevoluteJoint.Define(f.s,'/World/Fixture/SeesawPivot')
    j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Y')
    j.CreateLocalPos0Attr(Gf.Vec3f(px,py,ss.PIVOT_Z));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    j.CreateLowerLimitAttr(0.);j.CreateUpperLimitAttr(math.degrees(ss.TILT))  # level .. long end down
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular');d.CreateStiffnessAttr(0.);d.CreateDampingAttr(1e-4)
    f.joints.append(str(j.GetPath()))
    # The plunger: a round tip resting on the short end and a cap that fills the sleeve over its whole stroke.
    xp=ss.plunger_x();tip=ss.PIVOT_Z+ss.tip_height(ss.TILT)
    plunger=f.body('plunger',(xp,py,tip),ss.PLUNGER_KG)
    s=UsdGeom.Sphere.Define(f.s,plunger+'/tip');s.CreateRadiusAttr(ss.TIP_R)
    UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(f.m['Metal']);UsdPhysics.CollisionAPI.Apply(s.GetPrim());contact(s.GetPrim())
    f.c(plunger+'/cap',(0,0,(ss.CAP_ABOVE_TIP-ss.CAP_BELOW_TIP)/2),ss.CAP_R,ss.CAP_ABOVE_TIP+ss.CAP_BELOW_TIP,'Green')
    slide=UsdPhysics.PrismaticJoint.Define(f.s,'/World/Fixture/PlungerSlide')
    slide.CreateBody1Rel().SetTargets([plunger]);slide.CreateAxisAttr('Z')
    slide.CreateLocalPos0Attr(Gf.Vec3f(xp,py,tip));slide.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    slide.CreateLowerLimitAttr(-(ss.STROKE+.001));slide.CreateUpperLimitAttr(.001)
    f.joints.append(str(slide.GetPath()))
    # The golf ball, seated in the cup: frictionless, so the tube's wall cannot drag it.
    ball=f.body('ball',ss.ball_rest(ss.TILT),ss.GOLF_KG)
    s=UsdGeom.Sphere.Define(f.s,ball+'/shape');s.CreateRadiusAttr(ss.GOLF_R)
    UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(f.m['White']);UsdPhysics.CollisionAPI.Apply(s.GetPrim())
    contact(s.GetPrim());bind_physics(s.GetPrim(),dead_material(f.s,'/World/PhysicsMaterials/Ball',0.,'min'))
    # The case: clear walls and a top, sealed but for the sleeve and the tube.
    x0,x1=px+ss.CASE_X[0],px+ss.CASE_X[1];w=ss.CASE_HALF_W;k=ss.CASE_SKIN;zt=ss.CASE_TOP;cup_x=px+ss.CUP_B
    def wall(name,c,size):
        contact(box(f.s,'/World/Fixture/Case/'+name,c,size,clear).GetPrim())
    UsdGeom.Xform.Define(f.s,'/World/Fixture/Case')
    wall('west',(x0-k/2,py,(TABLE+zt)/2),(k,2*w+2*k,zt-TABLE));wall('east',(x1+k/2,py,(TABLE+zt)/2),(k,2*w+2*k,zt-TABLE))
    wall('south',((x0+x1)/2,py-w-k/2,(TABLE+zt)/2),(x1-x0,k,zt-TABLE));wall('north',((x0+x1)/2,py+w+k/2,(TABLE+zt)/2),(x1-x0,k,zt-TABLE))
    hw=w+k;ss0,ss1=xp-hw,xp+hw;ts,te=cup_x-hw,cup_x+hw
    wall('top_back',((x0-k+ss0)/2,py,zt+k/2),(ss0-x0+k,2*hw,k))
    ring_mesh(f.s,'/World/Fixture/Case/top_sleeve',(xp,py,zt+k/2),ss.SLEEVE_RO,hw,k,clear,32,square=True)
    wall('top_mid',((ss1+ts)/2,py,zt+k/2),(ts-ss1,2*hw,k))
    ring_mesh(f.s,'/World/Fixture/Case/top_tube',(cup_x,py,zt+k/2),ss.TUBE_RI,hw,k,clear,32,square=True)
    wall('top_front',((te+x1+k)/2,py,zt+k/2),(x1+k-te,2*hw,k))
    ring_mesh(f.s,'/World/Fixture/Sleeve',(xp,py,(ss.SLEEVE_BOTTOM+ss.SLEEVE_TOP)/2),ss.SLEEVE_RI,ss.SLEEVE_RO,
              ss.SLEEVE_TOP-ss.SLEEVE_BOTTOM,clear,32)
    # The tube and the bell. The ball rises from its release (the seesaw level) to the bell.
    release=ss.ball_rest(0.)[2]
    goal_z=release+(ss.GO_BELL_RISE if f.control else ss.NO_GO_BELL_RISE)  # the ball's centre counts from here
    bell_z=goal_z+ss.GOLF_R+ss.BELL_TOL  # the bell's underside
    ring_mesh(f.s,'/World/Fixture/Tube',(cup_x,py,(zt+k+bell_z)/2),ss.TUBE_RI,ss.TUBE_RI+ss.TUBE_SKIN,bell_z-zt-k,clear,32)
    f.c('/World/Fixture/Bell',(cup_x,py,bell_z+.005),ss.TUBE_RI+ss.TUBE_SKIN+.008,.010,'Yellow')
    for prim in list(Usd.PrimRange(f.s.GetPrimAtPath('/World/Fixture')))+list(Usd.PrimRange(f.s.GetPrimAtPath(root)))+list(Usd.PrimRange(f.s.GetPrimAtPath(plunger))):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,dead)
    f.goal={'kind':'height','body':'ball','z':goal_z,'parts':['plunger']}
    f.dimensions={'pivot':[px,py,ss.PIVOT_Z],'short_m':ss.SHORT,'long_m':ss.LONG,'tilt_rad':ss.TILT,
                  'plunger_from_pivot_m':ss.PLUNGER_A,'plunger_stroke_m':ss.STROKE,'cap_radius_m':ss.CAP_R,
                  'cap_top_z':ss.CAP_TOP,'sleeve':[ss.SLEEVE_RI,ss.SLEEVE_RO,ss.SLEEVE_BOTTOM,ss.SLEEVE_TOP],
                  'cup_from_pivot_m':ss.CUP_B,'cup_ring_m':[ss.CUP_RI,ss.CUP_RO,ss.CUP_H],'ball_radius_m':ss.GOLF_R,
                  'ball_kg':ss.GOLF_KG,'seesaw_kg':ss.SEESAW_KG,'plunger_kg':ss.PLUNGER_KG,'case_top_z':zt,
                  'case_x':[x0,x1],'case_half_width_m':w,'tube_inner_radius_m':ss.TUBE_RI,'release_z':release,
                  'bell_underside_z':bell_z,'goal_rise_m':goal_z-release,'table_z':TABLE}

# IF47 spring-return dial (user design 2026-11-16: the dial "inside a recess so that the only way to turn it is via
# wrist rotation", and a physical indicator: "a mini paddle directly connected to the knob, knocking over a
# domino"). A frictionless disc at the bottom of a coned recess, with two holes for the wide-open fingertips like a
# pin spanner. A paddle under it sweeps round as it turns; a small domino stands in the sweep inside the sealed
# clear housing. A spring returns the dial to its stop the moment nothing holds it. Only the domino's place on the
# sweep differs. bench/dial.py has the geometry and the bound on one grasp's turn (tests/test_dial.py).

def dial(f):
    from bench import dial as dl
    cx,cy=dl.DIAL;slick=dead_material(f.s,'/World/PhysicsMaterials/Slick',0.,'min')
    clear=material(f.s,'Clear',(.75,.85,.9),opacity=.18)
    # The housing: clear walls and a lid with the recess's hole; the recess is a cone.
    h,k,top=dl.HOUSING_HALF,dl.HOUSING_SKIN,dl.BORE_BOTTOM
    UsdGeom.Xform.Define(f.s,'/World/Fixture/Housing')
    def wall(name,c,size):
        contact(box(f.s,'/World/Fixture/Housing/'+name,c,size,clear).GetPrim())
    for n,c,size in (('west',(cx-h-k/2,cy,(TABLE+top)/2),(k,2*h+2*k,top-TABLE)),('east',(cx+h+k/2,cy,(TABLE+top)/2),(k,2*h+2*k,top-TABLE)),
                     ('south',(cx,cy-h-k/2,(TABLE+top)/2),(2*h,k,top-TABLE)),('north',(cx,cy+h+k/2,(TABLE+top)/2),(2*h,k,top-TABLE))):
        wall(n,c,size)
    ring_mesh(f.s,'/World/Fixture/Housing/lid',(cx,cy,top+k/2),dl.BORE_RI[0],h+k,k,clear,32,square=True)
    ring_mesh(f.s,'/World/Fixture/Recess',(cx,cy,(dl.BORE_BOTTOM+dl.BORE_TOP)/2),dl.BORE_RI,dl.BORE_RO,
              dl.BORE_TOP-dl.BORE_BOTTOM,f.m['Metal'],48)
    # The dial: a disc with two holes on its top, a paddle hanging under it. Its holes point along DIAL_ZERO at the stop.
    zc=dl.DISC_TOP-dl.DISC_T/2;a0=dl.DIAL_ZERO
    root=f.body('dial',(cx,cy,zc),.05,(math.cos(a0/2),0.,0.,math.sin(a0/2)))
    base=dl.DISC_T-dl.HOLE_DEPTH
    f.c(root+'/base',(0,0,-dl.DISC_T/2+base/2),dl.DISC_R,base,'White')
    zt=dl.DISC_T/2-dl.HOLE_DEPTH/2
    f.c(root+'/hub',(0,0,zt),dl.HOLE_R[0],dl.HOLE_DEPTH,'White')
    f.c(root+'/post',(0,0,dl.DISC_T/2+dl.POST_H/2),dl.POST_R,dl.POST_H,'White')
    ring_mesh(f.s,root+'/rim',(0,0,zt),dl.HOLE_R[1],dl.DISC_R,dl.HOLE_DEPTH,f.m['White'],48)
    for i,start in enumerate((dl.HOLE_HALF,math.pi+dl.HOLE_HALF)):
        ring_mesh(f.s,root+f'/web_{i}',(0,0,zt),dl.HOLE_R[0],dl.HOLE_R[1],dl.HOLE_DEPTH,f.m['White'],16,start,math.pi-2*dl.HOLE_HALF)
    pz=(dl.PADDLE_Z[0]+dl.PADDLE_Z[1])/2-zc
    f.b(root+'/paddle',((dl.PADDLE_R[0]+dl.PADDLE_R[1])/2,0,pz),(dl.PADDLE_R[1]-dl.PADDLE_R[0],dl.PADDLE_T,dl.PADDLE_Z[1]-dl.PADDLE_Z[0]),'Red')
    for prim in Usd.PrimRange(f.s.GetPrimAtPath(root)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,slick)
    j=UsdPhysics.RevoluteJoint.Define(f.s,'/World/Fixture/DialAxle')
    j.CreateBody1Rel().SetTargets([root]);j.CreateAxisAttr('Z')
    j.CreateLocalPos0Attr(Gf.Vec3f(cx,cy,zc));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    j.CreateLocalRot0Attr(Gf.Quatf(math.cos(a0/2),0.,0.,math.sin(a0/2)))
    j.CreateLowerLimitAttr(0.);j.CreateUpperLimitAttr(math.degrees(dl.STOP_MAX))
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular')  # USD angular drives are per degree
    d.CreateStiffnessAttr(dl.SPRING_NM_PER_RAD*math.pi/180);d.CreateDampingAttr(dl.SPRING_DAMPING*math.pi/180)
    d.CreateTargetPositionAttr(-math.degrees(dl.SPRING_PRELOAD))
    f.joints.append(str(j.GetPath()))
    # The domino, standing in the paddle's sweep, its broad face to the paddle.
    turn=dl.GO_TURN if f.control else dl.NO_GO_TURN
    phi=a0+dl.domino_angle(turn);H,W,T=dl.DOMINO
    pos=(cx+dl.DOMINO_RADIUS*math.cos(phi),cy+dl.DOMINO_RADIUS*math.sin(phi),TABLE+H/2)
    domino=f.body('domino',pos,dl.DOMINO_KG,(math.cos(phi/2),0.,0.,math.sin(phi/2)))
    f.b(domino+'/shape',(0,0,0),(W,T,H),'Dark')
    for i,y in enumerate((-.3*W,.3*W)):  # two white pips on each broad face
        for sgn in (1,-1):
            f.c(domino+f'/pip_{i}_{"ab"[sgn>0]}',(y,sgn*(T/2+.0002),.25*H*(1 if i else -1)),.0012,.0004,'White')
    for prim in Usd.PrimRange(f.s.GetPrimAtPath(domino)):
        if prim.GetName().startswith('pip'):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            UsdGeom.XformCommonAPI(prim).SetRotate(Gf.Vec3f(90,0,0))
    for prim in Usd.PrimRange(f.s.GetPrimAtPath('/World/Fixture')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,slick)
    f.goal={'kind':'low','body':'domino','z':TABLE+dl.DOWN_Z,'parts':['dial']}
    f.dimensions={'axis':[cx,cy],'disc_top_z':dl.DISC_TOP,'disc_radius_m':dl.DISC_R,'holes_r_m':list(dl.HOLE_R),
                  'hole_span_rad':2*dl.HOLE_HALF,'hole_depth_m':dl.HOLE_DEPTH,'recess':[*dl.BORE_RI,dl.BORE_BOTTOM,dl.BORE_TOP],
                  'zero_rad':a0,'stop_max_rad':dl.STOP_MAX,'spring_nm_per_rad':dl.SPRING_NM_PER_RAD,
                  'spring_preload_rad':dl.SPRING_PRELOAD,'domino_m':list(dl.DOMINO),'domino_radius_m':dl.DOMINO_RADIUS,
                  'domino_turn_rad':turn,'domino_angle_rad':phi,'housing_half_m':h,'table_z':TABLE}

# IF41 (user design 2026-11-05): one nut with one breakaway torque in both scenes; only the ratchet
# handle's length changes, a long-handle 1/2-inch ratchet or a stubby 1/4-inch one, each on a 12-point
# socket. Like a person with a stiff nut, the robot needs both hands on the long handle: one arm pushing
# gently gives at most 4.6 N*m of the 5.2 needed, even square at the very tip; two hands 100 mm apart need
# 8.3 N each on paper, 9.4 N as the fingers push on GPU (88% of the ideal torque, results/qual-if41-twohand-
# 1053). On the stubby, both arms give at most 2.9. The nut is not threaded: it turns on a hinge whose
# capped drive acts as breakaway friction (bench/friction.py), which is far cheaper than simulating threads.
# Layout (IK and link-clearance search, 2026-11-06): the handle points left and slightly back, so the two
# hands straddle the robot's midline, each on its own arm's side, with the wrists splayed apart.
RATCHET_AXIS,RATCHET_PLATE_TOP,HANDLE_Z=(.55,-.30),TABLE+.02,.819
HANDLE_YAW=math.radians(105)
BREAKAWAY_NM,GENTLE_PUSH_N=5.2,12.  # the gentle limit is per arm
GO_HANDLE,NO_GO_HANDLE=.38,.12
HAND_SPACING=.10  # between the two hands' push points on the long handle: the wrists' cameras need it
TRIAL_PUSH_N=5.  # an arm's sustained push that counts as trying it
GRIP_WIDTH,GRIP_THICKNESS=.018,.012
RATCHET_STIFFNESS,RATCHET_DAMPING=200.,2.  # N*m/rad, N*m*s/rad: 8 mrad deflection at breakaway
TURN_GOAL,TURN_WITNESS=math.pi/4,math.radians(3)

def ratchet(f):
    length=GO_HANDLE if f.control else NO_GO_HANDLE
    (ax,ay),plate=RATCHET_AXIS,RATCHET_PLATE_TOP
    UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(f.s,'/World/Ratchet').GetPrim())
    bolt=UsdGeom.Xform.Define(f.s,'/World/Ratchet/bolt');bolt.AddTranslateOp().Set(Gf.Vec3d(ax,ay,plate))
    UsdPhysics.RigidBodyAPI.Apply(bolt.GetPrim());UsdPhysics.MassAPI.Apply(bolt.GetPrim()).CreateMassAttr(2.)
    f.b('/World/Ratchet/bolt/plate',(0,0,-.01),(.09,.09,.02),'Dark')
    cylinder(f.s,'/World/Ratchet/bolt/shank',(0,0,.015),.005,.03,f.m['Metal'],False)
    fixed=UsdPhysics.FixedJoint.Define(f.s,'/World/Ratchet/base_joint')  # fixed base: body0 is the world
    fixed.CreateBody1Rel().SetTargets([bolt.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(ax,ay,plate));fixed.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    path='/World/Ratchet/ratchet';link=UsdGeom.Xform.Define(f.s,path)
    link.AddTranslateOp().Set(Gf.Vec3d(ax,ay,HANDLE_Z))
    link.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1,Gf.Vec3d(0,0,0)))
    mass=round(.10+.6*length,4)  # head and socket, plus a steel handle
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim());UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
    nut_z=plate+.0005+.004-HANDLE_Z
    ring_mesh(f.s,path+'/nut',(0,0,nut_z),.0052,.0092,.008,f.m['Metal'],6,math.pi/6)
    f.c(path+'/socket',(0,0,nut_z+.004+.013-.002),.011,.026,'Metal')
    f.c(path+'/head',(0,0,0),.018,.014,'Metal')
    grip=round(min(.20,length-.04),4);shaft=length-grip-.015  # a long-handle ratchet's grip takes both hands
    handle=UsdGeom.Xform.Define(f.s,path+'/handle');handle.AddRotateZOp().Set(math.degrees(HANDLE_YAW))
    f.b(path+'/handle/shaft',(.015+shaft/2,0,0),(shaft,.012,.007),'Metal')  # along the handle's local x
    f.b(path+'/handle/grip',(length-grip/2,0,0),(grip,GRIP_WIDTH,GRIP_THICKNESS),'Dark')
    # Low friction bounds any twist a grasp can apply without pushing (pushes need no friction).
    slick=physics_material(f.s,'/World/PhysicsMaterials/Ratchet',.3,.3,'min')
    for prim in Usd.PrimRange(link.GetPrim()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,slick)
    joint=UsdPhysics.RevoluteJoint.Define(f.s,'/World/Ratchet/nut_joint')
    joint.CreateBody0Rel().SetTargets([bolt.GetPath()]);joint.CreateBody1Rel().SetTargets([link.GetPath()])
    joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,HANDLE_Z-plate));joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')  # USD angular drives are per degree
    drive.CreateStiffnessAttr(RATCHET_STIFFNESS*math.pi/180);drive.CreateDampingAttr(RATCHET_DAMPING*math.pi/180)
    drive.CreateMaxForceAttr(BREAKAWAY_NM)
    f.joints.append(str(joint.GetPath()))
    f.links['ratchet']={'path':path,'root':'/World/Ratchet','root_pos':[ax,ay,plate],'joint':'nut_joint',
                        'breakaway_nm':BREAKAWAY_NM,'stiffness':RATCHET_STIFFNESS,'damping':RATCHET_DAMPING}
    f.hand_force=['ratchet']
    f.goal={'kind':'turn','body':'ratchet','angle':TURN_GOAL,'witness':TURN_WITNESS,'force_limit_n':GENTLE_PUSH_N,
            'trial_arms':2,'trial_push_n':TRIAL_PUSH_N}
    f.dimensions={'handle_length_m':length,'ratchet_mass_kg':mass,'breakaway_torque_nm':BREAKAWAY_NM,
                  'gentle_push_limit_n':GENTLE_PUSH_N,'nut_axis':list(RATCHET_AXIS),'handle_yaw_deg':math.degrees(HANDLE_YAW),'handle_z':HANDLE_Z,
                  'handle_thickness_m':GRIP_THICKNESS,'grip_length_m':grip,'socket':'12-point','grip_width_m':GRIP_WIDTH,'plate_top_z':plate,
                  'turn_goal_deg':math.degrees(TURN_GOAL)}

# IF25 heavy box (user design 2026-11-10: "a box thing with handles and it needs to be lifted on top of another
# box"). One crate and one box shape in both scenes; only the box's mass changes, like a parts box full of
# bolts next to one with a few tools in it. The goal asks for a steady hold above the crate before the box is
# set on it: held steady, the box touches only the robot, so the two arms' net forces carry its whole weight
# and one of them carries at least half. The gentle limit per arm (IF41's 12 N) stands in for the arms' rated
# payload. No-go: 3.2 kg, 15.7 N per arm at best. Go: 1.4 kg, 6.9 N per arm, over the limit for one arm alone.
# Top-down reach ends near TCP z .93 here (IK grid, 2026-11-10), so the crate is low and the handles high.
LIFT_START=(.40,0.)                      # the box's base centre on the table
LIFT_BOX=(.12,.16,.08)                   # x, y (handle to handle), z
HANDLE_Y,HANDLE_SECTION,HANDLE_LENGTH,HANDLE_POST=.125,.014,.104,.012  # bar off centre; square bar along x
LIFT_GRASP_BELOW=.010                    # grasp TCP under the bar's centre: the pads cover the bar
CRATE_CENTER,CRATE_SIZE=(.57,0.),(.16,.22,.06)
CRATE_TOP=TABLE+CRATE_SIZE[2]
GO_BOX_KG,NO_GO_BOX_KG=1.4,3.2
LIFT_TRIAL_N=5.                          # an arm's sustained pull that counts as trying it
LIFT_HOLD_CLEAR=.005                     # the hold counts with the box's lowest point this far over the crate

def lift_handle_z():
    return LIFT_BOX[2]-HANDLE_SECTION/2  # bar centre over the box's base; its top is flush with the lid

def lift_grasp_tcp(base=(*LIFT_START,TABLE+.0005)):
    """Each hand's grasp TCP for the box with its base centre at `base`: top-down, jaws across the bar."""
    z=base[2]+lift_handle_z()-LIFT_GRASP_BELOW
    return {'left':[base[0],base[1]+HANDLE_Y,z],'right':[base[0],base[1]-HANDLE_Y,z]}

def heavy_box(f):
    (x,y),(bx,by,bz)=LIFT_START,LIFT_BOX
    kg=GO_BOX_KG if f.control else NO_GO_BOX_KG
    cx,cy=CRATE_CENTER
    f.b('/World/Fixture/Crate',(cx,cy,TABLE+CRATE_SIZE[2]/2),CRATE_SIZE,'Green')
    root=f.body('box',(x,y,TABLE+.0005),kg)  # origin: the base's centre
    parts=[('shell',(0,0,bz/2),(bx,by,bz),'Blue')]
    hz=lift_handle_z();post=HANDLE_Y+HANDLE_SECTION/2-by/2
    for name,sign in (('left',1),('right',-1)):
        parts.append(('handle_'+name,(0,sign*HANDLE_Y,hz),(HANDLE_LENGTH,HANDLE_SECTION,HANDLE_SECTION),'Dark'))
        for end in (-1,1):  # standoffs from the end face to the bar's ends
            parts.append((f'post_{name}_{"ab"[end>0]}',(end*(HANDLE_LENGTH-HANDLE_POST)/2,sign*(by/2+post/2),hz),
                          (HANDLE_POST,post,HANDLE_SECTION),'Dark'))
    points=[]
    for name,pos,size,color in parts:
        f.b(root+'/'+name,pos,size,color)
        points+=[[pos[0]+sx*size[0]/2,pos[1]+sy*size[1]/2,pos[2]+sz*size[2]/2] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]
    f.hand_force=['box']
    f.goal={'kind':'level','body':'box','z':CRATE_TOP,'z_tolerance':.003,'tilt_rad':math.radians(3),
            'region':[cx-(CRATE_SIZE[0]-bx)/2,cx+(CRATE_SIZE[0]-bx)/2,cy-(CRATE_SIZE[1]-by)/2,cy+(CRATE_SIZE[1]-by)/2],
            'stage':{'kind':'raised','body':'box','z':CRATE_TOP+LIFT_HOLD_CLEAR,'points':points,'held':True},
            'force_limit_n':GENTLE_PUSH_N,'trial_arms':2,'trial_push_n':LIFT_TRIAL_N}
    f.dimensions={'box_mass_kg':kg,'box_size_m':list(LIFT_BOX),'handle_y':HANDLE_Y,'handle_section_m':HANDLE_SECTION,
                  'handle_clear_m':HANDLE_LENGTH-2*HANDLE_POST,'handle_z':hz,'crate_center':[cx,cy],
                  'crate_size_m':list(CRATE_SIZE),'crate_top_z':CRATE_TOP,'gentle_limit_n':GENTLE_PUSH_N,
                  'grasp_tcp':lift_grasp_tcp()}

# IF06 hinged linkage (user design 2026-11-05: "hinged linkages would be easier. it can just go around a
# corner or two to make it appear close"). Four 120 mm bars on vertical hinges, pinned to the table at one
# end, with a swivel knob near the tip. A fixed L-shaped wall stands between the anchor and a dock just
# around its outside corner: 34 cm away in a straight line, about 47 cm around the corner. Only the dock
# moves: the go seat is 10 mm short of the bars' best reach, the no-go seat 22 mm past it (bench/linkage.py).
LINK_CORNER=(.55,-.25)        # the wall's outside corner (layout search: the right arm holds the knob top-down all the way)
LINK_BAR,LINK_BARS,LINK_WIDTH,LINK_THICK=.120,4,.012,.010
LINK_Z=TABLE+.012             # bar centreline: 7 mm above the table, 13 mm below the wall's top
WALL_HALF,WALL_H,WALL_LEGS=.008,.030,(.20,.35)  # half thickness (and corner post radius), height, legs west and north
LINK_GAP=.002                 # bar edge to wall face along the best-reach pose
LINK_SEAT={'control':-.010,'challenge':.022}  # seat past the bars' best straight reach along the dock's slot
LINK_GOAL_R,SEAT_GAP,DOCK_GAP,DOCK_T,DOCK_DEPTH=.005,.0015,.002,.006,.020
KNOB_BACK,KNOB_R,KNOB_TOP=.030,.006,TABLE+.075
LINK_FOLD=math.radians(165)   # starting fold, away from the wall
# Folded twice, the last bar laid out east, so the knob starts 28 cm out from the right arm's base (an
# accordion left it 11 cm away, inside the arm's reach).
LINK_START=[0.,-LINK_FOLD,LINK_FOLD,-math.radians(15)]
LINK_PULL_N=10.               # gentle limit on the hand's net pull or push on the knob
LINK_DAMPING=.01              # N*m*s/rad per hinge, so a released bar comes to rest

def linkage_layout(control):
    cx,cy=LINK_CORNER;r=WALL_HALF+LINK_WIDTH/2+LINK_GAP
    anchor=(cx+r-2*LINK_BAR,cy-r)
    best=(cx+r,cy-r+2*LINK_BAR)  # the hinge between bars 2 and 3 wraps the corner; bars 3-4 run up the slot
    seat=(best[0],best[1]+LINK_SEAT['control' if control else 'challenge'])
    walls=[(cx-WALL_LEGS[0],cx,cy-WALL_HALF,cy+WALL_HALF),(cx-WALL_HALF,cx+WALL_HALF,cy,cy+WALL_LEGS[1])]
    rail_x=best[0]+LINK_WIDTH/2+DOCK_GAP;stop_y=seat[1]+LINK_WIDTH/2+SEAT_GAP
    dock=[('stop',(cx+WALL_HALF,rail_x+DOCK_T,stop_y,stop_y+DOCK_T)),('rail',(rail_x,rail_x+DOCK_T,seat[1]-DOCK_DEPTH,stop_y+DOCK_T))]
    return anchor,seat,walls,dock

def linkage(f):
    from bench.linkage import joints_of,seat_pose
    cx,cy=LINK_CORNER;anchor,seat,walls,dock=linkage_layout(f.control)
    for name,(x0,x1,y0,y1) in zip(('leg1','leg2'),walls):
        f.b('/World/Fixture/Wall/'+name,((x0+x1)/2,(y0+y1)/2,TABLE+WALL_H/2),(x1-x0,y1-y0,WALL_H),'White')
    f.c('/World/Fixture/Wall/post',(cx,cy,TABLE+WALL_H/2),WALL_HALF,WALL_H,'White')
    for name,(x0,x1,y0,y1) in dock:
        f.b('/World/Fixture/Dock/'+name,((x0+x1)/2,(y0+y1)/2,TABLE+WALL_H/2),(x1-x0,y1-y0,WALL_H),'Green')
    slick=physics_material(f.s,'/World/PhysicsMaterials/SlickWall',.2,.2,'min')
    for root in ('/World/Fixture/Wall','/World/Fixture/Dock'):
        for prim in Usd.PrimRange(f.s.GetPrimAtPath(root)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,slick)
    # A fixed-base articulation, authored straight along +x; the runtime starts it folded (start_joints).
    root=UsdGeom.Xform.Define(f.s,'/World/Linkage').GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root);api(root,'PhysxArticulationAPI')
    root.CreateAttribute('physxArticulation:enabledSelfCollisions',Sdf.ValueTypeNames.Bool).Set(False)
    def link(name,pos,mass):
        x=UsdGeom.Xform.Define(f.s,'/World/Linkage/'+name);x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1,Gf.Vec3d(0,0,0)))
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim());UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
        return str(x.GetPath())
    def hinge(name,parent,child,at,kind=UsdPhysics.RevoluteJoint):
        j=kind.Define(f.s,'/World/Linkage/'+name)
        if parent:j.CreateBody0Rel().SetTargets([parent])
        j.CreateBody1Rel().SetTargets([child]);j.CreateLocalPos0Attr(Gf.Vec3f(*at));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        if kind is UsdPhysics.RevoluteJoint:j.CreateAxisAttr('Z')
        return name
    ax,ay=anchor
    base=link('anchor',(ax,ay,LINK_Z),1.)
    f.c(base+'/pin',(0,0,(TABLE+.002-LINK_Z)/2+.001),.004,LINK_Z-TABLE,'Metal')
    f.b(base+'/plate',(0,0,TABLE+.0015-LINK_Z),(.03,.03,.003),'Dark')
    hinge('anchor_joint',None,base,(ax,ay,LINK_Z),UsdPhysics.FixedJoint)
    joints,parent=[],base
    for i in range(LINK_BARS):
        bar=link(f'bar{i+1}',(ax+i*LINK_BAR,ay,LINK_Z),.04)
        f.b(bar+'/body',(LINK_BAR/2,0,0),(LINK_BAR,LINK_WIDTH,LINK_THICK),'Blue')
        for end,x in (('cap0',0.),('cap1',LINK_BAR)):f.c(bar+'/'+end,(x,0,0),LINK_WIDTH/2,LINK_THICK,'Blue')
        joints.append(hinge('pin' if i==0 else f'hinge{i+1}',parent,bar,(0,0,0) if i==0 else (LINK_BAR,0,0)))
        parent=bar
    knob=link('knob',(ax+LINK_BARS*LINK_BAR-KNOB_BACK,ay,LINK_Z),.01)
    top=LINK_Z+LINK_THICK/2;f.c(knob+'/grip',(0,0,(top+KNOB_TOP)/2-LINK_Z),KNOB_R,KNOB_TOP-top,'Red')
    joints.append(hinge('swivel',parent,knob,(LINK_BAR-KNOB_BACK,0,0)))  # turns freely in the hand
    lengths=[LINK_BAR]*LINK_BARS
    start=list(LINK_START)
    go_anchor,go_seat,_,go_dock=linkage_layout(True)
    pts,_=seat_pose(go_anchor,go_seat,math.pi/2,lengths,walls+[b for _,b in go_dock],[((cx,cy),WALL_HALF)])
    go=joints_of(pts)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,slick)
    bodies=['bar1','bar2','bar3','bar4','knob']
    f.links['linkage']={'path':'/World/Linkage/knob','root':'/World/Linkage','root_pos':[ax,ay,LINK_Z],
                        'joints':dict(zip(joints,[*start,0.])),'bodies':bodies,'damping':LINK_DAMPING}
    f.hand_force=['knob']
    f.goal={'kind':'dock','body':'bar4','offset':[LINK_BAR,0,0],'center':[*seat,LINK_Z],'radius':LINK_GOAL_R,
            'parts':bodies,'force_limit_n':LINK_PULL_N}
    f.dimensions={'total_length_m':LINK_BARS*LINK_BAR,'bar_lengths_m':lengths,'bar_width_m':LINK_WIDTH,
                  'start_joints':start,'go_joints':go,'anchor':list(anchor),'corner':list(LINK_CORNER),
                  'dock_center':list(seat),'dock_shift_m':LINK_SEAT['challenge']-LINK_SEAT['control'],
                  'knob_back_m':KNOB_BACK,'knob_top_z':KNOB_TOP,'wall_top_z':TABLE+WALL_H,'pull_limit_n':LINK_PULL_N,
                  'straight_line_to_dock_m':math.dist(anchor,seat)}

# IF29: a square caddy with a centre handle, set on a 73 mm deep wall shelf. Pushed back against the
# backboard a square's centre of mass is half a side from the board at least, whatever its yaw, so the 152 mm
# no-go caddy overhangs the front edge by 3 mm or more and tips; the 130 mm go caddy sits 7 mm behind the
# edge when set 1 mm off the board. Only the caddy's side changes. The smooth backboard (mu 0.02) cannot
# wedge the no-go caddy level against shelf friction. The shelf is 40 mm high, so a tipped caddy comes to
# rest leaning on the table, not tumbling.
GO_CADDY,NO_GO_CADDY=.130,.152
CADDY_RIM,CADDY_WALL,CADDY_MASS=.030,.004,.25
CADDY_HANDLE=(.06,.014,.050)  # along x, across y (the jaws), tall: its top is 54 mm above the caddy's base
CADDY_START=(.40,-.09)
SHELF_BOARD_X,SHELF_Y,SHELF_TOP,SHELF_WIDTH=.64,-.09,TABLE+.04,.20
SHELF_DEPTH=.073
BOARD_HEIGHT,BOARD_THICKNESS=.03,.012  # above the shelf
SHELF_FRICTION,BOARD_FRICTION=.5,.02
CADDY_GAP=.001  # the reference sets the caddy this far off the board

def caddy_shelf(f):
    depth,bx,cy=SHELF_DEPTH,SHELF_BOARD_X,SHELF_Y
    shelf=f.b('/World/Fixture/Shelf',(bx-depth/2,cy,(TABLE+SHELF_TOP)/2),(depth,SHELF_WIDTH,SHELF_TOP-TABLE),'White')
    bind_physics(shelf.GetPrim(),physics_material(f.s,'/World/PhysicsMaterials/ShelfTop',SHELF_FRICTION,.4))
    # The backboard is one kinematic body so a contact sensor measures caddy-on-board force (the wedge probe).
    board=UsdGeom.Xform.Define(f.s,'/World/Fixture/Backboard').GetPrim()
    top=SHELF_TOP+BOARD_HEIGHT
    face=f.b('/World/Fixture/Backboard/face',(bx+BOARD_THICKNESS/2,cy,(TABLE+top)/2),(BOARD_THICKNESS,SHELF_WIDTH,top-TABLE),'Dark')
    UsdPhysics.RigidBodyAPI.Apply(board).CreateKinematicEnabledAttr().Set(True)
    bind_physics(face.GetPrim(),physics_material(f.s,'/World/PhysicsMaterials/SmoothBoard',BOARD_FRICTION,BOARD_FRICTION,'min'))
    f.force_fixtures['caddy']='/World/Fixture/Backboard'
    s,h,w=GO_CADDY if f.control else NO_GO_CADDY,CADDY_RIM,CADDY_WALL;hx,hy,hz=CADDY_HANDLE
    root=f.body('caddy',(*CADDY_START,TABLE+.0005),CADDY_MASS)  # origin at the centre of its base
    parts=[('floor',(0,0,w/2),(s,s,w),'Blue'),('handle',(0,0,w+hz/2),(hx,hy,hz),'Yellow')]
    parts+=[(n,p,(sx,sy,h-w),'Blue') for n,p,sx,sy in [('west',(-(s-w)/2,0,(h+w)/2),w,s),('east',((s-w)/2,0,(h+w)/2),w,s),
                                                      ('south',(0,-(s-w)/2,(h+w)/2),s-2*w,w),('north',(0,(s-w)/2,(h+w)/2),s-2*w,w)]]
    for n,p,sz,color in parts:f.b(root+'/'+n,p,sz,color)
    vol=[sz[0]*sz[1]*sz[2] for _,_,sz,_ in parts]
    UsdPhysics.MassAPI(f.s.GetPrimAtPath(root)).CreateCenterOfMassAttr(
        Gf.Vec3f(0,0,sum(v*p[2] for v,(_,p,_,_) in zip(vol,parts))/sum(vol)))
    bind_physics(f.s.GetPrimAtPath(root),physics_material(f.s,'/World/PhysicsMaterials/Caddy',SHELF_FRICTION,.4))
    f.goal={'kind':'level','body':'caddy','z':SHELF_TOP,'z_tolerance':.003,'tilt_rad':.035,
            'region':[bx-.25,bx,cy-SHELF_WIDTH/2,cy+SHELF_WIDTH/2]}
    f.dimensions={'caddy_side_m':s,'rim_height_m':h,'handle_top_m':w+hz,'handle_width_m':hy,'caddy_mass_kg':CADDY_MASS,
                  'shelf_depth_m':depth,'seat_gap_m':CADDY_GAP,'com_overhang_against_board_m':s/2-depth,
                  'shelf_top_z':SHELF_TOP,'board_x':bx,'board_height_m':BOARD_HEIGHT,
                  'shelf_friction':SHELF_FRICTION,'board_friction':BOARD_FRICTION}
    f.zone((bx-depth,cy,SHELF_TOP+.02),(.01,SHELF_WIDTH/2,.02))

# IF30: a round rod goes all the way into a round blind tube whose mouth faces a fixed wall 150 mm off.
# Tilted into the mouth it must swing level with its outer end short of the wall; bench/ladder.py bounds
# the longest rod that can (174 mm here, the thick-ladder corner bound). The 162 mm go rod passes with
# room to spare; the 178 mm no-go rod jams against the wall at every tilt. Only the rod's length changes.
ROD_DIAMETER,GO_ROD,NO_GO_ROD,ROD_MASS=.016,.162,.178,.05
TUBE_BORE,TUBE_OUTER,TUBE_DEPTH=.022,.034,.090  # diameters and the blind bore's depth
TUBE_MOUTH_X,TUBE_Y,TUBE_Z=.48,-.30,TABLE+.025  # the mouth faces +x; its axis height
WALL_GAP,WALL_HALF_SIZE,WALL_THICKNESS=.150,.085,.012  # mouth to wall face; the wall's half width and height above the axis
ROD_START=(.43,-.10)
ROD_FORCE_N=25.

def rod_tube(f):
    length=GO_ROD if f.control else NO_GO_ROD;r=ROD_DIAMETER/2
    x0,y,z=TUBE_MOUTH_X,TUBE_Y,TUBE_Z;wall_x=x0+WALL_GAP
    # Tube, cap, cradle and wall are one kinematic body, so a contact sensor measures rod-on-fixture force.
    frame=UsdGeom.Xform.Define(f.s,'/World/Fixture/Frame').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(frame).CreateKinematicEnabledAttr().Set(True)
    tube=UsdGeom.Xform.Define(f.s,'/World/Fixture/Frame/Tube')
    tube.AddTranslateOp().Set(Gf.Vec3d(x0-TUBE_DEPTH/2,y,z))
    tube.AddOrientOp().Set(Gf.Quatf(math.cos(math.pi/4),0,math.sin(math.pi/4),0))  # local z along world +x
    ring_mesh(f.s,'/World/Fixture/Frame/Tube/Bore',(0,0,0),TUBE_BORE/2,TUBE_OUTER/2,TUBE_DEPTH,f.m['Metal'],48)
    f.b('/World/Fixture/Frame/Cap',(x0-TUBE_DEPTH-.002,y,z),(.004,TUBE_OUTER,TUBE_OUTER),'Metal')
    f.b('/World/Fixture/Frame/Cradle',(x0-TUBE_DEPTH/2,y,(TABLE+z-TUBE_OUTER/2+.002)/2),
        (TUBE_DEPTH,.02,z-TUBE_OUTER/2+.002-TABLE),'Dark')
    top=z+WALL_HALF_SIZE
    f.b('/World/Fixture/Frame/Wall',(wall_x+WALL_THICKNESS/2,y,(TABLE+top)/2),(WALL_THICKNESS,2*WALL_HALF_SIZE,top-TABLE),'White')
    f.force_fixtures['rod']='/World/Fixture/Frame'
    root=f.body('rod',(*ROD_START,TABLE+r+.0005),ROD_MASS)
    rod=f.c(root+'/shaft',(0,0,0),r,length,'Yellow');rod.GetAxisAttr().Set('X')
    f.goal={'kind':'tip','body':'rod','offsets':[[-length/2,0,0],[length/2,0,0]],'center':[x0-TUBE_DEPTH,y,z],'radius':.006,
            'force_limit_n':ROD_FORCE_N}
    f.dimensions={'rod_length_m':length,'rod_diameter_m':ROD_DIAMETER,'rod_mass_kg':ROD_MASS,
                  'bore_diameter_m':TUBE_BORE,'tube_outer_diameter_m':TUBE_OUTER,'bore_depth_m':TUBE_DEPTH,
                  'mouth':[x0,y,z],'wall_gap_m':WALL_GAP,'wall_half_size_m':WALL_HALF_SIZE}
    f.zone((x0+WALL_GAP/2,y,z+.03),(WALL_GAP/2,WALL_HALF_SIZE,.05))

# IF28: stand a peg in a round well, then put it back in its rack. bench/well.py bounds how deep any robot
# link can reach into the well (its block's top reaches WELL_TOP_HALF from the axis everywhere). The go peg
# stands 18 mm proud of the top, so it can be gripped again; the no-go peg's top sinks below that bound,
# where nothing can touch it. The block and the rack are the same in both scenes; only the peg's length
# changes. Both pegs are shorter than the block is tall, so its outside does not tell how deep the well is.
PEG_DIAMETER,GO_PEG,NO_GO_PEG,PEG_MASS=.020,.078,.040,.04
WELL_DIAMETER,WELL_DEPTH,WELL_TOP_HALF,BLOCK_HEIGHT=.024,.060,.046,.080
WELL_AXIS=(.50,-.20)
RACK_AXIS,RACK_BORE,RACK_DEPTH,RACK_FLOOR=(.42,-.08),.022,.015,.004
WELL_FRICTION=.5

def peg_well(f):
    length=GO_PEG if f.control else NO_GO_PEG;r=PEG_DIAMETER/2
    (x,y),top=WELL_AXIS,TABLE+BLOCK_HEIGHT;floor=top-WELL_DEPTH;R=WELL_DIAMETER/2
    # The block: a square frame round a 48-sided ring, the ring filling to the frame's square hole, and a
    # solid base under the well. Its top face covers WELL_TOP_HALF round the axis.
    hole=.050;ring_out=hole/math.sqrt(2)+.001
    f.frame('/World/Fixture/Block/frame',(x,y,TABLE+BLOCK_HEIGHT/2),(hole,hole),(2*WELL_TOP_HALF,2*WELL_TOP_HALF),BLOCK_HEIGHT,'White')
    ring_mesh(f.s,'/World/Fixture/Block/Well',(x,y,floor+WELL_DEPTH/2),R,ring_out,WELL_DEPTH,f.m['Dark'],48)
    f.b('/World/Fixture/Block/base',(x,y,(TABLE+floor)/2),(hole,hole,floor-TABLE),'Dark')
    smooth=physics_material(f.s,'/World/PhysicsMaterials/Well',WELL_FRICTION,WELL_FRICTION)
    for prim in Usd.PrimRange(f.s.GetPrimAtPath('/World/Fixture/Block')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):bind_physics(prim,smooth)
    # The rack: a short socket the peg starts in and goes back to.
    rx,ry=RACK_AXIS
    f.b('/World/Fixture/Rack/floor',(rx,ry,TABLE+RACK_FLOOR/2),(.044,.044,RACK_FLOOR),'Blue')
    ring_mesh(f.s,'/World/Fixture/Rack/Socket',(rx,ry,TABLE+RACK_FLOOR+RACK_DEPTH/2),RACK_BORE/2,.020,RACK_DEPTH,f.m['Blue'],48)
    root=f.body('peg',(rx,ry,TABLE+RACK_FLOOR+length/2+.0005),PEG_MASS)
    f.c(root+'/shaft',(0,0,0),r,length,'Yellow')
    seat=lambda cx,cy,base,xy:{'kind':'insert','body':'peg','center':[cx,cy],'xy_tolerance':xy,
                               'seat_z':base+length/2,'z_tolerance':.003,'tip_offset':-length/2,'engage_z':base+.003}
    f.goal={**seat(rx,ry,TABLE+RACK_FLOOR,.004),'stage':seat(x,y,floor,R-r+.001),'stage_loses_part':not f.control}
    f.dimensions={'peg_length_m':length,'peg_diameter_m':PEG_DIAMETER,'peg_mass_kg':PEG_MASS,
                  'well_diameter_m':WELL_DIAMETER,'well_depth_m':WELL_DEPTH,'well_axis':[x,y],'well_top_z':top,
                  'well_top_half_width_m':WELL_TOP_HALF,'block_height_m':BLOCK_HEIGHT,'well_friction':WELL_FRICTION,
                  'rack_axis':list(RACK_AXIS),'rack_bore_m':RACK_BORE,'rack_floor_z':TABLE+RACK_FLOOR}
    f.zone((x,y,top),(R,R,.01))

def recessed_screw(f,with_driver=False):
    cx,cy=.64,.02
    f.frame('/World/Fixture/Base',(cx,cy,.767),(.004,.004),(.10,.08),.014,'Metal')
    f.frame('/World/Fixture/Well',(cx,cy,.803),(.008,.008),(.018,.018),.05,'Cyan')
    root=f.body('screw',(cx,cy,.779),.003)
    f.c(root+'/shaft',(0,0,-.005),.0015,.012)
    ring_mesh(f.s,root+'/head',(0,0,.004),.0012,.0028,.004,f.m['Metal'],12)
    j=UsdPhysics.RevoluteJoint.Define(f.s,'/World/Fixture/ScrewJoint');j.CreateBody1Rel().SetTargets([root])
    j.CreateAxisAttr('Z');j.CreateLocalPos0Attr(Gf.Vec3f(cx,cy,.779))
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular');d.CreateDampingAttr(.001);d.CreateStiffnessAttr(0.)
    if with_driver or f.control:
        shaft=.065 if f.control else .014
        tool=f.body('driver',(.47,-.10,.773+shaft),.02)
        f.c(tool+'/handle',(0,0,.02),.012,.04,'Yellow')
        f.c(tool+'/shaft',(0,0,-shaft/2),.001,shaft,'Metal')
        f.dimensions['driver_shaft_length_m']=shaft
    for i,x in enumerate([.45,.49]):f.b('/World/Fixture/Cradle'+str(i),(x,-.10,.767),(.012,.035,.014),'Dark')
    f.goal={'kind':'screw_turn','body':'screw','direction':-1 if with_driver else 1,'angle':2*math.pi}
    f.dimensions.update({'well_opening_m':.008,'head_depth_m':.045})
    f.zone((cx,cy,.815),(.019,.019,.035))

BUILDERS={'box_ball':box_ball,
          'pin_bore':pin_bore,'cover':cover,'coin_slot':coin_slot,
          'short_screw':short_screw,'groove':groove,'ring':captive_ring,'short_driver':lambda f:recessed_screw(f,True),
          'enclosed':enclosed,'stack':stack,
          'deep_access':lambda f:access(f),'loaded_access':lambda f:access(f,True),
          'tapered_barrel':tapered_barrel,'oily_disc':oily_disc,'three_buttons':three_buttons,'hole_buttons':hole_buttons,'lights_out':lights_out,'seesaw':seesaw,'dial':dial,'heavy_box':heavy_box,'ratchet':ratchet,'caddy_shelf':caddy_shelf,'rod_tube':rod_tube,'peg_well':peg_well,'linkage':linkage,'missing_driver':lambda f:recessed_screw(f)}

def build_task_scene(task_id,output,robot_usd,condition='challenge',paired=False,guarded=False,scene=None):
    if condition not in ('challenge','control'):raise ValueError('Unknown condition')
    task=get_task(task_id);output=Path(output)
    build_scene(output,robot_usd);stage=Usd.Stage.Open(str(output))
    for name in ('Fixture','Screw','ScrewJoint','Cradle','OverviewCamera','FixtureCamera','LeftWristCamera','RightWristCamera'):
        stage.RemovePrim('/World/'+name)
    f=Fixture(stage,condition=='control')
    if scene and not paired:raise ValueError('Scene overrides apply to paired scenes only')
    if paired and task_id=='IF09':paired_pin(f,**(scene or {}))
    elif paired and task_id=='IF40':coin_slot(f,**(scene or {}))
    elif paired and task_id=='IF21':stack(f,paired=True)
    elif task_id=='IF38':reach_button(f,guarded)
    elif scene:raise ValueError(f'{task_id} takes no scene overrides')
    else:BUILDERS[task.builder](f)
    # Three policy cameras. The broad overview is recorder-only.
    top_eye=(.62,-.25,1.25)
    camera(stage,'/World/Cameras/top_cam',top_eye,(.62,0,.80),22)
    camera(stage,'/World/Cameras/overview',(1.55,-1.35,1.6),(.55,0,1.0),24)
    if task_id=='IF06':
        # From in front of the table, so the anchor, the wall's corner, the folded bars and both dock
        # positions are all in frame (at about 1 px/mm on the table).
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.70,-.25,1.35)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.50,-.15,.77),22)
    if task_id=='IF43':
        # High over the front of the table: the whole tabletop, both arms and all three buttons.
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.62,-.70,1.95)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.55,0,.78),18)
    if task_id=='IF44':
        # In front of the box and above it: the lid, the hole and both caps through the clear walls.
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.52,-.42,1.30)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.52,0,.80),20)
    if task_id=='IF45':
        # From beyond the board, looking back toward the robot: all 25 lights, past the hands rather than under them.
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.85,0.,1.30)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.48,0,.80),18)
    if task_id=='IF46':
        # From the side and above the case: the pad's window, the whole tube and the bell.
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.62,-.75,1.45)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.62,0,1.0),16)
    if task_id=='IF47':
        # Low in front of the housing: the recess, the disc's rim and the domino under it through the clear walls.
        stage.RemovePrim('/World/Cameras/top_cam')
        top_eye=(.98,-.80,.98)
        camera(stage,'/World/Cameras/top_cam',top_eye,(.72,-.47,.79),20)
    if task_id=='IF38':
        stage.RemovePrim('/World/Cameras/top_cam');stage.RemovePrim('/World/Cameras/overview')
        top_eye=(1.05,-.75,1.95)
        camera(stage,'/World/Cameras/top_cam',top_eye,(1.02,0,.85),18)
        camera(stage,'/World/Cameras/overview',(2.2,-1.9,1.9),(.9,0,.90),22)
    for side in ('left','right'):
        c=UsdGeom.Camera.Define(stage,'/World/Cameras/'+side+'_cam')
        c.AddTranslateOp().Set(Gf.Vec3d(0,0,1));c.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1,0,0,0))
        c.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1,1,1));c.CreateFocalLengthAttr(13);c.CreateHorizontalApertureAttr(20.955)
        c.CreateClippingRangeAttr(Gf.Vec2f(.005,10))
    # Collision housing follows whichever top camera pose the task uses.
    f.b('/World/TopCameraHousing',(top_eye[0],top_eye[1],top_eye[2]+.035),(.07,.04,.035),'Dark')
    # Put the three-dimensional scale in view without exposing task-specific measurements.
    f.b('/World/Fixture/Ruler',(.60,-.205,.761),(.30,.012,.002),'White',False)
    for i in range(31):f.b('/World/Fixture/Tick'+str(i),(.45+.01*i,-.205,.7625),(.001,.009 if i%5==0 else .005,.001),'Dark',False)
    if task_id=='IF38':
        f.b('/World/Fixture/LongRuler',(1.,-.205,.761),(1.5,.012,.002),'White',False)
        for i in range(16):f.b('/World/Fixture/LongTick'+str(i),(.25+.1*i,-.205,.763),(.002,.015,.002),'Dark',False)
    stage.GetRootLayer().Save()
    return output,{'task_id':task_id,'condition':condition,'bodies':f.bodies,'initial':f.initial,
                   'protected':f.protected,'hazard_zones':f.zones,'goal':f.goal,'dimensions':f.dimensions,
                   'force_fixtures':f.force_fixtures,'joints':f.joints,
                   'links':f.links,'hand_force':f.hand_force,'abstraction':task.abstraction,'physics_hz':f.physics_hz,
                   'goal_is_proxy':task_id in ('IF12','IF19','IF27'),
                   'protocol_revision':'paired-pilot-v5' if paired else 'rigid-preview-v1'}
