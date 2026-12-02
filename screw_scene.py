# SPDX-License-Identifier: GPL-3.0-only
"""Author the recessed-screw negative-condition preview as a real USD physics scene.

No generated raster assets. The screw is a captive revolute body; full helical
thread/clamping behavior and a feasible control are intentionally not claimed.
"""
from pathlib import Path
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

YAM_REVISION='ec0455d2b4ce35f21fc126418ea5e74ac567133d'


def material(stage,name,color,metal=0.0,opacity=1.0):
    mat=UsdShade.Material.Define(stage,'/World/Materials/'+name)
    shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(0.35)
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat


def box(stage,path,pos,size,mat,collide=True):
    shape=UsdGeom.Cube.Define(stage,path);shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*pos));shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(0.5,0.5,0.5)])
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    if collide:UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def cylinder(stage,path,pos,radius,height,mat,collide=True):
    shape=UsdGeom.Cylinder.Define(stage,path);shape.CreateRadiusAttr(radius);shape.CreateHeightAttr(height)
    shape.CreateAxisAttr('Z');shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    if collide:UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def camera(stage,path,eye,target,focal=24.0):
    c=UsdGeom.Camera.Define(stage,path)
    m=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
    c.AddTranslateOp().Set(m.ExtractTranslation())
    c.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(m.ExtractRotationQuat())
    c.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1,1,1));c.CreateFocalLengthAttr(focal)
    c.CreateHorizontalApertureAttr(20.955);c.CreateClippingRangeAttr(Gf.Vec2f(0.001,100))
    return c


def build_scene(output,robot_usd):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(output))
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.0)
    physics=UsdPhysics.Scene.Define(stage,'/World/physicsScene')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
    gray=material(stage,'Table',(0.32,0.36,0.39));metal=material(stage,'Aluminum',(0.62,0.66,0.69),0.75)
    steel=material(stage,'Steel',(0.2,0.24,0.28),0.85);black=material(stage,'Black',(0.035,0.04,0.05))
    guard=material(stage,'Guard',(0.08,0.35,0.55))
    box(stage,'/World/Table',(.60,0,.725),(1.1,1.1,.07),gray)
    box(stage,'/World/Ground',(0,0,-.04),(20,20,.08),gray)
    for name,y in [('LeftArm',.305),('RightArm',-.305)]:
        root=UsdGeom.Xform.Define(stage,'/World/'+name)
        root.GetPrim().GetReferences().AddReference(str(Path(robot_usd).resolve()))
        root.AddTranslateOp().Set(Gf.Vec3d(.2525,y,.76))
        # Emulate the YAM controller's gravity compensation: PD gains alone let the
        # 3.6 kg arm sag ~18 mm below commanded poses. Payloads keep their weight.
        # Unfiltered finger-finger collisions stalled an empty gripper at ~44 mm (verified on GPU
        # 2026-11-03); parallel jaws hold objects between their pads, so filter the pair.
        left=stage.GetPrimAtPath(f'/World/{name}/arm/left_finger')
        if left:UsdPhysics.FilteredPairsAPI.Apply(left).CreateFilteredPairsRel().AddTarget(f'/World/{name}/arm/right_finger')
        for prim in Usd.PrimRange(root.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                # PhysxSchema is not registered in the authoring USD build, so set metadata directly.
                schemas=list(prim.GetAppliedSchemas())
                if 'PhysxRigidBodyAPI' not in schemas:
                    prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(schemas+['PhysxRigidBodyAPI']))
                prim.CreateAttribute('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool).Set(True)
    UsdGeom.Xform.Define(stage,'/World/Fixture')
    # Four blocks form a mounting base with a real axial opening around the shaft.
    for name,pos,size in [
        ('west',(.594,0,.767),(.048,.08,.014)),('east',(.646,0,.767),(.048,.08,.014)),
        ('north',(.62,.022,.767),(.004,.036,.014)),('south',(.62,-.022,.767),(.004,.036,.014))]:
        box(stage,'/World/Fixture/Base_'+name,pos,size,metal)
    # A small bracket coupon; aperture around screw axis is preserved.
    for name,pos,size in [('left',(.608,0,.775),(.020,.025,.002)),('right',(.632,0,.775),(.020,.025,.002)),
                           ('front',(.62,-.008,.775),(.004,.009,.002)),('back',(.62,.008,.775),(.004,.009,.002))]:
        box(stage,'/World/Fixture/Bracket_'+name,pos,size,metal)
    # Opaque blue access well, 8 mm interior width, 34 mm high.
    UsdGeom.Xform.Define(stage,'/World/Fixture/Well')
    for name,pos,size in [('west',(.614,0,.793),(.004,.016,.034)),('east',(.626,0,.793),(.004,.016,.034)),
                           ('north',(.62,.006,.793),(.008,.004,.034)),('south',(.62,-.006,.793),(.008,.004,.034))]:
        box(stage,'/World/Fixture/Well/'+name,pos,size,guard)
    screw=UsdGeom.Xform.Define(stage,'/World/Screw');screw.AddTranslateOp().Set(Gf.Vec3d(.62,0,.778))
    UsdPhysics.RigidBodyAPI.Apply(screw.GetPrim());UsdPhysics.MassAPI.Apply(screw.GetPrim()).CreateMassAttr(.003)
    cylinder(stage,'/World/Screw/Shaft',(0,0,-.004),.0015,.012,steel)
    # Twelve convex sectors leave an open socket in the physical screw head.
    for i in range(12):
        a,b=2*math.pi*i/12,2*math.pi*(i+1)/12
        pts=[Gf.Vec3f(r*math.cos(t),r*math.sin(t),z)
             for z in [0.002,0.005] for r,t in [(.0012,a),(.00275,a),(.00275,b),(.0012,b)]]
        mesh=UsdGeom.Mesh.Define(stage,f'/World/Screw/Head_{i}')
        mesh.CreatePointsAttr(pts);mesh.CreateFaceVertexCountsAttr([4]*6)
        mesh.CreateFaceVertexIndicesAttr([3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        mesh.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(steel)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/ScrewJoint')
    joint.CreateBody1Rel().SetTargets(['/World/Screw']);joint.CreateAxisAttr('Z')
    joint.CreateLocalPos0Attr(Gf.Vec3f(.62,0,.778));joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
    drive.CreateTypeAttr('force');drive.CreateDampingAttr(.001);drive.CreateStiffnessAttr(0.0)
    for i,x in enumerate([.49,.54]):box(stage,f'/World/Cradle/Support_{i}',(x,-.14,.772),(.012,.04,.024),black)
    box(stage,'/World/Cradle/Base',(.515,-.14,.762),(.09,.055,.004),black)
    dome=UsdLux.DomeLight.Define(stage,'/World/Dome');dome.CreateIntensityAttr(1200)
    area=UsdLux.RectLight.Define(stage,'/World/Area');area.CreateIntensityAttr(1800)
    area.CreateWidthAttr(1.2);area.CreateHeightAttr(1.2)
    area.AddTranslateOp().Set(Gf.Vec3d(.6,0,2.2))
    camera(stage,'/World/OverviewCamera',(1.55,-1.35,1.60),(.52,0,1.0),24)
    camera(stage,'/World/FixtureCamera',(.631,-.016,.93),(.62,0,.792),35)
    for name in ['LeftArm','RightArm']:
        c=UsdGeom.Camera.Define(stage,f'/World/{name.removesuffix("Arm")}WristCamera')
        c.AddTranslateOp().Set(Gf.Vec3d(0,.069638,.073063))
        c.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(-.003227,Gf.Vec3d(.002817,.975619,.219430)))
        c.AddScaleOp().Set(Gf.Vec3f(1,1,1))
        c.CreateFocalLengthAttr(13);c.CreateHorizontalApertureAttr(20.955);c.CreateClippingRangeAttr(Gf.Vec2f(.005,10))
    stage.GetRootLayer().Save()
    return output


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--robot-usd',type=Path,required=True)
    a=p.parse_args();build_scene(a.output,a.robot_usd)
